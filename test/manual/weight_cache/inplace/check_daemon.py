# SPDX-License-Identifier: Apache-2.0
"""Compare a sequence of private reshard operations with fresh daemon loads.

Example on eight idle GPUs (requires a Mooncake build with in-place support):
    export SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED=0
    python check_daemon.py /path/to/Qwen3-30B-A3B 8 1:4 1:8 1:4 2:4 1:4

Each PP:EP pair describes one layout. TP is inferred from the GPU count.
Run each native reference in fresh processes, then compare every rank after
both EP and PP changes. Separate IPC readers verify the last exported layout.
"""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def digest(value):
    data = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return [str(value.dtype), list(value.shape), hashlib.sha256(data).hexdigest()]


def snapshot(daemon):
    state = {**daemon.model.state_dict(), **dict(daemon.model.named_buffers())}
    return {"spec": daemon.config, "tensors": {k: digest(v) for k, v in state.items()}}


def check_ipc(rank, entries, reference):
    from sglang.srt.weight_cache.transport import get_client_transport_backend

    torch.cuda.set_device(rank)
    client = get_client_transport_backend("torch_ipc")
    assert entries.keys() == reference.keys()
    for name, entry in entries.items():
        assert digest(client.import_tensor(entry)) == reference[name], (rank, name)


def shutdown(daemon):
    from sglang.srt.distributed.parallel_state import cleanup_dist_env_and_memory
    from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT
    from sglang.srt.runtime_context import reset_context

    # All IPC readers have exited. Drop cached buffers and model cycles before
    # collecting CUDA IPC reference counts in the producer.
    daemon.release_nccl_communicators()
    if hasattr(daemon.model, "release_moe_layer_registry"):
        daemon.model.release_moe_layer_registry()
    daemon.model = None
    _ROPE_DICT.clear()
    cleanup_dist_env_and_memory()
    reset_context()
    daemon.shutdown()
    torch.cuda.ipc_collect()


def check_failure(daemon, rank, mode, target):
    """Fail on one rank before commit or after one streamed transformer layer."""
    from unittest.mock import patch

    from sglang.srt.weight_cache.inplace import arena_weights

    before = snapshot(daemon)
    pointers = [p.data_ptr() for p in daemon.model.parameters()]
    name = "install_target" if mode == "rollback" else "allocate_parameters"
    original = getattr(arena_weights, name)
    count = 0

    def fail(*args, **kwargs):
        nonlocal count
        count += 1
        if rank == 0 and count == (1 if mode == "rollback" else 3):
            raise RuntimeError("injected reshard failure")
        return original(*args, **kwargs)

    with patch.object(arena_weights, name, fail):
        try:
            daemon.reshard(pp_size=target[0], ep_size=target[1], mode=mode)
        except RuntimeError as exc:
            assert "injected reshard failure" in str(
                exc
            ) or "injected reshard failure" in str(exc.__cause__), exc
        else:
            raise AssertionError("unexpected commit")
    if mode == "rollback":
        assert snapshot(daemon) == before
        assert pointers == [p.data_ptr() for p in daemon.model.parameters()]
    else:
        try:
            daemon.export_weights()
        except RuntimeError as exc:
            assert "No private weights" in str(exc)
        else:
            raise AssertionError("published an interrupted stream")
    if rank == 0:
        print("failure check passed", mode, flush=True)


def check_load_diff(daemon, record):
    """Compare the per-rank install contract independently of arena packing."""
    import msgspec

    from sglang.srt.model_loader import loader
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.runtime_context import get_model
    from sglang.srt.weight_cache import load_diff
    from sglang.srt.weight_cache.load_diff.format import decode_manifest
    from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta

    baseline, mc, lc = record
    spec, _ = daemon._private_load
    storages, blob = load_diff.export(
        model=daemon.model, constructed=baseline, spec=spec
    )
    desc = decode_manifest(blob)
    manifest = SnapshotManifest(
        version="test",
        spec_digest=spec.digest(),
        storages={
            k: StorageMeta(nbytes=t.numel(), device=t.device.type)
            for k, t in storages.items()
        },
        load_diff=blob,
        attestation=b"",
        source={},
    )
    with (
        get_model().override(
            shared_experts=loader.resolve_model_shared_experts(mc, lc)
        ),
        set_default_torch_dtype(mc.dtype),
        torch.device("meta"),
    ):
        skeleton = loader._initialize_model(mc, lc, None)
    load_diff.check_install(skeleton=skeleton, manifest=manifest, spec=spec)
    load_diff.install(
        skeleton=skeleton, manifest=manifest, storages=storages, spec=spec
    )
    # Storage IDs, offsets and digests are specific to each physical packing.
    return msgspec.json.decode(
        msgspec.json.encode(
            dict(
                registered=desc.registered,
                places=desc.places,
                local=desc.local,
                ops=desc.ops,
                views=[
                    (e.home, e.dtype, e.shape, e.stride, e.cls, e.requires_grad)
                    for e in desc.tensors
                ],
            )
        )
    )


def capture_construction(owner, record):
    from unittest.mock import patch

    from sglang.srt.weight_cache import load_diff

    initialize = owner._initialize_model

    def construct(mc, lc, *args, **kwargs):
        model = initialize(mc, lc, *args, **kwargs)
        record[:] = [load_diff.record_construction(model), mc, lc]
        return model

    return patch.object(owner, "_initialize_model", construct)


def run(rank, path, world, layouts, directory, port, mode, inject, diff):
    from sglang.srt.model_loader import loader
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.weight_cache.daemon import WeightCacheDaemon
    from sglang.srt.weight_cache.inplace import daemon as inplace_daemon

    torch.cuda.set_device(rank)
    pp, ep = layouts[0]
    tp = world // pp
    args = prepare_server_args(
        [
            "--model-path",
            path,
            "--tp-size",
            str(tp),
            "--ep-size",
            str(ep),
            "--pp-size",
            str(pp),
            "--attention-backend",
            "triton",
            "--moe-runner-backend",
            "triton",
            "--dtype",
            "bfloat16",
            "--disable-custom-all-reduce",
            "--disable-shared-experts-fusion",
            "--weight-cache-transport",
            "torch_ipc",
            "--log-level",
            "warning",
        ]
    )
    daemon = WeightCacheDaemon(
        args, rank, rank % tp, rank // tp, f"tcp://127.0.0.1:{port}"
    )
    record = []
    with capture_construction(loader, record) if diff else nullcontext():
        daemon.load_weights()
    if inject:
        with capture_construction(inplace_daemon, record) if diff else nullcontext():
            check_failure(daemon, rank, mode, layouts[1])
        if mode == "streaming":
            shutdown(daemon)
            return
    for step, (pp, ep) in enumerate(layouts):
        if step:
            dist.barrier(device_ids=[rank])
            torch.cuda.reset_peak_memory_stats(rank)
            start = time.perf_counter()
            with (
                capture_construction(inplace_daemon, record) if diff else nullcontext()
            ):
                daemon.reshard(ep_size=ep, pp_size=pp, mode=mode)
            torch.cuda.synchronize()
            dist.barrier(device_ids=[rank])
            elapsed = time.perf_counter() - start
            peaks = [None] * world
            dist.all_gather_object(
                peaks,
                torch.cuda.max_memory_allocated(rank),
                group=get_parallel().world_group.cpu_group,
            )
            if rank == 0:
                print(
                    f"reshard {mode} PP:EP {layouts[step - 1]} -> {(pp, ep)} {elapsed:.3f}s peak {max(peaks) / 2**30:.3f} GiB",
                    flush=True,
                )
        filename = Path(directory) / f"{pp}-{ep}-{rank}.json"
        result = snapshot(daemon)
        if diff:
            result["contract"] = check_load_diff(daemon, record)
            record.clear()
        if len(layouts) == 1:
            filename.write_text(json.dumps(result))
        else:
            ref = json.loads(filename.read_text())
            assert ref["spec"] == result["spec"], (rank, ref["spec"], result["spec"])
            if diff:
                assert ref["contract"] == result["contract"], (
                    rank,
                    pp,
                    ep,
                    "Load Diff contract",
                )
            left, right = ref["tensors"], result["tensors"]
            changed = [
                name
                for name in left.keys() | right.keys()
                if left.get(name) != right.get(name)
            ]
            assert not changed, (rank, pp, ep, changed[:10])
        dist.barrier(device_ids=[rank])
        if rank == 0:
            print(
                "reference" if len(layouts) == 1 else "matched",
                (pp, ep),
                "all ranks",
                flush=True,
            )
    if len(layouts) == 1:
        shutdown(daemon)
        return

    daemon.export_weights()
    assert daemon.publication_id and daemon.state_entries
    reader = mp.get_context("spawn").Process(
        target=check_ipc, args=(rank, daemon.state_entries, ref["tensors"])
    )
    reader.start()
    reader.join()
    assert reader.exitcode == 0, (rank, reader.exitcode)
    try:
        daemon.reshard(ep_size=1)
    except RuntimeError as error:
        assert "before IPC export" in str(error)
    else:
        raise AssertionError("reshard accepted an already published model")
    dist.barrier(device_ids=[rank])
    if rank == 0:
        print("IPC matched all ranks", flush=True)
    shutdown(daemon)


if __name__ == "__main__":
    from sglang.srt.utils.network import get_free_port

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("world", type=int)
    parser.add_argument("layouts", nargs="+", help="PP:EP")
    parser.add_argument(
        "--mode", choices=["rollback", "streaming", "both"], default="both"
    )
    parser.add_argument(
        "--inject-failure",
        action="store_true",
        help="Check both failure policies after a completed layer",
    )
    parser.add_argument(
        "--check-load-diff",
        action="store_true",
        help="Verify native and resharded Load Diff export, replay and attribute parity (affects timing)",
    )
    args = parser.parse_args()
    if len(args.layouts) < 2:
        parser.error("provide a source and at least one target")
    layouts = [tuple(map(int, pair.split(":"))) for pair in args.layouts]
    with TemporaryDirectory() as directory:
        modes = ["rollback", "streaming"] if args.mode == "both" else [args.mode]
        cases = [([layout], "rollback", False) for layout in dict.fromkeys(layouts)]
        for mode in modes:
            if args.inject_failure and mode == "streaming":
                cases.append((layouts, mode, True))
            cases.append((layouts, mode, args.inject_failure and mode == "rollback"))
        for case, mode, inject in cases:
            mp.spawn(
                run,
                (
                    args.model,
                    args.world,
                    case,
                    directory,
                    get_free_port(),
                    mode,
                    inject,
                    args.check_load_diff,
                ),
                nprocs=args.world,
            )

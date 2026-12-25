# SPDX-License-Identifier: Apache-2.0
"""Endpoint ordering retains batch order and bounded scheduling metadata."""

import pytest

pytest.importorskip(
    "mooncake.reshard.weight.inplace", reason="requires Mooncake in-place reshard"
)
from mooncake.reshard.transfer_engine.contracts import TransferBatch, TransferDirection

from sglang.srt.weight_cache.inplace.endpoint_order import BalancedEndpointExecutor


def _gloo_worker(rank, path, results):
    from datetime import timedelta

    import torch.distributed as dist

    class Engine:
        def batch_transfer_sync_read(self, endpoint, targets, sources, sizes):
            return 0

    dist.init_process_group(
        "gloo",
        init_method="file://" + path,
        rank=rank,
        world_size=8,
        timeout=timedelta(seconds=20),
    )
    try:
        endpoints = tuple(f"worker-{i}" for i in range(8))
        count = 0

        def barrier():
            nonlocal count
            dist.barrier()
            count += 1

        executor = BalancedEndpointExecutor(Engine())
        executor.configure(
            rank=rank,
            target_attention_tp=1,
            local_endpoint=endpoints[rank],
            endpoints=endpoints,
            phase_barrier=barrier,
        )
        batches = (
            [] if rank == 7 else [TransferBatch(endpoints[rank ^ 1], (1,), (2,), (2,))]
        )
        with executor.submission() as submission:
            submission.execute_batches(
                batches, TransferDirection.READ, max_inflight_batches=1
            )
        results.put((rank, count))
    finally:
        dist.destroy_process_group()


def test_real_gloo_empty_phases_have_symmetric_barriers(tmp_path):
    import multiprocessing

    import torch.distributed as dist

    if not dist.is_gloo_available():
        pytest.skip("Gloo unavailable")
    context = multiprocessing.get_context("fork")
    results = context.Queue()
    path = str(tmp_path / "gloo-init")
    processes = [
        context.Process(target=_gloo_worker, args=(rank, path, results))
        for rank in range(8)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        records = [results.get(timeout=5) for _ in processes]
        assert sorted(records) == [(rank, 8) for rank in range(8)]
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


class TestEndpointOrder:
    @pytest.mark.parametrize("size", [2, 3, 4, 8])
    def test_rotation_matches_workers_once_per_phase(self, size):
        endpoints = [f"worker-{i}" for i in range(size)]
        orders = []
        for rank in range(size):
            order = []

            class Engine:
                def batch_transfer_sync_read(self, endpoint, targets, sources, sizes):
                    order.append(endpoint)
                    return 0

            executor = BalancedEndpointExecutor(Engine())
            barriers = []
            executor.configure(
                rank=rank,
                target_attention_tp=size,
                local_endpoint=endpoints[rank],
                endpoints=endpoints,
                phase_barrier=lambda: barriers.append(True),
            )
            with executor.submission() as submission:
                submission.execute_batches(
                    [TransferBatch(e, (1,), (2,), (2,)) for e in endpoints],
                    TransferDirection.READ,
                    max_inflight_batches=1,
                )
            assert len(barriers) == size
            assert sorted(order) == sorted(endpoints)
            orders.append(order)
        for phase in zip(*orders):
            assert sorted(phase) == sorted(endpoints)

    def test_endpoint_group_keeps_original_batch_order(self):
        class Engine:
            def __init__(self):
                self.calls = []

            def batch_transfer_sync_read(self, endpoint, targets, sources, sizes):
                self.calls.append((endpoint, sources[0]))
                return 0

        engine = Engine()
        executor = BalancedEndpointExecutor(engine)
        executor.configure(
            rank=1,
            target_attention_tp=1,
            local_endpoint="b",
            endpoints=["a", "b", "c", "d", "e", "f", "g", "h"],
            phase_barrier=lambda: None,
        )
        batches = [
            TransferBatch(e, (i,), (i + 10,), (2,))
            for e, i in [("a", 1), ("b", 2), ("a", 3)]
        ]
        with executor.submission() as submission:
            submission.execute_batches(
                batches, TransferDirection.READ, max_inflight_batches=1
            )
        assert engine.calls == [("b", 2), ("a", 1), ("a", 3)]
        assert executor.profiles[-1] == dict(
            rank=1, batches=3, physical_operations=3, nbytes=6
        )

    def test_caps_reject_before_native(self):
        class Engine:
            def batch_transfer_sync_read(self, *args):
                raise AssertionError("native must not start")

        executor = BalancedEndpointExecutor(Engine())
        executor.configure(
            rank=0,
            target_attention_tp=1,
            local_endpoint="a",
            endpoints=["a", "b", "c", "d", "e", "f", "g", "h"],
            phase_barrier=lambda: None,
        )
        with executor.submission() as submission:
            with pytest.raises(ValueError, match="scheduling metadata exceeds"):
                submission.execute_batches(
                    (TransferBatch("a", (1,), (2,), (2,)) for _ in range(129)),
                    TransferDirection.READ,
                    max_inflight_batches=1,
                )
            oversized = TransferBatch("a", (1,) * 131073, (2,) * 131073, (2,) * 131073)
            with pytest.raises(ValueError, match="scheduling metadata exceeds"):
                submission.execute_batches(
                    [oversized], TransferDirection.READ, max_inflight_batches=1
                )

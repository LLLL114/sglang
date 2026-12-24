# SPDX-License-Identifier: Apache-2.0
"""Copy weights from a peer daemon before IPC publication."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlsplit

import msgspec
import requests
import torch

from sglang.srt.platforms import current_platform

from ..coordinator import RankMessage, decode_payloads
from ..protocol import load_spec_mismatches
from ..schema import LoadSpec
from ..transport import TORCH_IPC_BACKEND
from . import mooncake

logger = logging.getLogger(__name__)


class PeerManifest(msgspec.Struct, frozen=True):
    spec: LoadSpec
    shards: tuple[mooncake.Shard, ...]


def _parse_source(url):
    """Accept a bootstrap base URL, optionally pinned to a publication."""
    addr = urlsplit(url)
    publication = addr.path.removeprefix("/")
    if (
        addr.scheme not in ("http", "https")
        or not addr.hostname
        or not addr.port
        or addr.username is not None
        or addr.query
        or addr.fragment
        or (publication and not re.fullmatch("[0-9a-f]{32}", publication))
    ):
        raise ValueError(
            "expected peer bootstrap URL http[s]://host:port[/publication]"
        )
    return f"{addr.scheme}://{addr.netloc}", publication


def validate_options(cfg, spec, transport):
    if cfg.weight_cache_peer_from is not None:
        _parse_source(cfg.weight_cache_peer_from)
        if cfg.weight_cache_peer_source:
            raise ValueError("cannot publish and consume a peer source together")
    if (
        cfg.nnodes != 1
        or torch.version.hip
        or spec.platform not in ("cuda", "")
        or spec.model_arch != "Qwen3ForCausalLM"
        or spec.dtype != "torch.bfloat16"
        or spec.quant_method
        or spec.role != "target"
        or spec.enable_dp_lm_head
        or any(
            n != 1
            for n in (
                spec.dp_size,
                spec.ep_size,
                spec.attn_dp_size,
                spec.attn_cp_size,
                spec.attn_dcp_size,
                spec.moe_dp_size,
                spec.moe_cp_size,
            )
        )
        or cfg.load_format not in ("auto", "safetensors")
        or transport != TORCH_IPC_BACKEND
    ):
        raise ValueError(
            "peer loading requires one node per daemon group, unquantized CUDA BF16 Qwen3 dense "
            "with TP/PP, torch_ipc and auto or safetensors format"
        )


def check_compatible(source, target):
    # Both ranks independently resolve the same model class, HF config, dtype,
    # kernel choices and environment. The target pins the source publication
    # rather than trusting a local copy of its files.
    differences = load_spec_mismatches(
        msgspec.to_builtins(source), msgspec.to_builtins(target)
    )
    unexpected = differences.keys() - {
        "checkpoint_id",
        "weight_files",
        "tp_rank",
        "pp_rank",
    }
    if unexpected:
        raise ValueError(f"incompatible peer specs: {sorted(unexpected)}")


def _gather(state, spec, endpoint, sync):
    try:
        shard = mooncake.Shard(
            current_platform.get_device_uuid(torch.cuda.current_device()),
            endpoint,
            spec.pp_rank,
            spec.tp_rank,
            mooncake.describe_tensors(state),
        )
        torch.cuda.synchronize()
        message = RankMessage(payload=msgspec.msgpack.encode(shard))
    except Exception as exc:
        message = RankMessage(error=repr(exc))
    return decode_payloads(sync(message), mooncake.Shard)


class Source:
    """One registration per daemon lifetime. Rank zero serves the complete group."""

    def __init__(self, state, spec, sync):
        self.engine, endpoint = mooncake.create_engine()
        self.shards = _gather(state, spec, endpoint, sync)
        local = self.shards[spec.pp_rank * spec.tp_size + spec.tp_rank]
        self.ranges = mooncake.register(self.engine, local.tensors)
        self.spec = spec

    def bootstrap(self, cfg, publication_id):
        from sglang.srt.entrypoints.engine_info_bootstrap_server import (
            EngineInfoBootstrapServer,
            PeerPublication,
        )
        from sglang.srt.environ import envs
        from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

        port = cfg.engine_info_bootstrap_port
        manifest = msgspec.msgpack.encode(PeerManifest(self.spec, tuple(self.shards)))
        server = EngineInfoBootstrapServer(
            cfg.host,
            port,
            peer=PeerPublication(publication_id, manifest),
            admin_api_key=cfg.admin_api_key or envs.SGLANG_ADMIN_API_KEY.get(),
        )
        try:
            server.wait_ready(cfg.weight_cache_timeout)
        except BaseException:
            server.close()
            raise
        host = get_local_ip_auto() if cfg.host in ("0.0.0.0", "::") else cfg.host
        logger.info(
            "Peer ready: --weight-cache-peer-from %s/%s",
            NetworkAddress(host, port).to_url(),
            publication_id,
        )
        return server

    def close(self):
        for address, _ in reversed(self.ranges):
            self.engine.unregister_memory(address)


def _fetch(url, timeout, *, expected="", method="GET"):
    from sglang.srt.runtime_context import get_serving
    from sglang.srt.utils.auth import admin_auth_headers

    base, pinned = _parse_source(url)
    headers = admin_auth_headers(get_serving().admin_api_key)
    if expected or pinned:
        headers["If-Match"] = f'"{expected or pinned}"'
    with requests.Session() as session:
        session.trust_env = False
        with session.request(
            method,
            base + "/peer/manifest",
            timeout=timeout,
            headers=headers,
            allow_redirects=False,
        ) as reply:
            if reply.status_code == 412:
                raise RuntimeError("Peer publication changed")
            if reply.status_code != 200:
                raise RuntimeError(f"Peer bootstrap returned HTTP {reply.status_code}")
            match = re.fullmatch('"([0-9a-f]{32})"', reply.headers.get("ETag", ""))
            if (
                not match
                or (expected and match[1] != expected)
                or (pinned and match[1] != pinned)
            ):
                raise RuntimeError("Missing or changed peer publication")
            return match[1], reply.content


def _lookup(url, timeout, spec, sync):
    # One HTTP request per target group. All ranks plan against the same bytes.
    message = RankMessage()
    if spec.tp_rank == spec.pp_rank == 0:
        try:
            publication, payload = _fetch(url, timeout)
            message = RankMessage(
                payload=msgspec.msgpack.encode((publication, payload))
            )
        except Exception as exc:
            message = RankMessage(error=repr(exc))
    leader = sync(message)[0]
    publication, payload = msgspec.msgpack.decode(
        leader.payload, type=tuple[str, bytes]
    )
    manifest = msgspec.msgpack.decode(payload, type=PeerManifest)
    return publication, manifest.spec, manifest.shards


def _validate_group(shards, spec, local_uuid):
    if [(s.pp, s.tp) for s in shards] != [
        (p, t) for p in range(spec.pp_size) for t in range(spec.tp_size)
    ]:
        raise ValueError("incomplete or unordered peer group")
    devices = {s.uuid for s in shards}
    if len(devices) != len(shards) or local_uuid in devices:
        raise ValueError("source and target GPUs must be distinct")


def load_from_source(device_config, spec, token, timeout, sync):
    """Agree on the source before allocation and on the plan before reads."""
    try:
        publication, remote, sources = _lookup(token, timeout, spec, sync)
        check_compatible(remote, spec)
        _validate_group(
            sources,
            remote,
            current_platform.get_device_uuid(torch.cuda.current_device()),
        )
        engine, endpoint = mooncake.create_engine()
        message = RankMessage(agree=remote.digest(include_rank=False).encode())
    except Exception as exc:
        message = RankMessage(error=repr(exc))
    sync(message)

    ranges = ()
    try:
        try:
            source = sources[spec.pp_rank * spec.tp_size + spec.tp_rank]
            state = mooncake.allocate_mirror(source.tensors, device_config.device)
            ranges = mooncake.register(engine, mooncake.describe_tensors(state))
            message = RankMessage()
        except Exception as exc:
            message = RankMessage(error=repr(exc))
        sync(message)
        try:
            mooncake.copy_shard(engine, source, state)
            torch.cuda.synchronize()
            message = RankMessage()
        except Exception as exc:
            message = RankMessage(error=repr(exc))
        sync(message)
        # Check the exact publication after every reader has completed.
        message = RankMessage()
        if spec.tp_rank == spec.pp_rank == 0:
            try:
                _fetch(token, timeout, expected=publication, method="HEAD")
            except Exception as exc:
                message = RankMessage(error=repr(exc))
        sync(message)
    finally:
        for address, _ in reversed(ranges):
            engine.unregister_memory(address)
    return state

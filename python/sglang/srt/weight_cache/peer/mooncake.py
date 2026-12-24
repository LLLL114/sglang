# SPDX-License-Identifier: Apache-2.0
"""Register immutable daemon shards and copy matching physical tensors."""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections.abc import Sequence
from math import prod
from typing import Any, Protocol

import msgspec
import torch

logger = logging.getLogger(__name__)


class TensorInfo(msgspec.Struct, frozen=True):
    name: str
    shape: tuple[int, ...]
    dtype: str
    is_param: bool
    address: int
    nbytes: int


class Shard(msgspec.Struct, frozen=True):
    uuid: str
    endpoint: str
    pp: int
    tp: int
    tensors: tuple[TensorInfo, ...]


def create_engine():
    try:
        from mooncake.engine import TransferEngine
    except ImportError as exc:
        raise RuntimeError(
            "Peer weight loading requires Mooncake TransferEngine"
        ) from exc
    from sglang.srt.environ import envs
    from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

    engine = TransferEngine()
    host = get_local_ip_auto()
    if (
        engine.initialize(
            host,
            "P2PHANDSHAKE",
            envs.MOONCAKE_PROTOCOL.get(),
            envs.MOONCAKE_DEVICE.get(),
        )
        != 0
    ):
        raise RuntimeError("Mooncake TransferEngine initialization failed")
    return engine, NetworkAddress(host, engine.get_rpc_port()).to_host_port_str()


class ByteRange(Protocol):
    @property
    def address(self) -> int: ...
    @property
    def nbytes(self) -> int: ...


def register(
    transfer_engine: Any,
    fragments: Sequence[ByteRange],
) -> tuple[tuple[int, int], ...]:
    """Register full CUDA allocator regions owning manifest fragments.

    Transfer Engine can report success yet mishandle tiny fragmented CUDA
    registrations. Register each owning cudaMalloc segment once, including
    when several projections share a single fused parameter.
    """

    fragment_ranges = sorted(
        {
            (fragment.address, fragment.address + fragment.nbytes)
            for fragment in fragments
        }
    )
    allocator_snapshot = torch.cuda.memory.memory_snapshot()
    active_blocks: list[tuple[int, int, int]] = []
    for segment_index, segment in enumerate(allocator_snapshot):
        for block in segment.get("blocks", ()):
            address = block.get("address", -1)
            size = block.get("size", -1)
            if (
                type(address) is int
                and type(size) is int
                and address >= 0
                and size > 0
                and block.get("state") == "active_allocated"
            ):
                active_blocks.append((address, address + size, segment_index))
    active_blocks.sort()
    block_starts = [block[0] for block in active_blocks]
    selected_segments = set()
    for begin, end in fragment_ranges:
        index = bisect_right(block_starts, begin) - 1
        if index < 0 or end > active_blocks[index][1]:
            raise RuntimeError(
                f"manifest range {begin}:{end} is not covered by an active CUDA allocation"
            )
        selected_segments.add(active_blocks[index][2])

    registered_memory_ranges: list[tuple[int, int]] = []
    try:
        for segment_index in sorted(selected_segments):
            segment = allocator_snapshot[segment_index]
            segment_begin = segment.get("address", -1)
            segment_size = segment.get("total_size", -1)
            if (
                type(segment_begin) is int
                and type(segment_size) is int
                and segment_begin >= 0
                and segment_size > 0
                and transfer_engine.register_memory(segment_begin, segment_size) == 0
            ):
                registered_memory_ranges.append((segment_begin, segment_size))
                continue
            merged: list[tuple[int, int]] = []
            for begin, end, block_segment_index in active_blocks:
                if block_segment_index != segment_index:
                    continue
                if merged and merged[-1][1] == begin:
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((begin, end))
            for begin, end in merged:
                result = transfer_engine.register_memory(begin, end - begin)
                if result != 0:
                    raise RuntimeError(
                        f"Mooncake register_memory failed for {begin}+{end - begin}: {result}"
                    )
                registered_memory_ranges.append((begin, end - begin))

        registered_intervals = sorted(
            (address, address + nbytes) for address, nbytes in registered_memory_ranges
        )
        registered_starts = [item[0] for item in registered_intervals]
        for begin, end in fragment_ranges:
            index = bisect_right(registered_starts, begin) - 1
            if index < 0 or end > registered_intervals[index][1]:
                raise RuntimeError(
                    f"manifest range {begin}:{end} is not covered by registered memory"
                )
        return tuple(registered_memory_ranges)
    except BaseException:
        for address, _ in reversed(registered_memory_ranges):
            try:
                transfer_engine.unregister_memory(address)
            except Exception:
                logger.exception("failed to undo Mooncake memory registration")
        raise


def describe_tensors(state):
    """Only dense contiguous tensors and exact aliases can be mirrored."""
    tensors = []
    seen = {}
    for name, (tensor, is_param) in state.items():
        if not tensor.is_contiguous() or not tensor.numel():
            raise ValueError(f"unsupported peer tensor: {name}")
        address = tensor.data_ptr()
        signature = (address, tuple(tensor.shape), tensor.dtype)
        storage = tensor.untyped_storage().data_ptr()
        if seen.setdefault(storage, signature) != signature:
            raise ValueError(f"partial storage alias: {name}")
        tensors.append(
            TensorInfo(
                name,
                tuple(tensor.shape),
                str(tensor.dtype).removeprefix("torch."),
                is_param,
                address,
                tensor.nbytes,
            )
        )
    if not tensors:
        raise ValueError("empty peer state")
    return tuple(tensors)


def allocate_mirror(tensors, device):
    """Allocate the private IPC state without constructing an nn.Module."""
    state = {}
    owners = {}
    for t in tensors:
        dtype = getattr(torch, t.dtype, None)
        if (
            not isinstance(dtype, torch.dtype)
            or t.address <= 0
            or not t.name
            or t.name in state
            or any(n <= 0 for n in t.shape)
            or prod(t.shape) * dtype.itemsize != t.nbytes
        ):
            raise ValueError(f"invalid peer tensor: {t.name}")
        tensor = owners.get(t.address)
        if tensor is None:
            tensor = torch.empty(t.shape, dtype=dtype, device=device)
            owners[t.address] = tensor
        elif tensor.shape != t.shape or tensor.dtype != dtype:
            raise ValueError(f"inconsistent peer alias: {t.name}")
        state[t.name] = (tensor, t.is_param)
    if not state:
        raise ValueError("empty peer state")
    return state


def copy_shard(engine, source, state):
    # Source and destination allocations are pinned for this synchronous read.
    # Repeated names for tied embeddings need only one transfer.
    spans = {t.address: (state[t.name][0].data_ptr(), t.nbytes) for t in source.tensors}
    targets, sizes = zip(*spans.values())
    status = engine.batch_transfer_sync_read(
        source.endpoint, list(targets), list(spans), list(sizes)
    )
    if status != 0:
        raise RuntimeError(f"Mooncake peer copy failed: {status}")

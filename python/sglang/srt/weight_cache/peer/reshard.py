# SPDX-License-Identifier: Apache-2.0
"""Logical planning for peer loads across different TP/PP layouts."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from math import prod
from typing import Any

import msgspec
import torch

from sglang.srt.platforms import current_platform

from ..coordinator import RankMessage, decode_payloads
from .layout import Region, describe


class LayoutShard(msgspec.Struct, frozen=True):
    uuid: str
    endpoint: str
    pp: int
    tp: int
    regions: tuple[Region, ...]


def gather_layout(model, spec, endpoint, sync, *, target):
    """Build logical boxes while the owning rank can inspect the native model."""
    try:
        shard = LayoutShard(
            current_platform.get_device_uuid(torch.cuda.current_device()),
            endpoint,
            spec.pp_rank,
            spec.tp_rank,
            describe(model, initialize_padding=target),
        )
        torch.cuda.synchronize()
        message = RankMessage(payload=msgspec.msgpack.encode(shard))
    except Exception as exc:
        message = RankMessage(error=repr(exc))
    return decode_payloads(sync(message), LayoutShard)


def decode_layout(payload, sources):
    layouts = msgspec.msgpack.decode(payload, type=tuple[LayoutShard, ...])
    for layout, peer in zip(layouts, sources, strict=True):
        if (layout.uuid, layout.endpoint, layout.pp, layout.tp) != (
            peer.uuid,
            peer.endpoint,
            peer.pp,
            peer.tp,
        ):
            raise ValueError("layout does not belong to the published peer")
        registered = {t.address: t for t in peer.tensors if t.is_param}
        starts = sorted(registered)
        for region in layout.regions:
            i = bisect_right(starts, region.address) - 1
            if (
                i < 0
                or region.address + region.nbytes
                > starts[i] + registered[starts[i]].nbytes
            ):
                raise ValueError(
                    f"peer region outside published parameter: {region.name}"
                )
            if region.dtype != registered[starts[i]].dtype:
                raise ValueError(f"peer parameter dtype mismatch: {region.name}")
    return layouts


class _ImmutableWeightAllocationToken:
    def __init__(self, fence: Any) -> None:
        self._fence = fence

    @property
    def fence(self) -> Any:
        return self._fence

    def release_after_terminal(self, terminal_state: Any) -> None:
        pass


class _ImmutableWeightAllocationGuard:
    """Attest one binding owned by a non-updating weight-cache daemon."""

    def __init__(self, binding: Any) -> None:
        self._binding = binding

    def acquire(
        self,
        *,
        transfer_id: str,
        expected_binding: Any,
        required_fragment_ids: Sequence[str],
    ) -> Any:
        from mooncake.reshard.weight.lifetime import (
            AcquiredWeightBinding,
            weight_allocation_fence,
        )

        if expected_binding != self._binding:
            raise ValueError(
                "immutable daemon weight binding differs from the planned binding"
            )
        # weight_allocation_fence rejects fragment ids this binding does not own,
        # so the ownership contract is enforced once, immediately below.
        token = _ImmutableWeightAllocationToken(
            weight_allocation_fence(
                self._binding,
                required_fragment_ids,
                token_id=(
                    f"immutable:{self._binding.instance_id}:"
                    f"{self._binding.participant_id}:{transfer_id}"
                ),
            )
        )
        return AcquiredWeightBinding(binding=self._binding, token=token)


def immutable_weight_allocation_guards(
    bindings: Sequence[Any],
) -> dict[tuple[str, str], _ImmutableWeightAllocationGuard]:
    return {
        (binding.instance_id, binding.participant_id): (
            _ImmutableWeightAllocationGuard(binding)
        )
        for binding in bindings
    }


def _compile(shards, names, spec, replicas, identity, side):
    from mooncake.reshard import weight as mc

    # A replicated KV shard gets a virtual DP coordinate. Other tensors keep
    # the native TP coordinate. Bindings stay in physical PP-major rank order.
    tp = spec.tp_size // replicas
    ranks = [
        mc.ParallelRank(pp=s.pp, tp=s.tp // replicas, dp=s.tp % replicas, ep=0)
        for s in shards
    ]
    topology = mc.ParallelTopology(
        dp_size=replicas,
        pp_size=spec.pp_size,
        tp_size=tp,
        ep_size=1,
        participants=tuple(
            mc.TopologyParticipant(s.uuid, r) for s, r in zip(shards, ranks)
        ),
    )
    descriptors = {}
    fragments = []
    runtime = []
    for shard, rank in zip(shards, ranks):
        owned = []
        for v in shard.regions:
            if v.name not in names:
                continue
            if v.name not in descriptors:
                axes = []
                if replicas > 1:
                    axes.append(mc.ReplicatedAxis("dp"))
                if spec.pp_size > 1:
                    axes.append(mc.OwnershipAxis("pp"))
                if tp > 1:
                    axes.append(
                        mc.ReplicatedAxis("tp")
                        if v.split is None
                        else mc.SplitAxis("tp", dim=v.split)
                    )
                descriptors[v.name] = mc.TensorDescriptor(
                    tensor_id=v.name,
                    global_shape=v.shape,
                    dtype=v.dtype,
                    itemsize=v.itemsize,
                    shard_dims=() if tp == 1 or v.split is None else (v.split,),
                    parallel_axes=tuple(axes),
                    layout_fingerprint="sglang:row-major",
                )
            f = mc.PlacementFragment(
                tensor_id=v.name,
                global_offset=v.origin,
                local_shape=v.local,
                nbytes=v.nbytes,
                rank=rank,
            )
            fragments.append(f)
            owned.append(
                mc.RuntimeBindingFragment(
                    placement_fragment_id=f.placement_fragment_id,
                    fragment_id=f.fragment_id,
                    address=v.storage + v.offset,
                    nbytes=v.nbytes,
                    worker_id=shard.uuid,
                    endpoint=shard.endpoint,
                    device="cuda",
                    itemsize=v.itemsize,
                    local_shape=v.local,
                    strides_bytes=tuple(
                        v.itemsize * prod(v.local[i + 1 :]) for i in range(len(v.local))
                    ),
                    storage_address=v.storage,
                    storage_nbytes=v.capacity,
                    storage_offset_bytes=v.offset,
                )
            )
        runtime.append(tuple(owned))
    placement = mc.WeightPlacementManifest.from_fragments(
        resource_id=spec.hf_config_hash,
        revision=identity,
        weight_generation=0,
        placement_set_id=side,
        topology=topology,
        tensors=tuple(descriptors.values()),
        fragments=tuple(fragments),
    )
    bindings = tuple(
        mc.WeightRuntimeBindingManifest(
            resource_id=placement.resource_id,
            revision=identity,
            placement_id=placement.placement_id,
            placement_digest=placement.digest,
            instance_id=s.uuid,
            participant_id=s.uuid,
            generation=0,
            lease_id=f"immutable:{s.uuid}",
            fragments=owned,
        )
        for s, owned in zip(shards, runtime)
    )
    return placement, bindings


def _inventory(shards, spec):
    if [(s.pp, s.tp) for s in shards] != [
        (p, t) for p in range(spec.pp_size) for t in range(spec.tp_size)
    ]:
        raise ValueError("incomplete or unordered reshard group")
    if len({s.uuid for s in shards}) != len(shards):
        raise ValueError("duplicate device in reshard group")
    tensors = {}
    for shard in shards:
        for v in shard.regions:
            key = (v.shape, v.split, v.dtype, v.replicas)
            if (
                v.replicas < 1
                or spec.tp_size % v.replicas
                or tensors.setdefault(v.name, key) != key
            ):
                raise ValueError(f"inconsistent declarations for {v.name}")
    if not tensors:
        raise ValueError("empty reshard layout")
    return tensors


def plan(source, target, source_spec, target_spec, publication):
    """Validate and bind all tensor groups before issuing any read."""
    try:
        from mooncake.reshard import weight as mc
    except ImportError as exc:
        raise RuntimeError("Changing TP/PP requires mooncake.reshard.weight") from exc

    src = _inventory(source, source_spec)
    dst = _inventory(target, target_spec)
    if {s.uuid for s in source} & {s.uuid for s in target}:
        raise ValueError("reshard source and target devices overlap")
    if src.keys() != dst.keys():
        raise ValueError("reshard tensor inventories differ")
    # A row split in grouped MoE weights can lower to one read per
    # (expert, hidden row, source shard). Keep each plan within Mooncake's
    # existing budget, including when different PP stages own the weights.
    limit = mc.PlanningLimits().max_total_lowered_segments
    groups = {}
    for name, (shape, split, dtype, replicas) in src.items():
        if dst[name][:3] != (shape, split, dtype):
            raise ValueError(f"incompatible layout: {name}")
        key = replicas, dst[name][3]
        segments = (
            1
            if split is None
            else prod(shape[:split]) * (source_spec.tp_size // replicas)
        )
        batches, used = groups.get(key, ([], 0))
        if not batches or used + segments > limit:
            batches.append(set())
            used = 0
        batches[-1].add(name)
        groups[key] = batches, used + segments
    local = target_spec.pp_rank * target_spec.tp_size + target_spec.tp_rank
    prepared = []
    plans = ((key, names) for key, (batches, _) in groups.items() for names in batches)
    for i, ((a, b), names) in enumerate(plans):
        sp, sb = _compile(source, names, source_spec, a, publication, f"source:{i}")
        tp, tb = _compile(target, names, target_spec, b, publication, f"target:{i}")
        binding = tb[local]
        if not binding.fragments:
            continue
        # A batch may only cover some PP stages. Mooncake accepts bindings
        # only for participants that own fragments in this placement.
        sb = tuple(source_binding for source_binding in sb if source_binding.fragments)
        logical = mc.plan_placement_transfer_to_local_target(
            sp, tp, target_participant_id=binding.participant_id
        )
        bound = mc.bind_logical_transfer_plan(logical, (binding,), source_bindings=sb)
        prepared.append((bound, sp, sb, tp, binding))
    if sum(p[0].total_bytes for p in prepared) != sum(
        v.nbytes for v in target[local].regions
    ):
        raise ValueError("Mooncake plan does not cover the target")
    return prepared


def _leases(bindings):
    from mooncake.reshard.weight import MemoryRegistrationLease

    return tuple(
        MemoryRegistrationLease.from_fragment(
            f, lease_generation=b.generation, runtime_lease_id=b.lease_id
        )
        for b in bindings
        for f in b.fragments
    )


def execute(engine, prepared):
    from mooncake.reshard.weight import MooncakeTransferEngineReader

    reader = MooncakeTransferEngineReader(engine, max_batch_operations=8192)
    for bound, sp, sb, tp, b in prepared:
        receipts = reader.execute(
            bound,
            sp,
            sb,
            tp,
            b,
            source_pre_registered=True,
            source_registrations=_leases(sb),
            target_pre_registered=True,
            target_registrations=_leases((b,)),
            source_allocation_guards=immutable_weight_allocation_guards(sb),
            target_allocation_guards=immutable_weight_allocation_guards((b,)),
        )
        if sum(r.nbytes for r in receipts) != bound.total_bytes:
            raise RuntimeError("incomplete Mooncake weight transfer")

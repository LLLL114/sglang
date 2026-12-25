# SPDX-License-Identifier: Apache-2.0
"""Explicit stopped-epoch bridge over SGLang's canonical layout contracts."""

import os
import socket
from types import SimpleNamespace
from uuid import uuid4

import msgspec
from mooncake.reshard.weight.inplace import InplaceWeightResharder
from mooncake.reshard.weight.lifetime import (
    AcquiredWeightBinding,
    weight_allocation_fence,
)
from mooncake.reshard.weight.plan_cache import WeightTransferPlanCache
from mooncake.reshard.weight.te import (
    MemoryRegistrationLease,
    MooncakeTransferEngineReader,
)

from . import arena_weights, block_wire, endpoint_order, wire
from .mooncake_weight_adapter import build_mooncake_transfer_groups
from .weight_runtime_manifest import (
    ImmutableWeightRuntimeManifestBuilder,
    WeightParallelTopology,
    model_identity_from_config,
)


def _normalize_args(args):
    from sglang.srt.arg_groups.model_override_base import resolving_view

    cfg = resolving_view(args)
    return SimpleNamespace(
        tp_size=cfg.tp_size,
        dp_size=cfg.attn_dp_size,
        ep_size=cfg.ep_size,
        pp_size=cfg.pp_size,
        attn_cp_size=cfg.attn_cp_size,
        moe_dp_size=cfg.moe_dp_size,
        enable_dp_lm_head=cfg.enable_dp_lm_head,
        init_expert_location=cfg.init_expert_location,
        enable_eplb=cfg.enable_eplb,
        ep_num_redundant_experts=cfg.ep_num_redundant_experts,
        elastic_ep_backend=cfg.elastic_ep_backend,
        ep_join_mode=cfg.ep_join_mode,
    )


def _validate_layout(args):
    if args.tp_size < 1 or args.ep_size < 1 or args.tp_size % args.ep_size:
        raise ValueError("EP size must divide TP")
    if args.dp_size != 1:
        raise ValueError("unsupported attention-DP layout")
    for field in ("attn_cp_size", "moe_dp_size"):
        if getattr(args, field, 1) != 1:
            raise ValueError(f"unsupported topology: {field}")


def validate_transition(model, source, target):
    """Check the resident layout before destroying any source groups."""
    from mooncake.engine import TransferEngine

    if not hasattr(TransferEngine, "reset_reshard_peers_quiescent"):
        raise ValueError("Mooncake does not support same-worker reshard")
    old, new = _normalize_args(source), _normalize_args(target)
    _validate_layout(old)
    _validate_layout(new)
    _validate_placement(old, new)
    if (
        old.tp_size * old.pp_size != new.tp_size * new.pp_size
        or old.dp_size != new.dp_size
    ):
        raise ValueError("Reshard requires unchanged worker count and attention DP")
    block_wire.parts(old, new)
    block_wire.parts(old, new, attention=True)
    if old.pp_size != new.pp_size:
        if new.pp_size > model.config.num_hidden_layers:
            raise ValueError("Target PP exceeds the number of transformer layers")
        if model.config.num_attention_heads % new.tp_size:
            raise ValueError("Target TP must divide the attention heads")
    experts = wire.expert_count(model.config)
    if (
        not experts
        or experts % new.ep_size
        or model.config.moe_intermediate_size % (new.tp_size // new.ep_size)
    ):
        raise ValueError(
            "Target layout does not divide the model's experts or intermediate width"
        )
    plan = _build_plan(model)
    if plan.derived_state and old.pp_size != new.pp_size:
        raise ValueError("Cannot retain derived state across PP changes")
    plan.validate_bindings(model)
    plan.validate_derived_state(model)
    parameters = arena_weights.parameter_slots(model)
    if len({id(t) for t in parameters.values()}) != len(parameters):
        raise ValueError("Tied parameter slots are not supported by in-place reshard")
    arena_weights.source_chunks(parameters, set(parameters))
    return plan.derived_state


def _build_plan(model, *, meta=False):
    from sglang.srt.weight_sharding import describe_weight_shards

    from .admission import validate_weight_model

    validate_weight_model(model, model.config, allow_meta=meta)
    plan = describe_weight_shards(model, allow_meta=meta)
    if not any(t.partition.kind == "expert" for t in plan.tensors):
        raise ValueError("In-place reshard requires routed expert weights")
    return plan


def _manifest(model, plan, args, rank, endpoint, epoch, phase, model_id, parameters):
    moe_tp = args.tp_size // args.ep_size
    return ImmutableWeightRuntimeManifestBuilder(
        model=model,
        layout_plan=plan,
        topology=WeightParallelTopology(
            tp_rank=rank % moe_tp,
            tp_size=moe_tp,
            pp_rank=rank // args.tp_size,
            pp_size=args.pp_size,
            ep_rank=rank % args.tp_size // moe_tp,
            ep_size=args.ep_size,
        ),
    ).bind_views(
        device="cuda",
        parameters=parameters,
        model_id=model_id,
        revision="live-weights",
        instance_id=f"{phase}:{epoch}:{rank}",
        worker_id=f"worker-{rank}",
        endpoint=endpoint,
    )


def _validate_placement(old_args, target_args):
    for phase, args in (("source", old_args), ("target", target_args)):
        if (
            args.init_expert_location != "trivial"
            or args.enable_eplb
            or args.ep_num_redundant_experts != 0
            or args.elastic_ep_backend is not None
            or args.ep_join_mode is not None
        ):
            raise ValueError(
                f"{phase} requires static trivial expert placement without EPLB, "
                "redundant experts or elastic EP"
            )
    if old_args.enable_dp_lm_head != target_args.enable_dp_lm_head:
        raise ValueError("changing DP LM-head mode is unsupported")


def _validate_models(old_model, new_model, old_args, target_args, rank):
    _validate_layout(old_args)
    _validate_layout(target_args)
    size = old_args.tp_size * old_args.pp_size
    if size != target_args.tp_size * target_args.pp_size or not 0 <= rank < size:
        raise ValueError("rank outside the same fleet")
    _validate_placement(old_args, target_args)
    if model_identity_from_config(old_model.config) != model_identity_from_config(
        new_model.config
    ):
        raise ValueError("source and target model identities differ")
    sources = arena_weights.parameter_slots(old_model)
    targets = arena_weights.parameter_slots(new_model)
    if old_args.pp_size == target_args.pp_size and sources.keys() != targets.keys():
        raise ValueError("source and target parameter inventories differ")
    arena_weights.chunks(targets, targets)
    devices = {p.device for p in sources.values()}
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        raise ValueError("source parameters must share the local CUDA device")
    if any(not p.is_meta for p in targets.values()):
        raise ValueError("target parameters must be meta before the stopped epoch")
    if len({id(p) for p in targets.values()}) != len(targets):
        raise ValueError("tied target storage is unsupported")
    spans = sorted(
        (p.data_ptr(), p.data_ptr() + p.numel() * p.element_size())
        for p in sources.values()
    )
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("tied or overlapping source storage is unsupported")
    if any(
        not p.is_contiguous() or p.numel() * p.element_size() > arena_weights.CAP_BYTES
        for p in sources.values()
    ):
        raise ValueError("source parameters must be contiguous and fit arena chunks")
    buffers = dict(old_model.named_buffers(remove_duplicate=False))
    for name, value in new_model.named_buffers(remove_duplicate=False):
        # New stage-local layer names may reference the same cached RoPE buffer.
        if (
            name not in buffers
            and value.is_cuda
            and any(value is b for b in buffers.values())
        ):
            continue
        original = buffers.get(name)
        if (
            original is None
            or value.shape != original.shape
            or value.dtype != original.dtype
            or (not value.is_meta and value is not original)
        ):
            raise ValueError("target buffers must match local source buffers")


def bind_weights(
    old_model,
    new_model,
    old_args,
    target_args,
    rank,
    *,
    engine=None,
    group=None,
    mode="rollback",
):
    """Keep all source layers for rollback, or retire them one by one."""
    global _STATE, _EPOCH
    from dataclasses import replace

    import torch
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel

    from ..coordinator import sync_result
    from . import windows
    from .admission import bind_target_attributes, validate_weight_model

    world = get_parallel().world_group if dist.is_initialized() else None
    with sync_result(group=world):
        old_args, target_args = _normalize_args(old_args), _normalize_args(target_args)

        if group is None:
            from sglang.srt.runtime_context import get_parallel

            group = get_parallel().world_group.cpu_group
        size = old_args.tp_size * old_args.pp_size
        if dist.get_world_size(group) != size or dist.get_rank(group) != rank:
            raise ValueError("requires the same global-rank-ordered workers")
        if _PARKED:
            raise RuntimeError("unresolved transition; restart the complete fleet")
        if os.environ.get("MC_INTRANODE_NVLINK", "").lower() not in ("1", "true"):
            raise ValueError("MC_INTRANODE_NVLINK must select the native route")
        _validate_models(old_model, new_model, old_args, target_args, rank)
        if next(old_model.parameters()).device.index != torch.cuda.current_device():
            raise ValueError("source model must use the current device")
        moving_layers = old_args.pp_size != target_args.pp_size
        source_plan = _build_plan(old_model)
        target_plan = _build_plan(new_model, meta=True)
        wire.validate_plan_topology(source_plan, old_args, rank, old_model.config)
        wire.validate_plan_topology(target_plan, target_args, rank, new_model.config)
        for model, args, peer in (
            (old_model, old_args, target_args),
            (new_model, target_args, old_args),
        ):
            block_wire.validate(
                dict(model.named_parameters()),
                block_wire.parts(args, peer),
                attention_blocks=block_wire.parts(args, peer, attention=True),
            )
        # PP moves whole layers. A locally unchanged replica may still be required
        # by another stage, so keep both complete global inventories in the plan.
        aliases = set() if moving_layers else wire.alias_names(source_plan, target_plan)
        # For an EP-only change, MLA projections are still the same local
        # weights. Keep their already processed state, never rerun the raw loader.
        if target_plan.derived_state:
            if (
                old_args.dp_size != target_args.dp_size
                or source_plan.derived_state != target_plan.derived_state
                or any(
                    ".self_attn." in name and name not in aliases
                    for name, _ in old_model.named_parameters()
                )
            ):
                raise ValueError(
                    "Cannot retain derived state across attention layout changes"
                )
            source_plan.validate_derived_state(old_model)
            arena_weights.retain_derived(
                old_model, new_model, target_plan.derived_state
            )
        parameters = arena_weights.parameter_slots(old_model)
        arena_weights.source_chunks(parameters, set(parameters) - aliases)
        source_template = wire.build_wire_plan(
            old_model, source_plan, old_args, target_args, old_model.config
        ).detach(old_model)
        target_template = wire.build_wire_plan(
            new_model, target_plan, target_args, old_args, new_model.config
        ).detach(new_model)
        # Layout plans own tensor references and must not pin replaced allocations.
        del source_plan, target_plan
        if engine is None:
            if _STATE is None:
                from mooncake.engine import TransferEngine

                candidate = TransferEngine()
                if candidate.initialize(
                    "127.0.0.1", "P2PHANDSHAKE", "nvlink_intra", ""
                ):
                    raise RuntimeError("native initialize failed")
                _STATE = candidate
            engine = _STATE
        if any(
            not callable(getattr(engine, name, None))
            for name in (
                "register_memory",
                "unregister_memory",
                "get_rpc_port",
                "batch_transfer_sync_read",
                "reset_reshard_peers_quiescent",
            )
        ):
            raise TypeError("engine lacks same-fleet native APIs")
        target_parameters = arena_weights.parameter_slots(new_model)
        model_id = model_identity_from_config(old_model.config)
        cache = _plan_cache()

    def gather(value):
        result = [None] * size
        dist.all_gather_object(result, value, group=group)
        return result

    _EPOCH += 1
    epoch = _EPOCH
    endpoint = f"127.0.0.1:{engine.get_rpc_port()}"
    startup = gather(
        (
            endpoint,
            cache.enabled,
            cache.cache_info().maxsize,
            socket.gethostname(),
            str(torch.cuda.get_device_properties().uuid),
        )
    )
    if len({item[1:3] for item in startup}) != 1:
        raise ValueError("plan cache settings must agree across workers")
    if (
        len({item[3] for item in startup}) != 1
        or len({item[4] for item in startup}) != size
    ):
        raise ValueError("same-fleet transfer requires distinct GPUs on one host")
    endpoints = [item[0] for item in startup]
    if len(set(endpoints)) != size:
        raise ValueError("workers must publish distinct native endpoints")

    # Interleave the finer PP partition on the same, rank-independent schedule.
    partition = (
        parameters if old_args.pp_size >= target_args.pp_size else target_parameters
    )
    stages = gather(tuple(sorted({windows.layer_id(n) for n in partition} - {-1})))
    order = windows.schedule(stages)
    if sorted(order[1:]) != list(range(old_model.config.num_hidden_layers)):
        raise ValueError("PP ranks must cover every layer exactly once")
    if mode == "rollback":
        costs = gather(windows.pack_sizes(parameters, old_args, target_args))
        batches = list(windows.batches(order, costs, arena_weights.CAP_BYTES))
    else:
        batches = [[i] for i in order]
    with sync_result(group=world):
        window = {idx: i for i, layers in enumerate(batches) for idx in layers}
        if mode == "streaming":
            arena_weights.separate_retained_storage(
                torch, old_model, parameters, aliases
            )
        source_windows = windows.split(source_template, window)
        target_windows = windows.split(target_template, window)

    executor = endpoint_order.make_executor(
        engine,
        rank=rank,
        target_attention_tp=target_args.tp_size // target_args.dp_size,
        local_endpoint=endpoint,
        endpoints=endpoints,
        # A PP rank without a destination issues no reads. All ranks fence the
        # entire window below, including participants with empty inventories.
        phase_barrier=lambda: None,
    )
    resharder = InplaceWeightResharder(
        MooncakeTransferEngineReader(engine, transfer_executor=executor),
        plan_cache=cache,
    )
    allocated = {}
    profile = dict(
        mode=mode,
        collective_epoch=epoch,
        wire_bytes=0,
        operation_count=0,
        windows=0,
        alias_names=sorted(aliases),
    )
    for index in range(len(batches)):
        with sync_result(group=world):
            src_names, src_plan = source_windows[index]
            dst_names, dst_plan = target_windows[index]
            src = block_wire.packed_sources(
                {n: parameters[n] for n in src_names}, old_args, target_args
            )
            retained_names = aliases.intersection(dst_names)
            dst = arena_weights.allocate_parameters(
                torch,
                {n: target_parameters[n] for n in dst_names},
                parameters,
                retained_names,
                {},
            )
            allocated.update(dst)
            sm = _manifest(
                old_model,
                src_plan,
                old_args,
                rank,
                endpoint,
                epoch,
                f"source-{index}",
                model_id,
                src,
            )
            # Retained parameters must never receive a write, including padding.
            if retained_names:
                dst_plan = replace(
                    dst_plan,
                    views=tuple(
                        v
                        for v in dst_plan.views
                        if v.parameter_names[0] not in retained_names
                    ),
                )
            tm = _manifest(
                new_model,
                dst_plan,
                target_args,
                rank,
                endpoint,
                epoch,
                f"target-{index}",
                model_id,
                dst,
            )
            torch.cuda.synchronize()
        sources, targets = zip(*gather((sm, tm)))
        sources, targets = wire.close_inventory(sources, targets)
        if sources:
            _transfer_window(
                world,
                engine,
                endpoints,
                rank,
                executor,
                resharder,
                sources,
                targets,
                old_args,
                target_args,
                src,
                dst,
                profile,
            )
        with sync_result(group=world):
            block_wire.convert(
                {n: t for n, t in dst.items() if n not in aliases},
                block_wire.parts(target_args, old_args),
                pack=False,
                attention_blocks=block_wire.parts(
                    target_args, old_args, attention=True
                ),
            )
            torch.cuda.synchronize()
            del src, dst
            if mode == "streaming":
                windows.retire(parameters, src_names, aliases)
            profile["windows"] += 1
    with sync_result(group=world):
        arena_weights.install_target(torch, new_model, allocated, old_model)
        validate_weight_model(new_model, new_model.config)
        bind_target_attributes(new_model)
        rebound = target_template.rebind(new_model)
        replace(
            rebound,
            initializations=tuple(
                r
                for r in rebound.initializations
                if r.parameter_names[0] not in aliases
            ),
        ).initialize_local_regions()
        torch.cuda.synchronize()
    profile.update(
        endpoint_order_profiles=executor.profiles,
        plan_cache=dict(enabled=cache.enabled, **cache.cache_info()._asdict()),
    )
    return profile


def _transfer_window(
    world,
    engine,
    endpoints,
    rank,
    executor,
    resharder,
    sources,
    targets,
    old_args,
    target_args,
    src,
    dst,
    profile,
):
    """Hold each window through terminal reads, unregister and peer reset."""
    import torch

    from ..coordinator import sync_result

    with sync_result(group=world):
        contracts = build_mooncake_transfer_groups(
            sources,
            targets,
            source_parallel_layout=old_args,
            target_parallel_layout=target_args,
        )
        groups = []
        all_bindings = []
        for source, bindings, target, destinations in contracts.values():
            # A PP rank can own no part of this layer. Its topology entry
            # remains, but Mooncake accepts bindings only for nonempty parts.
            bindings = tuple(b for b in bindings if b.fragments)
            groups.append((source, bindings, target, destinations[rank]))
            all_bindings.extend((*bindings, *destinations))
        spans = registration_spans(groups, rank)
    registered = []
    retained = dict(
        source=src,
        target=dst,
        engine=engine,
        resharder=resharder,
        groups=groups,
        registered=registered,
    )
    scope = CollectiveScope(all_bindings, retained)
    _PARKED.append(retained)
    try:
        with sync_result(group=world):
            for address, size in sorted(spans):
                if engine.register_memory(address, size):
                    raise RuntimeError("native registration failed")
                registered.append(address)
        with sync_result(group=world):
            for source, bindings, target, destination in groups:
                if not destination.fragments:
                    continue
                receipts = execute(
                    resharder,
                    source,
                    bindings,
                    target,
                    destination,
                    scope,
                    target_pre_registered=True,
                )
                profile["wire_bytes"] += sum(r.nbytes for r in receipts)
                profile["operation_count"] += sum(r.operation_count for r in receipts)
            torch.cuda.synchronize()
    finally:
        # An unresolved native operation must never outlive its allocation.
        with sync_result(group=world):
            torch.cuda.synchronize()
            if executor.pending_transfer_ids():
                raise RuntimeError("pending native transfers require a group restart")
        with sync_result(group=world):
            for address in registered:
                if engine.unregister_memory(address):
                    raise RuntimeError("native unregister failed")
        with sync_result(group=world):
            if engine.reset_reshard_peers_quiescent(
                [e for i, e in enumerate(endpoints) if i != rank]
            ):
                raise RuntimeError("native peer reset failed")
        scope.active, scope.owners = False, None
        _PARKED.pop()


def registration_leases(bindings):
    return tuple(
        MemoryRegistrationLease(
            **{
                name: getattr(f, name)
                for name in (
                    "fragment_id",
                    "address",
                    "nbytes",
                    "worker_id",
                    "device",
                    "itemsize",
                    "local_shape",
                    "strides_bytes",
                    "storage_offset_bytes",
                    "storage_address",
                    "storage_nbytes",
                )
            },
            lease_generation=b.generation,
            runtime_lease_id=b.lease_id,
        )
        for b in bindings
        for f in b.fragments
    )


class EpochPin(msgspec.Struct):
    fence: object
    epoch_scope: object

    def release_after_terminal(self, terminal_state):
        # Framework collective scope, not this token, owns all source tensors.
        self.epoch_scope = None


class EpochGuard(msgspec.Struct):
    binding: object
    scope: object

    def acquire(self, *, transfer_id, expected_binding, required_fragment_ids):
        self.scope.assert_active(self.binding)
        if expected_binding != self.binding:
            raise ValueError("collective epoch binding changed")
        return AcquiredWeightBinding(
            self.binding,
            EpochPin(
                weight_allocation_fence(
                    self.binding, required_fragment_ids, token_id=uuid4().hex
                ),
                self.scope,
            ),
        )


def execute(
    resharder,
    source,
    sources,
    target,
    destination,
    scope,
    *,
    target_pre_registered=False,
):
    """Scope must pin local owners until successful world barrier; failure parks.

    Remote guards attest the collective epoch protocol, not remote object
    ownership. Caller registers whole CUDA allocation spans before this call,
    and unregisters/resets native peers only after world completion.
    """
    guards = {(b.instance_id, b.participant_id): EpochGuard(b, scope) for b in sources}
    return resharder.execute(
        source,
        sources,
        target,
        destination,
        source_registrations=registration_leases(sources),
        target_pre_registered=target_pre_registered,
        target_registrations=(
            registration_leases((destination,)) if target_pre_registered else None
        ),
        source_allocation_guards=guards,
        target_allocation_guards={
            (destination.instance_id, destination.participant_id): EpochGuard(
                destination, scope
            )
        },
    )


_PARKED = []
_STATE = None
_EPOCH = 0
_PLAN_CACHE = None


def _plan_cache():
    global _PLAN_CACHE
    settings = WeightTransferPlanCache.from_environment()
    if _PLAN_CACHE is None:
        _PLAN_CACHE = settings
    elif (_PLAN_CACHE.enabled, _PLAN_CACHE.cache_info().maxsize) != (
        settings.enabled,
        settings.cache_info().maxsize,
    ):
        raise ValueError("plan cache settings cannot change during the process")
    return _PLAN_CACHE


class CollectiveScope:
    """Attest frozen rank snapshots while each rank pins its own model."""

    def __init__(self, bindings, owners):
        self.bindings, self.owners = tuple(bindings), owners
        self.active = True

    def assert_active(self, binding):
        if not self.active or binding not in self.bindings:
            raise ValueError("inactive collective epoch")


def _cuda_span(address):
    import ctypes

    driver = ctypes.CDLL("libcuda.so.1")
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    query = driver.cuMemGetAddressRange_v2
    query.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_uint64,
    ]
    query.restype = ctypes.c_int
    if query(ctypes.byref(base), ctypes.byref(size), address):
        raise RuntimeError("CUDA allocation span query failed")
    return base.value, size.value


def registration_spans(groups, rank, span_query=_cuda_span):
    """Register every bound local backing allocation, including needed aliases."""
    spans, storage_spans = set(), {}
    for _, sources, _, destination in groups:
        local = [b for b in sources if b.participant_id == f"worker-{rank}"]
        for binding_manifest in (*local, destination):
            for fragment in binding_manifest.fragments:
                if fragment.storage_address not in storage_spans:
                    storage_spans[fragment.storage_address] = span_query(
                        fragment.address
                    )
                address, size = storage_spans[fragment.storage_address]
                if (
                    fragment.storage_address < address
                    or fragment.storage_address + fragment.storage_nbytes
                    > address + size
                ):
                    raise RuntimeError(
                        "bound storage extends beyond native registration span"
                    )
                spans.add((address, size))
    return spans

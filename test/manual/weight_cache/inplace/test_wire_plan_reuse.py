# SPDX-License-Identifier: Apache-2.0
"""Stopped epochs reuse compact wire geometry with fresh physical validation."""

import gc
import weakref
import zlib
from dataclasses import replace
from math import prod
from types import SimpleNamespace

import pytest
import torch
from msgspec.structs import replace as replace_struct

from sglang.srt.weight_cache.inplace import arena_weights, block_wire, wire
from sglang.srt.weight_cache.inplace.mooncake_weight_adapter import (
    build_mooncake_transfer_groups,
)
from sglang.srt.weight_cache.inplace.weight_runtime_manifest import (
    ImmutableWeightRuntimeManifestBuilder,
    WeightParallelTopology,
)
from sglang.srt.weight_sharding import (
    WeightLayoutBuilder,
    WeightManifestError,
    WeightPartition,
)


def fixture(args, rank, *, initialized):
    expert_tp = 8 // args.ep_size
    expert_rank, ep_rank = rank % expert_tp, rank // expert_tp
    local_i, local_e, hidden = 8 // expert_tp, 8 // args.ep_size, 8
    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    model.experts.w13_weight = torch.nn.Parameter(
        torch.empty(local_e, 2 * local_i, hidden, dtype=torch.bfloat16)
    )
    model.experts.w2_weight = torch.nn.Parameter(
        torch.empty(local_e, hidden, local_i, dtype=torch.bfloat16)
    )
    model.self_attn = torch.nn.Module()
    model.self_attn.o_proj = torch.nn.Linear(
        8 // (8 // args.dp_size), 8, bias=False, dtype=torch.bfloat16
    )
    builder = WeightLayoutBuilder(model)
    partition = WeightPartition(kind="expert", rank=expert_rank, size=expert_tp, dim=2)
    first, start = ep_rank * local_e, expert_rank * local_i
    builder.region(
        model.experts.w13_weight,
        "experts.w13_weight.grouped",
        global_shape=(8, 2, 8, hidden),
        global_offset=(first, 0, start, 0),
        local_shape=(local_e, 2, local_i, hidden),
        partition=partition,
    )
    builder.region(
        model.experts.w2_weight,
        "experts.w2_weight.grouped",
        global_shape=(8, hidden, 8),
        global_offset=(first, 0, start),
        partition=partition,
    )
    attn_tp = 8 // args.dp_size
    width = 8 // attn_tp
    builder.region(
        model.self_attn.o_proj.weight,
        "self_attn.o_proj.weight",
        global_shape=(8, 8),
        global_offset=(0, (rank % attn_tp) * width),
        partition=WeightPartition(rank=rank % attn_tp, size=attn_tp, dim=1),
    )
    plan = builder.build()
    with torch.no_grad():
        for view in plan.views:
            canonical = (
                torch.arange(prod(view.global_shape)).reshape(view.global_shape)
                + zlib.crc32(view.tensor_id.encode()) % 127
            ) % 251
            slices = tuple(
                slice(start, start + size)
                for start, size in zip(view.global_offset, view.local_shape)
            )
            local = canonical[slices].contiguous().flatten().to(torch.bfloat16)
            view.parameter.flatten().narrow(
                0, view.byte_offset // 2, local.numel()
            ).copy_(local if initialized else torch.zeros_like(local))
    manifest = ImmutableWeightRuntimeManifestBuilder(
        model=model,
        layout_plan=plan,
        topology=WeightParallelTopology(
            tp_rank=expert_rank,
            tp_size=expert_tp,
            ep_rank=ep_rank,
            ep_size=args.ep_size,
        ),
        allowed_devices=("cpu",),
    ).build(
        model_id="test",
        revision="test",
        instance_id=f"{'s' if initialized else 't'}:{rank}",
        worker_id=f"worker-{rank}",
        endpoint=f"host:{rank}",
    )
    return model, plan, manifest


def test_meta_template_keeps_no_parameter_attributes():
    model = torch.nn.Linear(4, 4, bias=False)
    model.weight.weight_loader = lambda: model
    builder = WeightLayoutBuilder(model)
    builder.region(model.weight, "weight", global_shape=(4, 4))
    plan = builder.build()
    template = plan.detach(model)
    view = template.views[0]
    assert view.parameter is None
    assert view.tid == template.physical.registered_tids()["weight"]
    assert template.physical.tensors[view.tid].shape == [4, 4]
    previous = weakref.ref(model.weight)
    del plan, builder
    enabled = gc.isenabled()
    gc.disable()
    try:
        model.weight = torch.nn.Parameter(torch.ones(4, 4))
        assert previous() is None
        rebound = template.rebind(model)
        assert rebound.views[0].parameter is model.weight
        rebound.validate_bindings(model)
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("mutation", ["shape", "stride", "dtype", "names", "alias"])
def test_rebind_rejects_changed_contract(mutation):
    args = SimpleNamespace(tp_size=8, ep_size=1, dp_size=1)
    model, plan, _ = fixture(args, 0, initialized=True)
    small = wire.build_wire_plan(
        model,
        plan,
        args,
        args,
        SimpleNamespace(num_experts=8, hidden_size=8, moe_intermediate_size=8),
    )
    template = small.detach(model)
    original = model.experts.w2_weight
    if mutation == "shape":
        model.experts.w2_weight = torch.nn.Parameter(original.reshape(8, 1, 8))
    elif mutation == "stride":
        model.experts.w2_weight = torch.nn.Parameter(
            torch.empty_strided(original.shape, (8, 1, 8), dtype=original.dtype)
        )
    elif mutation == "dtype":
        model.experts.w2_weight = torch.nn.Parameter(original.float())
    elif mutation == "names":
        model.experts.other = model.experts.w2_weight
        del model.experts.w2_weight
    else:
        model.experts.alias = model.experts.w2_weight
    with pytest.raises(WeightManifestError):
        template.rebind(model)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_padding_only_declarations_buffers_and_derived_state_survive(device):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty(8, device=device))
    model.register_buffer("rope", torch.ones(4))
    model.ready = True
    builder = WeightLayoutBuilder(model, allow_meta=device == "meta")
    builder.declare(model.weight, "padding_only", global_shape=(8,))
    builder.initialize(model.weight, byte_offset=0, nbytes=32, value=0)
    builder.local_buffer("rope")
    builder.derived("ready")
    plan = builder.build()
    args = SimpleNamespace(tp_size=8, ep_size=1, dp_size=1)
    small = wire.build_wire_plan(model, plan, args, args, SimpleNamespace())
    expected = tuple(
        replace_struct(t, layout_fingerprint="sglang:inplace-grouped-block-v1")
        for t in plan.tensors
    )
    assert small.tensors == expected
    template = small.detach(model)
    if device == "meta":
        model.weight = torch.nn.Parameter(torch.empty(8))
    rebound = template.rebind(model)
    rebound.initialize_local_regions()
    assert torch.equal(model.weight, torch.zeros(8))
    assert rebound.tensors == expected
    assert rebound.local_buffers == frozenset({"rope"})
    assert rebound.derived_state == ("ready",)
    model.ready = None
    with pytest.raises(WeightManifestError, match="derived"):
        template.rebind(model)


def test_rebind_checks_partial_overlap_and_initialization_range():
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(torch.empty(8))
    model.b = torch.nn.Parameter(torch.empty(8))
    builder = WeightLayoutBuilder(model)
    builder.region(model.a, "a", global_shape=(4,), local_shape=(4,))
    builder.initialize(model.a, byte_offset=16, nbytes=16, value=0)
    builder.region(model.b, "b", global_shape=(8,))
    template = builder.build().detach(model)
    bad = replace(
        template,
        initializations=(replace(template.initializations[0], nbytes=20),),
    )
    with pytest.raises(WeightManifestError, match="out of bounds"):
        bad.rebind(model)
    arena = torch.empty(12)
    model.a = torch.nn.Parameter(arena[:8])
    model.b = torch.nn.Parameter(arena[4:])
    with pytest.raises(WeightManifestError, match="overlapping registered"):
        template.rebind(model)


def test_target_meta_becomes_physical():
    model = torch.nn.Linear(4, 4, bias=False, device="meta")
    builder = WeightLayoutBuilder(model, allow_meta=True)
    builder.region(model.weight, "weight", global_shape=(4, 4))
    args = SimpleNamespace(tp_size=8, ep_size=1, dp_size=1)
    plan = wire.build_wire_plan(model, builder.build(), args, args, SimpleNamespace())
    template = plan.detach(model)
    model.weight = torch.nn.Parameter(torch.ones(4, 4))
    rebound = template.rebind(model)
    assert rebound.views[0].parameter is model.weight
    rebound.validate_bindings(model)


def test_alias_filter_preserves_other_parameters_of_the_same_tensor():
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(torch.ones(4))
    model.b = torch.nn.Parameter(torch.ones(4))
    builder = WeightLayoutBuilder(model)
    builder.region(model.a, "shared", global_shape=(8,), local_shape=(4,))
    builder.region(
        model.b, "shared", global_shape=(8,), global_offset=(4,), local_shape=(4,)
    )
    plan = builder.build()
    manifest = ImmutableWeightRuntimeManifestBuilder(
        model=model,
        layout_plan=plan,
        topology=WeightParallelTopology(),
        allowed_devices=("cpu",),
    ).build(model_id="m", revision="r", instance_id="i", worker_id="w", endpoint="e")
    remaining = wire.exclude_parameters(manifest, plan, {"a"})
    assert len(remaining.fragments) == 1
    assert remaining.fragments[0].tensor_id == "shared"
    assert remaining.fragments[0].address == model.b.data_ptr()


def test_full_padding_rank_preserves_declarations_and_existing_participation_limit():
    pytest.importorskip("mooncake.reshard.weight.inplace")

    args = SimpleNamespace(tp_size=8, ep_size=1, dp_size=1, pp_size=1)
    manifests, canonical_manifests = [], []
    for rank in range(8):
        model = torch.nn.Linear(1, 1, bias=False)
        builder = WeightLayoutBuilder(model)
        partition = WeightPartition(rank=rank, size=8, dim=0)
        builder.declare(
            model.weight, "weight", global_shape=(1, 1), partition=partition
        )
        if rank == 0:
            builder.region(
                model.weight, "weight", global_shape=(1, 1), partition=partition
            )
        else:
            builder.initialize(model.weight, byte_offset=0, nbytes=4, value=0)
        canonical = builder.build()
        canonical_manifests.append(
            ImmutableWeightRuntimeManifestBuilder(
                model=model,
                layout_plan=canonical,
                topology=WeightParallelTopology(tp_rank=rank, tp_size=8),
                allowed_devices=("cpu",),
            ).build(
                model_id="m",
                revision="r",
                instance_id=f"i-{rank}",
                worker_id=f"worker-{rank}",
                endpoint=f"host:{rank}",
            )
        )
        small = wire.build_wire_plan(model, canonical, args, args, SimpleNamespace())
        template = small.detach(model)
        rebound = template.rebind(model)
        manifest = ImmutableWeightRuntimeManifestBuilder(
            model=model,
            layout_plan=rebound,
            topology=WeightParallelTopology(tp_rank=rank, tp_size=8),
            allowed_devices=("cpu",),
        ).build(
            model_id="m",
            revision="r",
            instance_id=f"i-{rank}",
            worker_id=f"worker-{rank}",
            endpoint=f"host:{rank}",
        )
        manifests.append(manifest)
    assert all(
        m.tensors[0].layout_fingerprint == "sglang:inplace-grouped-block-v1"
        for m in manifests
    )
    for values in (canonical_manifests, manifests):
        with pytest.raises(
            ValueError, match="missing or unexpected split-axis participant"
        ):
            build_mooncake_transfer_groups(
                values, values, source_parallel_layout=args, target_parallel_layout=args
            )


def test_controlled_replacements_preserve_layer_semantics_and_release_old_tensors():
    source_args = SimpleNamespace(tp_size=8, ep_size=8, dp_size=1)
    target_args = SimpleNamespace(tp_size=8, ep_size=1, dp_size=1)
    config = SimpleNamespace(num_experts=8, hidden_size=8, moe_intermediate_size=8)
    source, source_plan, _ = fixture(source_args, 0, initialized=True)
    target, target_plan, _ = fixture(target_args, 0, initialized=False)
    for model, args in ((source, source_args), (target, target_args)):
        model.config = config
        model.experts.quant_method = SimpleNamespace(
            runner=SimpleNamespace(runner_backend=object()),
            with_bias=False,
            w13_swiglu_interleaved=False,
        )
        model.experts.moe_tp_size = 8 // args.ep_size
        model.experts.moe_ep_rank = 0
        model.experts.layer_id = 0
        model.experts.tp_group = object()
        model.experts.w13_weight.weight_loader = lambda *args: None

    def semantics(model):
        method = model.experts.quant_method
        return (
            tuple(
                (name, type(module), id(module))
                for name, module in model.named_modules()
            ),
            id(model.config),
            id(method),
            id(method.runner),
            id(method.runner.runner_backend),
            method.with_bias,
            method.w13_swiglu_interleaved,
            model.experts.moe_tp_size,
            model.experts.moe_ep_rank,
            model.experts.layer_id,
            id(model.experts.tp_group),
            id(model.experts.w13_weight.weight_loader),
        )

    source_semantics, target_semantics = semantics(source), semantics(target)
    aliases = wire.alias_names(source_plan, target_plan)
    source_template = wire.build_wire_plan(
        source, source_plan, source_args, target_args, config
    ).detach(source)
    target_template = wire.build_wire_plan(
        target, target_plan, target_args, source_args, config
    ).detach(target)
    del source_plan, target_plan
    parameters = dict(source.named_parameters())
    references = [
        weakref.ref(p) for name, p in parameters.items() if name not in aliases
    ]
    cuda = SimpleNamespace(
        synchronize=lambda: None,
        memory_allocated=lambda: 0,
        memory_reserved=lambda: 0,
        max_memory_allocated=lambda: 0,
        memory_snapshot=lambda: [],
        empty_cache=lambda: None,
    )
    cpu = SimpleNamespace(
        cuda=cuda, empty=torch.empty, no_grad=torch.no_grad, nn=torch.nn
    )
    profile, owners = {}, []
    arena_weights.compact_source(
        cpu, source, parameters, set(parameters) - aliases, profile, owners
    )
    assert all(reference() is None for reference in references)
    block_wire.convert(parameters, 8, pack=True)
    allocated = {
        name: parameters[name] if name in aliases else torch.empty_like(value)
        for name, value in target.named_parameters()
    }
    arena_weights.install_target(torch, target, allocated, source)
    assert semantics(source) == source_semantics
    assert semantics(target) == target_semantics
    source_template.rebind(source)
    target_template.rebind(target)


def test_48_layer_meta_moe_target_retains_all_packed_blocks():

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for _ in range(48):
        layer = torch.nn.Module()
        layer.experts = torch.nn.Module()
        layer.experts.w13_weight = torch.nn.Parameter(
            torch.empty(16, 32, 16, device="meta", dtype=torch.bfloat16)
        )
        layer.experts.w2_weight = torch.nn.Parameter(
            torch.empty(16, 16, 16, device="meta", dtype=torch.bfloat16)
        )
        model.layers.append(layer)
    builder = WeightLayoutBuilder(model, allow_meta=True)
    for index, layer in enumerate(model.layers):
        builder.region(
            layer.experts.w13_weight,
            f"layers.{index}.experts.w13_weight.grouped",
            global_shape=(128, 2, 16, 16),
            local_shape=(16, 2, 16, 16),
            partition=WeightPartition(kind="expert", dim=2),
        )
        builder.region(
            layer.experts.w2_weight,
            f"layers.{index}.experts.w2_weight.grouped",
            global_shape=(128, 16, 16),
            partition=WeightPartition(kind="expert", dim=2),
        )
    canonical = builder.build()
    args = SimpleNamespace(tp_size=8, ep_size=8, dp_size=1)
    peer = SimpleNamespace(tp_size=8, ep_size=1, dp_size=1)
    small = wire.build_wire_plan(
        model,
        canonical,
        args,
        peer,
        SimpleNamespace(num_experts=128, hidden_size=16, moe_intermediate_size=16),
    )
    assert len(canonical.views) == 48 * 2 and len(small.views) == 48 * (1 + 8)
    template = small.detach(model)
    for layer in model.layers:
        layer.experts.w13_weight = torch.nn.Parameter(
            torch.empty_like(layer.experts.w13_weight, device="cpu")
        )
        layer.experts.w2_weight = torch.nn.Parameter(
            torch.empty_like(layer.experts.w2_weight, device="cpu")
        )
    rebound = template.rebind(model)
    assert len(rebound.views) == len(small.views)
    rebound.validate_bindings(model)


def test_stable_worker_mapping_rejects_permuted_workers():

    args = SimpleNamespace(tp_size=8, dp_size=1, ep_size=8, pp_size=1)
    owners = [fixture(args, rank, initialized=True) for rank in range(8)]
    manifests = [item[2] for item in owners]
    targets = list(manifests)
    targets[0] = replace_struct(targets[0], worker_id="worker-1")
    targets[1] = replace_struct(targets[1], worker_id="worker-0")
    with pytest.raises(WeightManifestError, match="matching workers"):
        build_mooncake_transfer_groups(
            manifests, targets, source_parallel_layout=args, target_parallel_layout=args
        )


def test_pp_transition_infers_tp_and_checks_stage_local_ep():
    source = SimpleNamespace(tp_size=8, pp_size=1, ep_size=2)
    assert wire.resolve_target_layout(source, None, 2) == (4, 2, 2)
    assert wire.resolve_target_layout(source, 4, 2) == (4, 2, 4)
    with pytest.raises(ValueError, match="Target PP"):
        wire.resolve_target_layout(source, 2, 3)
    with pytest.raises(ValueError, match="Target EP"):
        wire.resolve_target_layout(source, 8, 2)
    with pytest.raises(ValueError, match="must change"):
        wire.resolve_target_layout(source, 2, 1)


def test_pp_grouped_expert_wire_uses_stage_local_rank_and_shard_width():
    # Global rank 7 in PP2/TP4/EP4 owns the final two experts on stage 1.
    local = SimpleNamespace(tp_size=4, pp_size=2, ep_size=4, dp_size=1)
    peer = SimpleNamespace(tp_size=8, pp_size=1, ep_size=2, dp_size=1)
    config = SimpleNamespace(num_experts=8, hidden_size=8, moe_intermediate_size=8)
    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    data = torch.arange(2 * 8 * 8, dtype=torch.float32).view(2, 8, 8)
    model.experts.w2_weight = torch.nn.Parameter(data.clone())
    builder = WeightLayoutBuilder(model)
    builder.region(
        model.experts.w2_weight,
        "experts.w2_weight.grouped",
        global_shape=(8, 8, 8),
        global_offset=(6, 0, 0),
        partition=WeightPartition(kind="expert", rank=0, size=1, dim=2),
    )
    plan = builder.build()
    wire.validate_plan_topology(plan, local, 7, config)
    with pytest.raises(ValueError, match="native expert groups"):
        wire.validate_plan_topology(plan, local, 6, config)

    with pytest.raises(WeightManifestError, match="grouped expert layout"):
        wire.build_wire_plan(
            model,
            plan,
            local,
            peer,
            SimpleNamespace(num_experts=8, hidden_size=8, moe_intermediate_size=16),
        )

    # MoE TP grows 1 -> 4, while attention TP only grows 4 -> 8.
    lowered = wire.build_wire_plan(model, plan, local, peer, config)
    assert block_wire.parts(local, peer, attention=True) == 2
    block_wire.convert(
        dict(model.named_parameters()), block_wire.parts(local, peer), pack=True
    )
    assert len(lowered.views) == 4
    for block, view in enumerate(lowered.views):
        assert view.global_offset == (6, 0, block * 2)
        start = view.byte_offset // data.element_size()
        actual = view.parameter.flatten().narrow(
            0, start, view.nbytes // data.element_size()
        )
        assert torch.equal(
            actual.view(view.local_shape), data[:, :, block * 2 : block * 2 + 2]
        )


def test_preflight_rejects_native_group_rank_mismatch():
    args = SimpleNamespace(tp_size=8, dp_size=1, ep_size=8, pp_size=1)
    model, plan, _ = fixture(args, 7, initialized=True)
    config = SimpleNamespace(num_experts=8, hidden_size=8, moe_intermediate_size=8)
    wire.validate_plan_topology(plan, args, 7, config)
    before = {
        name: parameter.data_ptr() for name, parameter in model.named_parameters()
    }
    with pytest.raises(ValueError, match="groups differ"):
        wire.validate_plan_topology(plan, args, 0, config)
    assert before == {
        name: parameter.data_ptr() for name, parameter in model.named_parameters()
    }


def test_fused_regions_share_a_local_tid_and_follow_repacked_storage():
    model = torch.nn.Module()
    backing = torch.arange(32, dtype=torch.float32)
    model.fused = torch.nn.Parameter(backing[4:16])
    builder = WeightLayoutBuilder(model)
    for i, part in enumerate(("q", "k", "v")):
        builder.region(
            model.fused, part, global_shape=(4,), local_shape=(4,), byte_offset=16 * i
        )
    detached = builder.build().detach(model)
    tid = detached.physical.registered_tids()["fused"]
    assert [r.tid for r in detached.views] == [tid] * 3
    entry = detached.physical.tensors[tid]
    assert entry.offset == 16
    assert detached.physical.storage_nbytes[entry.sid] == 128

    # The current arena, not the source storage offset, controls the runtime address.
    new_arena = torch.empty(24, dtype=torch.float32)
    mapped = new_arena[8:20]
    bound = ImmutableWeightRuntimeManifestBuilder(
        model=model,
        layout_plan=detached,
        topology=WeightParallelTopology(),
        allowed_devices=("cpu",),
    ).bind_views(
        model_id="m",
        revision="r",
        instance_id="i",
        worker_id="w",
        endpoint="e",
        device="cpu",
        parameters={"fused": mapped},
    )
    assert {f.tensor_id: f.storage_offset_bytes for f in bound.fragments} == {
        "q": 32,
        "k": 48,
        "v": 64,
    }
    assert all(f.storage_address == new_arena.data_ptr() for f in bound.fragments)


def test_rebind_rejects_changed_registration_even_with_equal_bytes():
    model = torch.nn.Linear(2, 2, bias=False)
    builder = WeightLayoutBuilder(model)
    builder.region(model.weight, "weight", global_shape=(2, 2))
    detached = builder.build().detach(model)
    weight = model.weight.detach()
    del model.weight
    model.register_buffer("weight", weight)
    with pytest.raises(WeightManifestError, match="registered tensor"):
        detached.rebind(model)

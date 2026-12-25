# SPDX-License-Identifier: Apache-2.0
"""Private grouped wire manifests derived from validated canonical views."""

from collections import defaultdict
from dataclasses import replace as replace_plan

from msgspec.structs import replace

from sglang.srt.weight_sharding import WeightLayoutBuilder, WeightManifestError

from . import block_wire


def alias_names(source_plan, target_plan):
    def signatures(plan):
        grouped = defaultdict(list)
        for view in plan.views:
            grouped[view.parameter_names[0]].append(
                (
                    view.tensor_id,
                    view.global_shape,
                    view.global_offset,
                    view.local_shape,
                    view.byte_offset,
                    view.layout_fingerprint,
                    str(view.parameter.dtype),
                    tuple(view.parameter.shape),
                )
            )
        for region in plan.initializations:
            grouped[region.parameter_names[0]].append(
                ("initialize", region.byte_offset, region.nbytes, region.value)
            )
        # A forward may attach another path to an existing module (e.g. MLA).
        # Compare the actual parameter slot even if a new path sorts first.
        signatures = {name: tuple(values) for name, values in grouped.items()}
        return {
            name: signatures[region.parameter_names[0]]
            for region in (*plan.views, *plan.initializations)
            for name in region.parameter_names
        }

    source, target = signatures(source_plan), signatures(target_plan)
    return {name for name in target if source.get(name) == target[name]}


def build_wire_plan(model, plan, args, peer_args, config):
    """Lower validated canonical views before retaining same-epoch meta geometry."""
    builder = WeightLayoutBuilder(
        model,
        allow_meta=any(
            v.parameter.is_meta for v in (*plan.views, *plan.initializations)
        ),
    )

    # Expert weights are already grouped by the native layer layout. Only
    # column ranges that are packed by block_wire.convert need new offsets.
    blocks = block_wire.parts(args, peer_args)
    attention_blocks = block_wire.parts(args, peer_args, attention=True)
    for view in plan.views:
        count = block_wire.block_count(
            view.parameter_names[0], blocks, attention_blocks
        )
        if view.partition.kind == "expert":
            width = config.moe_intermediate_size
            hidden = config.hidden_size
            experts = expert_count(config)
            expected = (
                (experts, 2, width, hidden)
                if view.tensor_id.endswith("w13_weight.grouped")
                else (experts, hidden, width)
            )
            if (
                view.global_shape != expected
                or view.partition.dim != 2
                or view.local_shape[2] * view.partition.size != width
                or view.global_offset[2] != view.partition.rank * view.local_shape[2]
            ):
                raise WeightManifestError("unexpected grouped expert layout")
        width, remainder = divmod(view.local_shape[-1], count)
        if remainder:
            raise WeightManifestError("projection width must divide wire blocks")
        for block in range(count):
            builder.region(
                view.parameter,
                view.tensor_id,
                global_shape=view.global_shape,
                global_offset=(
                    *view.global_offset[:-1],
                    view.global_offset[-1] + block * width,
                ),
                local_shape=(*view.local_shape[:-1], width),
                byte_offset=view.byte_offset + block * (view.nbytes // count),
                partition=view.partition,
                layout_fingerprint="sglang:inplace-grouped-block-v1",
            )
    for region in plan.initializations:
        builder.initialize(
            region.parameter,
            byte_offset=region.byte_offset,
            nbytes=region.nbytes,
            value=region.value,
        )
    for name in plan.local_buffers:
        builder.local_buffer(name)
    builder.derived(*plan.derived_state)
    result = builder.build()
    represented = {v.tensor_id for v in plan.views}
    padding = tuple(
        replace(t, layout_fingerprint="sglang:inplace-grouped-block-v1")
        for t in plan.tensors
        if t.tensor_id not in represented
    )
    declarations = {t.tensor_id: t for t in result.tensors}
    for tensor in padding:
        if declarations.setdefault(tensor.tensor_id, tensor) != tensor:
            raise WeightManifestError("conflicting padding-only wire declaration")
    return replace_plan(
        result, tensors=tuple(declarations[name] for name in sorted(declarations))
    )


def exclude_parameters(manifest, plan, names):
    """Exclude only fragments owned by the named, already validated parameters."""
    excluded = {
        (
            v.tensor_id,
            v.global_offset,
            v.local_shape,
            v.parameter.data_ptr() + v.byte_offset,
        )
        for v in plan.views
        if v.parameter_names[0] in names
    }
    return replace(
        manifest,
        fragments=tuple(
            f
            for f in manifest.fragments
            if (f.tensor_id, f.global_offset, f.local_shape, f.address) not in excluded
        ),
    )


def expert_count(config):
    return getattr(config, "num_experts", None) or getattr(
        config, "n_routed_experts", 0
    )


def close_inventory(sources, targets):
    needed = {f.tensor_id for manifest in targets for f in manifest.fragments}
    if not needed:
        return (), ()

    def retain(manifest):
        return replace(
            manifest,
            tensors=tuple(t for t in manifest.tensors if t.tensor_id in needed),
            fragments=tuple(f for f in manifest.fragments if f.tensor_id in needed),
        )

    return tuple(map(retain, sources)), tuple(map(retain, targets))


def resolve_target_layout(cfg, ep_size, pp_size):
    """Resolve the target TP, PP and EP on the current fleet."""
    world = cfg.tp_size * cfg.pp_size
    pp = cfg.pp_size if pp_size is None else pp_size
    if type(pp) is not int or pp <= 0 or world % pp:
        raise ValueError("Target PP must be a positive divisor of the worker count")
    tp = world // pp
    ep = cfg.ep_size if ep_size is None else ep_size
    if type(ep) is not int or ep <= 0 or tp % ep:
        raise ValueError("Target EP must be a positive divisor of target TP")
    if (pp, ep) == (cfg.pp_size, cfg.ep_size):
        raise ValueError("Target layout must change PP or EP")
    return tp, pp, ep


def validate_plan_topology(plan, args, rank, config):
    expert_tp, attention_tp = args.tp_size // args.ep_size, args.tp_size // args.dp_size
    local_experts = expert_count(config) // args.ep_size
    first_expert = (rank % args.tp_size // expert_tp) * local_experts
    for tensor in plan.views:
        partition = tensor.partition
        if partition.kind == "expert":
            owns_experts = (tensor.global_offset[0], tensor.local_shape[0]) == (
                first_expert,
                local_experts,
            )
            if (
                partition.size != expert_tp
                or partition.rank != rank % expert_tp
                or not owns_experts
            ):
                raise ValueError("native expert groups differ from requested topology")
        elif tensor.tensor_id.endswith((".q_proj.weight", ".o_proj.weight")):
            if partition.size != attention_tp or partition.rank != rank % attention_tp:
                raise ValueError(
                    "native attention groups differ from requested topology"
                )

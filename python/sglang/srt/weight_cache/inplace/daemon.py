# SPDX-License-Identifier: Apache-2.0
"""Change the layout of private weights on the resident daemon ranks."""

import gc

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.distributed.parallel_state import destroy_model_parallel
from sglang.srt.model_loader.loader import (
    _initialize_model,
    resolve_model_shared_experts,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.runtime_context import get_model, get_parallel, reset_context
from sglang.srt.utils.common import temp_set_env

from ..coordinator import RankMessage, sync_ranks, sync_result
from . import arena_weights


def _switch_groups(daemon, args, world, rank):
    torch.cuda.synchronize()
    daemon.release_nccl_communicators()
    destroy_model_parallel()
    reset_context()
    cfg = resolving_view(args)
    daemon.server_args = args
    daemon.tp_size, daemon.pp_size = cfg.tp_size, cfg.pp_size
    daemon.pp_rank, daemon.tp_rank = divmod(rank, cfg.tp_size)
    return daemon._prepare_load(world=world)


def _skeleton(model_config, load_config):
    shared_experts = resolve_model_shared_experts(model_config, load_config)
    with (
        get_model().override(shared_experts=shared_experts),
        set_default_torch_dtype(model_config.dtype),
        torch.device("meta"),
    ):
        return _initialize_model(model_config, load_config, None)


def reshard(daemon, ep_size, *, pp_size=None, mode="rollback"):
    args = daemon.server_args
    cfg = resolving_view(args)
    world = get_parallel().world_group
    group = world.cpu_group
    rank = dist.get_rank(group)
    request = (cfg.tp_size, cfg.pp_size, cfg.ep_size, ep_size, pp_size, mode)
    sync_ranks(group=world, message=RankMessage(agree=msgspec.msgpack.encode(request)))
    with sync_result(group=world):
        if mode not in ("rollback", "streaming"):
            raise ValueError("reshard mode must be rollback or streaming")
        try:
            from .binding import _PARKED, bind_weights, validate_transition
        except ImportError as exc:
            raise RuntimeError(
                "In-place reshard requires a Mooncake build with mooncake.reshard.weight.inplace"
            ) from exc
        from .wire import resolve_target_layout

        if world.world_size != cfg.tp_size * cfg.pp_size:
            raise ValueError("Reshard must preserve all daemon ranks")
        tp_size, pp_size, ep_size = resolve_target_layout(cfg, ep_size, pp_size)
        if any(
            v != 1 for v in (cfg.nnodes, cfg.dp_size, cfg.attn_dp_size, cfg.dcp_size)
        ):
            raise ValueError("Daemon reshard requires one node and DP=CP=1")
        if (
            cfg.enable_symm_mem
            or cfg.enable_torch_symm_mem
            or cfg.moe_a2a_backend != "none"
        ):
            raise ValueError("Unsupported symmetric memory or MoE all-to-all backend")
        target = msgspec.structs.replace(
            args, tp_size=tp_size, pp_size=pp_size, ep_size=ep_size
        )
        target.resolve_once()
        resolved = resolving_view(target)
        if (resolved.tp_size, resolved.pp_size, resolved.ep_size) != (
            tp_size,
            pp_size,
            ep_size,
        ):
            raise ValueError("Target layout changed during argument resolution")
        derived = validate_transition(daemon.model, args, target)

    old_load = daemon._private_load
    _, memory_before_load = old_load
    daemon._private_load = None
    source, daemon.model = daemon.model, None
    model_config, load_config, spec, _ = _switch_groups(daemon, target, world, rank)
    model = None
    try:
        with sync_result(group=world):
            model = _skeleton(model_config, load_config)
        with temp_set_env(MC_INTRANODE_NVLINK="1"):
            profile = bind_weights(
                source, model, args, target, rank, group=group, mode=mode
            )
        with sync_result(group=world):
            model.eval()
    except Exception as exc:
        if mode == "streaming" or _PARKED:
            raise RuntimeError("Reshard aborted; restart all daemon ranks") from exc
        # All ranks have quiesced and still own their original allocations.
        # Drop failed target frames before re-creating the source groups.
        import traceback

        traceback.clear_frames(exc.__traceback__)
        model = None
        gc.collect()
        torch.cuda.empty_cache()
        source_config, source_load_config, restored, _ = _switch_groups(
            daemon, args, world, rank
        )
        with sync_result(group=world):
            if restored != old_load[0]:
                raise RuntimeError(
                    "Source spec changed during rollback; restart all daemon ranks"
                )
            # The old model's group coordinators were destroyed. Rebuild the
            # skeleton with live groups, retaining only its weight allocations.
            from .admission import bind_target_attributes

            original = _skeleton(source_config, source_load_config)
            arena_weights.install_target(
                torch, original, arena_weights.parameter_slots(source), source
            )
            arena_weights.retain_derived(source, original, derived)
            bind_target_attributes(original)
            validate_transition(original, args, target)
            original.eval()
        daemon.model, daemon._private_load = original, old_load
        raise RuntimeError(f"Reshard rolled back to the private source: {exc}") from exc

    moving_layers = cfg.pp_size != pp_size
    # PP moves use disjoint target arenas. Once the transfer fence and peer
    # reset have completed, break the source module -> parameter -> loader
    # cycles directly instead of collecting the entire Python heap every time.
    old_weights = arena_weights.detach_source_weights(source) if moving_layers else None
    del source
    if old_weights is None or any(ref() is not None for ref in old_weights):
        gc.collect()
    torch.cuda.empty_cache()

    daemon.model = model
    daemon._private_load = (spec, memory_before_load)
    return profile

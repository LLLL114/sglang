# SPDX-License-Identifier: Apache-2.0
"""Map native layers to global coordinates without reading checkpoint tensors."""

from __future__ import annotations

from math import prod
from typing import Literal

import msgspec
import torch


class Region(msgspec.Struct, frozen=True):
    """One row-major box. Coordinates are elements, storage offsets are bytes."""

    name: str
    shape: tuple[int, ...]
    origin: tuple[int, ...]
    local: tuple[int, ...]
    split: int | None
    replicas: int
    storage: int
    capacity: int
    offset: int
    dtype: Literal["bfloat16", "float32", "int32"] = "bfloat16"

    @property
    def itemsize(self):
        return 2 if self.dtype == "bfloat16" else 4

    @property
    def address(self):
        return self.storage + self.offset

    @property
    def nbytes(self):
        return prod(self.local) * self.itemsize


def describe(model, *, initialize_padding=False):
    """Encode native shards using the peer wire format."""
    from sglang.srt.weight_sharding import WeightManifestError, describe_weight_shards

    from .loader import _PEER_MODELS

    cls = type(model)
    if (
        f"{cls.__module__}.{cls.__qualname__}" not in _PEER_MODELS
        or getattr(model, "quant_config", None) is not None
    ):
        raise ValueError(f"unsupported or quantized peer model: {cls}")
    try:
        plan = describe_weight_shards(model)
    except WeightManifestError as exc:
        raise ValueError(str(exc)) from exc
    regions = []
    for v in plan.views:
        weight = v.parameter
        if weight.dtype not in (torch.bfloat16, torch.float32, torch.int32):
            raise ValueError(f"unsupported weight: {v.tensor_id}")
        # Preserve the peer protocol's legacy IDs for fused projections.
        name = v.tensor_id
        logical = name.rpartition(".")[0].rpartition(".")[2]
        suffix = {
            "q_proj": "q",
            "k_proj": "k",
            "v_proj": "v",
            "gate_proj": "0",
            "up_proj": "1",
        }.get(logical)
        if suffix is not None and name != v.parameter_names[0]:
            name = v.parameter_names[0] + "/" + suffix
        storage = weight.untyped_storage()
        regions.append(
            Region(
                name,
                v.global_shape,
                v.global_offset,
                v.local_shape,
                v.partition.dim,
                v.partition.replicas,
                storage.data_ptr(),
                storage.nbytes(),
                weight.storage_offset() * weight.element_size() + v.byte_offset,
                str(weight.dtype).removeprefix("torch."),
            )
        )
    if initialize_padding:
        plan.initialize_local_regions()
    return tuple(regions)


@torch.no_grad()
def finalize_target(model):
    """Rebuild local buffers before the daemon exports the received state."""
    from sglang.srt.layers.layernorm import GemmaRMSNorm

    from .loader import rebuild_runtime_state

    for module in model.modules():
        if isinstance(module, GemmaRMSNorm):
            module.refresh_gemma_weight()
    rebuild_runtime_state(model)

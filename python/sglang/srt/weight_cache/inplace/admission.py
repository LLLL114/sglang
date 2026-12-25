# SPDX-License-Identifier: Apache-2.0
"""Admission and post-binding checks specific to private daemon weights."""

import torch

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.weight_sharding import WeightManifestError

# Admission is separate from layout discovery. A model must be validated
# end-to-end before its native layers can be used for a transfer.
_SUPPORTED_ARCHITECTURES = {
    "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM",
    "DeepseekV2ForCausalLM",
}


def validate_layout_config(config):
    architectures = getattr(config, "architectures", None)
    if not architectures or architectures[0] not in _SUPPORTED_ARCHITECTURES:
        raise WeightManifestError(f"unsupported reshard architecture: {architectures}")
    if getattr(config, "quantization_config", None):
        raise WeightManifestError("reshard does not support quantized checkpoints")
    if getattr(config, "q_lora_rank", None) is not None or getattr(
        config, "num_nextn_predict_layers", 0
    ):
        raise WeightManifestError(
            "only the V2-Lite MLA layout without NextN is supported"
        )


def validate_weight_model(model, config, *, allow_meta=False):
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.runtime_context import get_exec

    validate_layout_config(config)
    cls, architecture = ModelRegistry.resolve_model_cls(config.architectures[0])
    if type(model) is not cls:
        raise WeightManifestError(
            f"reshard requires exact type {cls.__name__}, got {type(model).__name__}"
        )
    if getattr(model, "quant_config", None) is not None:
        raise WeightManifestError("reshard supports only unquantized weights")
    if torch.version.hip is not None:
        raise WeightManifestError("reshard requires NVIDIA CUDA storage")
    if getattr(config, "moe_intermediate_size", None):
        moe = get_exec().moe
        if (
            moe.enable_eplb
            or moe.ep_num_redundant_experts
            or getattr(model, "num_fused_shared_experts", 0)
        ):
            raise WeightManifestError(
                "reshard does not support EPLB or fused shared experts"
            )
    for name, param in model.named_parameters():
        if not (param.is_cuda or (allow_meta and param.is_meta)):
            raise WeightManifestError(f"reshard requires NVIDIA CUDA storage: {name}")
        if param.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise WeightManifestError(
                f"unsupported weight dtype: {name}: {param.dtype}"
            )
        if architecture == "Qwen3MoeForCausalLM" and param.dtype != torch.bfloat16:
            raise WeightManifestError("Qwen3 MoE reshard requires BF16 weights")


def bind_target_attributes(model):
    """Match the native CUDA BF16 layer state without transforming packed bytes."""
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    for layer in model.modules():
        if type(getattr(layer, "quant_method", None)) is UnquantizedLinearMethod:
            # UnquantizedLinearMethod sets both fields on ordinary CUDA loads.
            # Other small-M formats are explicitly refused by _linear.
            layer.small_m_rowmajor = False
            layer.small_m_fp8_weight = None
        elif type(layer) is FusedMoE and layer.use_padded_loading:
            # Evaluate the same cached property used by the native loader.
            raise WeightManifestError("unsupported padded expert layout")

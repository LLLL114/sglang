# SPDX-License-Identifier: Apache-2.0
"""Target logical layouts must not allocate or publish meta storage."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.weight_cache.inplace.admission import (
    validate_layout_config,
    validate_weight_model,
)
from sglang.srt.weight_cache.inplace.weight_runtime_manifest import (
    ImmutableWeightRuntimeManifestBuilder,
    WeightParallelTopology,
)
from sglang.srt.weight_sharding import WeightLayoutBuilder, WeightManifestError


def test_meta_layout_keeps_distinct_storage_and_refuses_physical_export():
    model = torch.nn.Linear(4, 4, device="meta", dtype=torch.bfloat16)
    builder = WeightLayoutBuilder(model, allow_meta=True)
    builder.region(model.weight, "weight", global_shape=(4, 4))
    builder.region(model.bias, "bias", global_shape=(4,))
    plan = builder.build()
    assert len(plan.bindings) == 2
    with pytest.raises(WeightManifestError, match="unsupported runtime devices"):
        ImmutableWeightRuntimeManifestBuilder(
            model=model, layout_plan=plan, topology=WeightParallelTopology()
        ).build(
            model_id="m", revision="r", instance_id="i", worker_id="w", endpoint="e"
        )
    with pytest.raises(WeightManifestError, match="unsupported runtime storage"):
        WeightLayoutBuilder(model).region(model.weight, "weight", global_shape=(4, 4))


@pytest.mark.parametrize("name", ["Unknown", "DeepseekV3ForCausalLM"])
def test_unknown_architecture_is_rejected(name):
    with pytest.raises(WeightManifestError, match="unsupported reshard architecture"):
        validate_layout_config(SimpleNamespace(architectures=[name]))


def test_unsupported_implementation_is_rejected():
    with pytest.raises(WeightManifestError, match="V2-Lite"):
        validate_layout_config(
            SimpleNamespace(architectures=["DeepseekV2ForCausalLM"], q_lora_rank=16)
        )
    with pytest.raises(WeightManifestError, match="exact type"):
        validate_weight_model(
            torch.nn.Linear(1, 1), SimpleNamespace(architectures=["Qwen3ForCausalLM"])
        )

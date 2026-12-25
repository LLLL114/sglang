# SPDX-License-Identifier: Apache-2.0
"""Layout declarations must agree with native loaders, not just with themselves."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.weight_sharding import (
    WeightLayoutBuilder,
    WeightManifestError,
    describe_weight_shards,
)


def write_declared_regions(plan, checkpoint):
    plan.initialize_local_regions()
    with torch.no_grad():
        for region in plan.views:
            slices = tuple(
                slice(o, o + n)
                for o, n in zip(region.global_offset, region.local_shape)
            )
            values = checkpoint[region.tensor_id][slices].contiguous().flatten()
            region.parameter.view(-1).narrow(
                0, region.byte_offset // region.parameter.element_size(), values.numel()
            ).copy_(values)


class TestWeightLayout(unittest.TestCase):
    def test_linear_helpers_match_native_loaders(self):
        for kind in ("replicated", "column", "row", "merged"):
            for size in (1,) if kind == "replicated" else (1, 2, 4):
                for rank in range(size):
                    with self.subTest(kind=kind, size=size, rank=rank):
                        group = SimpleNamespace(rank_in_group=rank, world_size=size)
                        with patch(
                            "sglang.srt.layers.linear._resolve_linear_group",
                            return_value=group,
                        ):
                            cls = {
                                "replicated": ReplicatedLinear,
                                "column": ColumnParallelLinear,
                                "row": RowParallelLinear,
                                "merged": MergedColumnParallelLinear,
                            }[kind]
                            module = cls(
                                8,
                                [8, 16] if kind == "merged" else 12,
                                bias=True,
                                params_dtype=torch.float32,
                            )
                        checkpoint = {}
                        for name, rows, shard in (
                            (("gate_proj", 8, 0), ("up_proj", 16, 1))
                            if kind == "merged"
                            else (("linear", 12, None),)
                        ):
                            for attr, shape in (
                                ("weight", (rows, 8)),
                                ("bias", (rows,)),
                            ):
                                values = torch.arange(
                                    torch.tensor(shape).prod().item()
                                ).float().reshape(shape) + (1000 * (shard or 0))
                                checkpoint[f"{name}.{attr}"] = values
                                param = getattr(module, attr)
                                if kind == "merged":
                                    module.weight_loader(param, values, shard)
                                else:
                                    module.weight_loader(param, values)
                        expected = {
                            n: p.detach().clone() for n, p in module.named_parameters()
                        }
                        builder = WeightLayoutBuilder(module)
                        module.describe_weight_shards(
                            builder, "gate_up_proj" if kind == "merged" else "linear"
                        )
                        plan = builder.build()
                        for name, param in module.named_parameters():
                            torch.testing.assert_close(
                                param, expected[name], rtol=0, atol=0
                            )
                            param.data.fill_(-99)
                        write_declared_regions(plan, checkpoint)
                        for name, param in module.named_parameters():
                            torch.testing.assert_close(
                                param, expected[name], rtol=0, atol=0
                            )

    def test_coverage_alias_and_storage_rebinding(self):
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(torch.arange(8).reshape(2, 4).float())
        model.alias = model.weight
        model.register_buffer("cache", torch.ones(2), persistent=False)
        b = WeightLayoutBuilder(model)
        b.replicated(model.weight, "weight")
        b.replicated(model.alias, "weight")
        with self.assertRaisesRegex(WeightManifestError, "complete tensor: cache"):
            b.build()
        b.local_buffer("cache")
        plan = b.build()
        self.assertEqual(len(plan.views), 1)
        model.weight.data = model.weight.data.clone()
        with self.assertRaisesRegex(WeightManifestError, "storage changed"):
            plan.validate_bindings(model)

    def test_shared_module_uses_load_diff_registration_order(self):
        # The first registered path sorts after the alias (tied Qwen3 heads).
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.embed_tokens = ReplicatedLinear(
            4, 8, bias=False, params_dtype=torch.float32
        )
        model.lm_head = model.model.embed_tokens
        live = describe_weight_shards(model)
        self.assertEqual(len(live.views), 1)
        view = live.views[0]
        self.assertEqual(
            view.parameter_names, ("model.embed_tokens.weight", "lm_head.weight")
        )
        detached = live.detach(model)
        self.assertEqual(
            detached.physical.registered_tids(), {"model.embed_tokens.weight": 0}
        )
        self.assertEqual(detached.views[0].tid, 0)
        self.assertIs(detached.rebind(model).views[0].parameter, model.lm_head.weight)

    def test_gqa_replicas_and_fused_regions_for_live_and_meta_consumers(self):
        for device in ("cpu", "meta"):
            group = SimpleNamespace(rank_in_group=3, world_size=4)
            with (
                patch(
                    "sglang.srt.layers.linear._resolve_linear_group", return_value=group
                ),
                torch.device(device),
            ):
                model = torch.nn.Module()
                model.qkv_proj = QKVParallelLinear(
                    8, 4, 8, 2, bias=False, params_dtype=torch.bfloat16, v_head_size=2
                )
            plan = describe_weight_shards(model, allow_meta=device == "meta")
            q, k, v = plan.views
            self.assertEqual(
                [r.global_offset for r in (q, k, v)], [(24, 0), (4, 0), (2, 0)]
            )
            self.assertEqual([r.partition.replicas for r in (q, k, v)], [1, 2, 2])
            self.assertEqual([r.byte_offset for r in (q, k, v)], [0, 128, 192])
            if device == "cpu":
                self.assertEqual(
                    v.parameter.data_ptr() + v.byte_offset,
                    model.qkv_proj.weight[12].data_ptr(),
                )
            detached = plan.detach(model)
            self.assertEqual([r.tid for r in detached.views], [0, 0, 0])
            self.assertTrue(all(r.parameter is None for r in detached.views))

    def test_gap_overlap_and_bounds_fail(self):
        model = torch.nn.Linear(4, 2, bias=False)
        for offset in (4, -4, 100):
            with self.subTest(offset=offset), self.assertRaises(WeightManifestError):
                b = WeightLayoutBuilder(model)
                b.region(model.weight, "w", global_shape=(2, 4), byte_offset=offset)
                b.build()
        b = WeightLayoutBuilder(model)
        b.region(model.weight, "w", global_shape=(2, 4))
        b.region(model.weight, "other", global_shape=(2, 4))
        with self.assertRaisesRegex(WeightManifestError, "overlap"):
            b.build()
        b = WeightLayoutBuilder(model)
        b.region(model.weight, "w", global_shape=(2, 4), local_shape=(1, 4))
        with self.assertRaisesRegex(WeightManifestError, "complete tensor"):
            b.build()

    def test_derived_state_must_be_rebuilt_without_replacing_parameters(self):
        model = torch.nn.Linear(4, 2, bias=False)
        model.derived = None
        b = WeightLayoutBuilder(model)
        b.replicated(model.weight, "w")
        b.derived("derived")
        plan = b.build()
        with self.assertRaisesRegex(WeightManifestError, "not rebuilt"):
            plan.validate_derived_state(model)
        model.derived = model.weight.detach().T.contiguous()
        plan.validate_derived_state(model)
        plan.validate_bindings(model)
        model.extra = torch.nn.Parameter(torch.empty(1))
        with self.assertRaisesRegex(WeightManifestError, "names changed"):
            plan.validate_bindings(model)

    def test_distinct_overlapping_storage_views_are_rejected(self):
        model = torch.nn.Module()
        storage = torch.empty(8)
        model.first = torch.nn.Parameter(storage[:6])
        model.second = torch.nn.Parameter(storage[4:])
        builder = WeightLayoutBuilder(model)
        builder.replicated(model.first, "first")
        builder.replicated(model.second, "second")
        with self.assertRaisesRegex(WeightManifestError, "overlapping registered"):
            builder.build()

    def test_layer_discovery_follows_module_paths_and_rejects_unknown_packing(self):
        group = SimpleNamespace(rank_in_group=1, world_size=2)
        with patch(
            "sglang.srt.layers.linear._resolve_linear_group", return_value=group
        ):
            projection = MergedColumnParallelLinear(
                8, [8, 16], bias=False, params_dtype=torch.float32
            )
        model = torch.nn.Module()
        model.block = torch.nn.Module()
        model.block.gate_up_proj = projection
        model.other_path = projection
        plan = describe_weight_shards(model)
        self.assertEqual(
            [(v.tensor_id, v.global_offset, v.byte_offset) for v in plan.views],
            [
                ("block.gate_proj.weight", (4, 0), 0),
                ("block.up_proj.weight", (8, 0), 4 * 8 * 4),
            ],
        )
        del model.block.gate_up_proj
        with self.assertRaisesRegex(
            WeightManifestError, "unsupported fused projection: other_path"
        ):
            describe_weight_shards(model)

    def test_layer_discovery_does_not_assume_unknown_weights_are_replicated(self):
        model = torch.nn.Module()
        model.unknown = torch.nn.Linear(4, 4, bias=False)
        with self.assertRaisesRegex(
            WeightManifestError, "does not cover complete tensor: unknown.weight"
        ):
            describe_weight_shards(model)


if __name__ == "__main__":
    unittest.main()

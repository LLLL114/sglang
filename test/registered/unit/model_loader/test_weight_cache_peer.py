# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for checkpoint-free peer weight resharding."""

import ctypes
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.weight_cache import config
from sglang.srt.weight_cache.peer import loader, mooncake, reshard
from sglang.srt.weight_cache.peer.layout import Region, describe, finalize_target
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

HAS_RESHARD = all(
    importlib.util.find_spec(name) is not None
    for name in ("mooncake", "mooncake.reshard", "mooncake.reshard.weight")
)


class HostCopy:
    def batch_transfer_sync_read(self, endpoint, targets, sources, sizes):
        for dst, src, n in zip(targets, sources, sizes, strict=True):
            ctypes.memmove(dst, src, n)
        return 0


def native_layer(tp, rank, kind):
    from sglang.srt.layers.linear import QKVParallelLinear
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.models.qwen3 import Qwen3ForCausalLM

    group = SimpleNamespace(rank_in_group=rank, world_size=tp)
    model = Qwen3ForCausalLM.__new__(Qwen3ForCausalLM)
    torch.nn.Module.__init__(model)
    model.quant_config = None
    model.config = SimpleNamespace(tie_word_embeddings=True)
    with (
        patch("sglang.srt.layers.linear._resolve_linear_group", return_value=group),
        patch(
            "sglang.srt.layers.vocab_parallel_embedding._resolve_linear_group",
            return_value=group,
        ),
        patch(
            "sglang.srt.layers.vocab_parallel_embedding.get_parallel",
            return_value=SimpleNamespace(tp_rank=rank, tp_size=tp),
        ),
    ):
        if kind == "qkv":
            model.proj = QKVParallelLinear(
                4, 2, 8, 2, bias=False, params_dtype=torch.bfloat16
            )
        else:
            model.proj = VocabParallelEmbedding(
                65, 4, padding_size=128, params_dtype=torch.bfloat16
            )
            model.lm_head = model.proj
    model.proj.weight.data.fill_(-1)
    return model


def load(model, kind):
    weight = model.proj.weight
    if kind == "qkv":
        for i, (key, rows) in enumerate((("q", 16), ("k", 4), ("v", 4))):
            value = torch.arange(rows * 4).reshape(rows, 4) + i * 64
            weight.weight_loader(weight, value.bfloat16(), key)
    else:
        weight.weight_loader(weight, torch.arange(260).view(65, 4).bfloat16())


def shards(models, prefix, *, target=False):
    return tuple(
        reshard.LayoutShard(
            f"{prefix}-{i}",
            f"host:{i + 1}",
            0,
            i,
            describe(m, initialize_padding=target),
        )
        for i, m in enumerate(models)
    )


def spec(tp, rank=0):
    return SimpleNamespace(
        tp_rank=rank, pp_rank=0, pp_size=1, tp_size=tp, hf_config_hash="qwen3"
    )


class TestPeer(unittest.TestCase):
    def test_no_checkpoint_discovery(self):
        model = SimpleNamespace(weight_cache_peer_from="token")
        with (
            patch.object(config, "get_model", return_value=model),
            patch.object(config, "weight_files_of", side_effect=AssertionError),
        ):
            self.assertEqual(config._weight_files(None), "peer:token")
            model.weight_cache_peer_from = "other"
            self.assertEqual(config._weight_files(None), "peer:other")

    def test_only_topology_and_locator_can_differ(self):
        source = dict(
            checkpoint_id="original",
            weight_files="digest",
            hf_config_hash="same",
            tp_size=1,
            pp_size=2,
            dtype="torch.bfloat16",
        )
        target = dict(
            source,
            checkpoint_id="metadata-only",
            weight_files="peer:token",
            tp_size=2,
            pp_size=1,
        )
        self.assertTrue(loader.check_compatible(source, target))
        self.assertFalse(
            loader.check_compatible(source, dict(target, tp_size=1, pp_size=2))
        )
        self.assertTrue(
            loader.check_compatible(source, dict(source, pp_layer_partition="1,3"))
        )
        for key in ("dtype", "hf_config_hash"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                loader.check_compatible(source, dict(target, **{key: "different"}))

    def test_invalid_url_never_connects(self):
        with patch.object(loader.requests, "Session") as connect:
            for value in (
                "",
                "file:///tmp/a",
                "0",
                "http://user:secret@host:1001",
                "http://host:80/other",
                "http://host:80?token=unsafe",
            ):
                with (
                    self.subTest(url=value),
                    self.assertRaisesRegex(ValueError, "bootstrap URL"),
                ):
                    loader._fetch(value, 1)
            connect.assert_not_called()

    def _bootstrap(self, peer=None, key=None):
        from sglang.srt.entrypoints.engine_info_bootstrap_server import (
            EngineInfoBootstrapServer,
        )
        from sglang.srt.utils.network import get_open_port

        port = get_open_port()
        server = EngineInfoBootstrapServer(
            "127.0.0.1", port, peer=peer, admin_api_key=key
        )
        self.addCleanup(server.close)
        server.wait_ready(5)
        return f"http://127.0.0.1:{port}"

    def test_engine_registration_unchanged(self):
        url = self._bootstrap()
        info = {"session_id": "node:1", "weights_info_dict": {"p": [100, 2, 4]}}
        response = loader.requests.put(
            url + "/register_transfer_engine_info",
            json={"tp_rank": 2, "transfer_engine_info": info},
            timeout=5,
        )
        response.raise_for_status()
        data = loader.requests.get(
            url + "/get_transfer_engine_info", params={"rank": 2}, timeout=5
        ).json()
        self.assertEqual(
            data["remote_instance_transfer_engine_info"], list(info.values())
        )
        self.assertEqual(
            loader.requests.get(url + "/peer/manifest", timeout=5).status_code, 404
        )

    def test_read_only_publication(self):
        from sglang.srt.entrypoints.engine_info_bootstrap_server import (
            EngineInfoBootstrapServer,
            PeerPublication,
        )

        publication = "1" * 32
        peer = PeerPublication(publication, b"test")
        with self.assertRaisesRegex(ValueError, "admin-api-key"):
            EngineInfoBootstrapServer("0.0.0.0", 9876, peer=peer)
        url = self._bootstrap(peer, "secret")
        self.assertEqual(
            loader.requests.put(
                url + "/register_transfer_engine_info", json={}, timeout=5
            ).status_code,
            404,
        )
        with patch("sglang.srt.runtime_context.get_serving") as serving:
            serving.return_value.admin_api_key = "wrong"
            with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
                loader._fetch(url, 2)
            serving.return_value.admin_api_key = "secret"
            self.assertEqual(loader._fetch(url, 2), (publication, b"test"))
            self.assertEqual(
                loader._fetch(url + "/" + publication, 2), (publication, b"test")
            )
            with self.assertRaisesRegex(RuntimeError, "publication changed"):
                loader._fetch(url, 2, method="HEAD", expected="2" * 32)
            with self.assertRaisesRegex(RuntimeError, "publication changed"):
                loader._fetch(url + "/" + "2" * 32, 2)

    def test_private_mirror_includes_buffers_and_copies_tied_weights_once(self):
        w = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
        buf = torch.arange(6, dtype=torch.float32)
        tensors = mooncake.describe_tensors(
            {"embed": (w, True), "lm_head": (w, True), "rope": (buf, False)}
        )
        state = mooncake.allocate_mirror(tensors, "cpu")
        peer = mooncake.Shard("a", "peer", 0, 0, tensors)
        engine = HostCopy()
        with patch.object(
            engine, "batch_transfer_sync_read", wraps=engine.batch_transfer_sync_read
        ) as read:
            mooncake.copy_shard(engine, peer, state)
        self.assertEqual(read.call_args.args[3], [w.nbytes, buf.nbytes])
        self.assertIs(state["embed"][0], state["lm_head"][0])
        self.assertNotEqual(w.data_ptr(), state["embed"][0].data_ptr())
        self.assertFalse(state["rope"][1])
        self.assertTrue(torch.equal(buf, state["rope"][0]))
        self.assertTrue(torch.equal(w, state["embed"][0]))

    def test_reject_bad_mirror_metadata(self):
        info = mooncake.TensorInfo("p", (2, 3), "bfloat16", True, 1234, 12)
        other = msgspec.structs.replace(info, name="q", shape=(3, 2))
        with self.assertRaisesRegex(ValueError, "alias"):
            mooncake.allocate_mirror([info, other], "cpu")
        with self.assertRaisesRegex(ValueError, "invalid peer tensor"):
            mooncake.allocate_mirror([msgspec.structs.replace(info, nbytes=11)], "cpu")

    def test_direct_read_failure_propagates(self):
        peer = mooncake.Shard(
            "a",
            "peer",
            0,
            0,
            (mooncake.TensorInfo("p", (2,), "float32", True, 1234, 8),),
        )
        state = mooncake.allocate_mirror(peer.tensors, "cpu")
        with patch.object(HostCopy, "batch_transfer_sync_read", return_value=-1):
            with self.assertRaisesRegex(RuntimeError, "peer copy failed"):
                mooncake.copy_shard(HostCopy(), peer, state)

    def test_same_layout_uses_matching_rank_without_a_model_or_planner(self):
        class Spec(msgspec.Struct):
            tp_rank: int
            tp_size: int = 2
            pp_rank: int = 0
            pp_size: int = 1

            def digest(self, *, include_rank):
                return "one-publication"

        weights = [torch.tensor([i], dtype=torch.float32) for i in range(2)]
        sources = tuple(
            mooncake.Shard(
                f"src{i}", "peer", 0, i, mooncake.describe_tensors({"w": (w, True)})
            )
            for i, w in enumerate(weights)
        )

        def sync(message):
            self.assertIsNone(message.error)

        with (
            patch.object(loader, "_lookup", return_value=("1" * 32, b"physical")),
            patch.object(
                loader.msgspec.msgpack,
                "decode",
                return_value=SimpleNamespace(
                    spec=Spec(0), shards=sources, has_layout=False
                ),
            ),
            patch.object(
                loader, "current_platform", get_device_uuid=lambda i: "target"
            ),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "synchronize"),
            patch.object(mooncake, "create_engine", return_value=(HostCopy(), "host")),
            patch.object(mooncake, "register", return_value=()),
            patch.object(
                reshard, "plan", side_effect=AssertionError("unexpected planner")
            ),
        ):
            model, state = loader.load_from_source(
                None, None, SimpleNamespace(device="cpu"), Spec(1), "token", 1, sync
            )
        self.assertIsNone(model)
        self.assertTrue(torch.equal(state["w"][0], weights[1]))

    def test_source_only_option(self):
        cfg = SimpleNamespace(
            weight_cache_enable_reshard=True, weight_cache_peer_source=False
        )
        with self.assertRaisesRegex(ValueError, "requires --weight-cache-peer-source"):
            loader.validate_options(cfg, None, "torch_ipc")

    def test_layout_requires_matching_publication(self):
        from sglang.srt.entrypoints.engine_info_bootstrap_server import PeerPublication

        url = self._bootstrap(
            PeerPublication("a" * 32, b"physical", b"logical"), "secret"
        )
        with patch("sglang.srt.runtime_context.get_serving") as serving:
            serving.return_value.admin_api_key = "secret"
            version, physical = loader._fetch(url, 2)
            self.assertEqual(physical, b"physical")
            self.assertEqual(
                loader._fetch(url, 2, section="layout", expected=version)[1], b"logical"
            )
            with self.assertRaisesRegex(RuntimeError, "publication changed"):
                loader._fetch(url, 2, section="layout", expected="b" * 32)

    def test_unpublished_layout_fails_before_registration(self):
        class Spec(msgspec.Struct):
            tp_size: int
            tp_rank: int = 0
            pp_size: int = 1
            pp_rank: int = 0

        def sync(message):
            if message.error:
                raise RuntimeError(message.error)

        with (
            patch.object(loader, "_lookup", return_value=("a" * 32, b"physical")),
            patch.object(
                loader.msgspec.msgpack,
                "decode",
                return_value=SimpleNamespace(spec=Spec(1), shards=(), has_layout=False),
            ),
            patch.object(
                mooncake,
                "create_engine",
                side_effect=AssertionError("unexpected engine"),
            ),
            self.assertRaisesRegex(RuntimeError, "--weight-cache-enable-reshard"),
        ):
            loader.load_from_source(
                None, None, None, Spec(2), "http://host:6789", 1, sync
            )

    def test_layout_binding(self):
        model = native_layer(1, 0, "qkv")
        logical = shards([model], "src")[0]
        tensors = mooncake.describe_tensors({"w": (model.proj.weight, True)})
        source = mooncake.Shard(logical.uuid, logical.endpoint, 0, 0, tensors)
        encoded = msgspec.msgpack.encode([logical])
        self.assertEqual(reshard.decode_layout(encoded, [source]), (logical,))
        with self.assertRaisesRegex(ValueError, "does not belong"):
            reshard.decode_layout(
                encoded, [msgspec.structs.replace(source, endpoint="other")]
            )
        buf = msgspec.structs.replace(tensors[0], is_param=False)
        with self.assertRaisesRegex(ValueError, "outside published parameter"):
            reshard.decode_layout(
                encoded, [msgspec.structs.replace(source, tensors=(buf,))]
            )

        wrong_dtype = msgspec.structs.replace(tensors[0], dtype="float32")
        with self.assertRaisesRegex(ValueError, "dtype mismatch"):
            reshard.decode_layout(
                encoded, [msgspec.structs.replace(source, tensors=(wrong_dtype,))]
            )

    def test_qwen35_gdn_matches_packed_loaders(self):
        from sglang.srt.models import qwen3_5 as q35

        # Different K/V widths catch splitting the fused convolution as a whole.
        cfg = SimpleNamespace(
            hidden_size=8,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_num_value_heads_cpu=4,
            linear_num_key_heads_cpu=2,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_conv_kernel_dim=4,
            hidden_act="silu",
            output_gate_type=None,
            rms_norm_eps=1e-6,
        )
        model = q35.Qwen3_5ForConditionalGeneration.__new__(
            q35.Qwen3_5ForConditionalGeneration
        )
        torch.nn.Module.__init__(model)
        with (
            patch.object(q35, "linear_attn_parallel_group", return_value="tp"),
            patch(
                "sglang.srt.layers.linear._resolve_linear_group",
                return_value=SimpleNamespace(rank_in_group=1, world_size=2),
            ),
        ):
            model.gdn = q35.Qwen3_5GatedDeltaNet(cfg, layer_id=0)
        conv = model.gdn.conv1d.weight
        full = torch.arange(32 * 4, dtype=conv.dtype).reshape(32, 1, 4)
        conv.weight_loader(conv, full)
        regions = {v.name: v for v in describe(model)}
        for part, width, rows in zip("qkv", (8, 8, 16), full.split([8, 8, 16])):
            region = regions[f"gdn.conv1d.{part}.weight"]
            self.assertEqual(region.origin, (width // 2, 0, 0))
            offset = region.offset // conv.element_size()
            actual = conv.flatten().narrow(0, offset, region.nbytes // region.itemsize)
            torch.testing.assert_close(actual, rows.chunk(2)[1].flatten())
        self.assertEqual(regions["gdn.A_log"].origin, (2,))
        self.assertEqual(regions["gdn.in_proj_z.weight"].origin, (8, 0))
        self.assertEqual(regions["gdn.in_proj_a.weight"].origin, (2, 0))

    def test_gemma_cache_is_rebuilt_from_received_weight(self):
        from sglang.srt.layers.layernorm import GemmaRMSNorm

        model = native_layer(1, 0, "qkv")
        model.norm = GemmaRMSNorm(4).to(torch.bfloat16)
        model.norm.weight.data.copy_(torch.arange(4))
        regions = describe(model)
        self.assertIn("norm.weight", {r.name for r in regions})
        finalize_target(model)
        torch.testing.assert_close(model.norm.gemma_weight, model.norm.weight + 1)

    @unittest.skipUnless(HAS_RESHARD, "requires mooncake.reshard.weight")
    def test_grouped_experts_and_mixed_precision(self):
        # Gate and up share one storage per expert, split inside each projection.
        weights = {
            "experts": torch.arange(96, dtype=torch.bfloat16).view(2, 2, 8, 3),
            "A_log": torch.arange(8, dtype=torch.float32),
            "tid2eid": torch.arange(12, dtype=torch.int32).view(6, 2),
        }
        splits = {"experts": 2, "A_log": 0, "tid2eid": None}

        def regions(state, rank):
            for name, t in state.items():
                dim = splits[name]
                offset = [0] * t.ndim
                if dim is not None:
                    offset[dim] = rank * t.shape[dim]
                yield Region(
                    name,
                    tuple(weights[name].shape),
                    tuple(offset),
                    tuple(t.shape),
                    dim,
                    1,
                    t.data_ptr(),
                    t.nbytes,
                    0,
                    str(t.dtype).removeprefix("torch."),
                )

        source = (reshard.LayoutShard("s", "host:1", 0, 0, tuple(regions(weights, 0))),)
        expected = [
            {
                k: v if splits[k] is None else v.chunk(2, dim=splits[k])[rank]
                for k, v in weights.items()
            }
            for rank in range(2)
        ]
        states = [
            {k: torch.empty(v.shape, dtype=v.dtype) for k, v in ref.items()}
            for ref in expected
        ]
        target = tuple(
            reshard.LayoutShard(
                f"t{rank}", "host:2", 0, rank, tuple(regions(state, rank))
            )
            for rank, state in enumerate(states)
        )
        for rank, state in enumerate(states):
            # Four expert/projection rows consume the first plan's budget.
            with patch(
                "mooncake.reshard.weight.PlanningLimits",
                return_value=SimpleNamespace(max_total_lowered_segments=4),
            ):
                prepared = reshard.plan(source, target, spec(1), spec(2, rank), "v")
            self.assertEqual(len(prepared), 2)
            reshard.execute(HostCopy(), prepared)
            for k, t in state.items():
                self.assertTrue(torch.equal(t, expected[rank][k]), k)
        bad = msgspec.structs.replace(source[0].regions[-1], dtype="float32")
        altered = msgspec.structs.replace(
            source[0], regions=(*source[0].regions[:-1], bad)
        )
        with self.assertRaisesRegex(ValueError, "incompatible layout: tid2eid"):
            reshard.plan((altered,), target, spec(1), spec(2), "v")

    def test_unknown_weight(self):
        model = native_layer(1, 0, "qkv")
        model.extra = torch.nn.Parameter(torch.empty(2))
        with self.assertRaisesRegex(
            ValueError, "layout does not cover complete tensor: extra"
        ):
            describe(model)

    def test_padding_and_alias(self):
        model = native_layer(2, 1, "vocab")
        regions = describe(model, initialize_padding=True)
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].origin, (64, 0))
        self.assertEqual(regions[0].local, (1, 4))
        self.assertEqual(model.lm_head.weight[1:].count_nonzero(), 0)
        self.assertTrue((model.lm_head.weight[0] == -1).all())

    @unittest.skipUnless(HAS_RESHARD, "requires mooncake.reshard.weight")
    def test_native_loaders(self):
        for kind, a, b in [
            ("qkv", 1, 4),
            ("qkv", 4, 2),
            ("qkv", 4, 1),
            ("vocab", 1, 2),
            ("vocab", 2, 1),
        ]:
            with self.subTest(kind=kind, source=a, target=b):
                sources = [native_layer(a, i, kind) for i in range(a)]
                targets = [native_layer(b, i, kind) for i in range(b)]
                for model in sources:
                    load(model, kind)
                source = shards(sources, "src")
                target = shards(targets, "dst", target=True)
                for i, m in enumerate(targets):
                    prepared = reshard.plan(source, target, spec(a), spec(b, i), "v1")
                    reshard.execute(HostCopy(), prepared)
                    ref = native_layer(b, i, kind)
                    load(ref, kind)
                    self.assertTrue(torch.equal(m.proj.weight, ref.proj.weight))

    @unittest.skipUnless(HAS_RESHARD, "requires mooncake.reshard.weight")
    def test_batch_skips_empty_source_pp_stages(self):
        # PP2 -> PP1, one layer per batch. Each batch has just one source owner.
        src = torch.tensor([1, 2], dtype=torch.bfloat16)
        dst = torch.zeros_like(src)

        def region(t, i):
            return Region(
                f"layer{i}",
                (1,),
                (0,),
                (1,),
                None,
                1,
                t.data_ptr(),
                t.nbytes,
                i * t.element_size(),
            )

        source = tuple(
            reshard.LayoutShard(f"s{i}", f"host:{i + 1}", i, 0, (region(src, i),))
            for i in range(2)
        )
        target = (
            reshard.LayoutShard("t", "host:3", 0, 0, (region(dst, 0), region(dst, 1))),
        )
        src_spec = spec(1)
        src_spec.pp_size = 2
        with patch(
            "mooncake.reshard.weight.PlanningLimits",
            return_value=SimpleNamespace(max_total_lowered_segments=1),
        ):
            prepared = reshard.plan(source, target, src_spec, spec(1), "v")
        reshard.execute(HostCopy(), prepared)
        self.assertTrue(torch.equal(dst, src))

    @unittest.skipUnless(HAS_RESHARD, "requires mooncake.reshard.weight")
    def test_invalid_layout_before_io(self):
        models = [native_layer(1, 0, "qkv"), native_layer(1, 0, "qkv")]
        source = shards(models[:1], "src")
        target = shards(models[1:], "dst")
        with self.assertRaisesRegex(ValueError, "devices overlap"):
            reshard.plan(source, source, spec(1), spec(1), "v")
        bad = msgspec.structs.replace(target[0], regions=target[0].regions[1:])
        with self.assertRaisesRegex(ValueError, "inventories"):
            reshard.plan(source, (bad,), spec(1), spec(1), "v")
        first = msgspec.structs.replace(target[0].regions[0], origin=(99, 0))
        bad = msgspec.structs.replace(
            target[0], regions=(first, *target[0].regions[1:])
        )
        with self.assertRaisesRegex(ValueError, "bounds|exceed|outside"):
            reshard.plan(source, (bad,), spec(1), spec(1), "v")

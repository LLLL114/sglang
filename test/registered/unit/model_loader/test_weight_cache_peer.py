# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for checkpoint-free peer loading."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.weight_cache import config
from sglang.srt.weight_cache.peer import loader, mooncake
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class HostCopy:
    def batch_transfer_sync_read(self, endpoint, targets, sources, sizes):
        for dst, src, n in zip(targets, sources, sizes, strict=True):
            ctypes.memmove(dst, src, n)
        return 0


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

    def test_only_locator_and_local_rank_can_differ(self):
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
        )
        loader.check_compatible(source, target)
        with self.assertRaisesRegex(ValueError, "tp_size"):
            loader.check_compatible(source, dict(target, tp_size=2))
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

# SPDX-License-Identifier: Apache-2.0
"""Layout inspection must agree with export without pinning its storages."""

import gc
import unittest
import weakref
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.weight_cache import load_diff
from sglang.srt.weight_cache.load_diff.format import decode_manifest
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Layer(nn.Module):
    _process_local_fields = frozenset({"scratch", "another"})

    def __init__(self, device):
        super().__init__()
        base = torch.empty(4, 6, device=device)
        self.weight = nn.Parameter(base)
        self.alias = self.weight
        self.register_buffer("view", base[1:, 1::2], persistent=False)
        self.register_buffer("optional", None)
        self.other = nn.Parameter(torch.empty_like(base))
        self.scratch = torch.empty(4, device=device)
        self.another = torch.empty(4, device=device)
        self.cached = [self.view]


class TestLoadDiffLayout(CustomTestCase):
    def test_geometry_on_meta_and_cpu(self):
        cpu = Layer("cpu")
        layout = load_diff.describe(cpu)
        meta = load_diff.describe(Layer("meta"))
        self.assertEqual(meta.tensors, layout.tensors)
        self.assertEqual(meta.registered, layout.registered)
        self.assertEqual(meta.storage_nbytes, layout.storage_nbytes)
        self.assertEqual([v.where for v in meta.local], ["model", "model"])
        tids = layout.registered_tids()
        self.assertEqual(tids["weight"], tids["alias"])
        self.assertNotIn("optional", tids)
        w = layout.tensors[tids["weight"]]
        view = layout.tensors[tids["view"]]
        self.assertEqual(w.sid, view.sid)
        self.assertNotEqual(w.sid, layout.tensors[tids["other"]].sid)
        self.assertEqual(layout.storage_nbytes, (96, 96))
        self.assertEqual((view.offset, view.shape, view.stride), (28, [3, 3], [6, 2]))
        self.assertEqual(len(layout.local), 2)
        self.assertEqual(layout.places[0].tid, tids["view"])
        base = load_diff.record_construction(cpu)
        _, blob = load_diff.export(model=cpu, constructed=base, spec=None)
        exported = decode_manifest(blob)
        for field in ("tensors", "registered", "places", "local"):
            self.assertEqual(getattr(layout, field), tuple(getattr(exported, field)))

    def test_registration_only_skips_plain_state(self):
        model = Layer("meta")
        model.extra = torch.empty(3, device="meta")
        layout = load_diff.describe(model, registered_only=True)
        full = load_diff.describe(model)
        self.assertEqual(layout.registered, full.registered)
        self.assertEqual(layout.tensors, full.tensors[:3])
        self.assertEqual(layout.places, ())
        self.assertEqual(layout.local, ())
        self.assertEqual(len(layout.storage_nbytes), 2)

    def test_no_digest_or_storage_retention(self):
        model = Layer("cpu")
        refs = [weakref.ref(t) for t in (model, model.weight, model.view)]
        storage = torch.multiprocessing.reductions.StorageWeakRef(
            model.weight.untyped_storage()
        )
        with patch(
            "sglang.srt.weight_cache.load_diff.exporter.storage_digests",
            side_effect=AssertionError,
        ):
            layout = load_diff.describe(model)
        del model
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))
        self.assertTrue(storage.expired())
        self.assertEqual(len(layout.tensors), 3)

    def test_meta_cannot_be_published(self):
        model = Layer("meta")
        with self.assertRaisesRegex(load_diff.SnapshotError, "meta"):
            load_diff.export(
                model=model, constructed=load_diff.record_construction(model), spec=None
            )

    def test_local_alias_refused(self):
        for device in ("meta", "cpu"):
            model = Layer(device)
            model.scratch = model.weight.detach()
            with (
                self.subTest(device=device),
                self.assertRaisesRegex(load_diff.SnapshotError, "process-local"),
            ):
                load_diff.describe(model)


if __name__ == "__main__":
    unittest.main()

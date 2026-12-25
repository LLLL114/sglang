# SPDX-License-Identifier: Apache-2.0
"""Storage and scheduling contracts for the two daemon reshard modes."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.weight_cache.inplace import arena_weights, block_wire, windows


def test_uneven_pp_stages_alternate_and_ignore_tp_replicas():
    stages = [(0, 1, 2), (0, 1, 2), (3, 4), (3, 4)]
    order = windows.schedule(stages)
    assert order == [-1, 0, 3, 1, 4, 2]
    # Either rank can force a new rollback batch. A layer is never split.
    costs = [{0: 6, 1: 6, 2: 4}, {3: 7, 4: 5}]
    assert list(windows.batches(order, costs, 10)) == [[-1, 0, 3], [1, 4, 2]]
    assert list(windows.batches(order, [{}, {}], 10)) == [order]


@pytest.mark.parametrize(
    "name,shape",
    [
        ("model.layers.1.mlp.experts.w2_weight", (3, 4, 8)),
        ("model.layers.0.self_attn.o_proj.weight", (4, 8)),
    ],
)
def test_pack_does_not_mutate_source(name, shape):
    source = torch.arange(96).reshape(3, 4, 8)
    if len(shape) == 2:
        source = source[0]
    saved = source.clone()
    original = SimpleNamespace(tp_size=2, ep_size=2, dp_size=1)
    target = SimpleNamespace(tp_size=4, ep_size=2, dp_size=1)
    packed = block_wire.packed_sources({name: source}, original, target)
    expected = torch.stack(saved.chunk(2, dim=-1)).reshape(shape)
    assert torch.equal(packed[name], expected)
    assert packed[name].data_ptr() != source.data_ptr()
    assert torch.equal(source, saved)
    block_wire.convert(packed, 2, pack=False, attention_blocks=2)
    assert torch.equal(packed[name], saved)


def test_streamed_arena_ownership_and_release(monkeypatch):
    # A retained attention view must not pin experts or another layer.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    names = (
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.mlp.experts.w2_weight",
        "model.layers.1.mlp.experts.w2_weight",
    )
    values = arena_weights.allocate_parameters(
        torch, {n: torch.empty(2, 2) for n in names}, {}, set(), {}
    )
    assert len({t.untyped_storage().data_ptr() for t in values.values()}) == 3
    registered = {
        n: torch.nn.Parameter(t, requires_grad=False) for n, t in values.items()
    }
    del values
    original = dict(registered)
    windows.retire(registered, names[:2], {names[0]})
    assert original[names[0]].numel() == 4
    assert original[names[1]].numel() == 0
    assert set(registered) == {names[2]}
    assert registered[names[2]].numel() == 4

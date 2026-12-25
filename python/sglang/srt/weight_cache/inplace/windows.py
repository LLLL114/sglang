# SPDX-License-Identifier: Apache-2.0
"""Partition a validated, detached wire plan by global transformer layer."""

from collections import defaultdict
from dataclasses import replace
from itertools import zip_longest


def layer_id(name):
    # Embeddings, final norm and head share one small, non-layer window.
    prefix, sep, rest = name.partition("layers.")
    if sep and prefix in ("model.", ""):
        return int(rest.split(".", 1)[0])
    return -1


def schedule(ownership):
    """Alternate PP stages so a shrinking stage releases memory as its peer grows."""
    stages = sorted(set(tuple(sorted(ids)) for ids in ownership))
    return [-1] + [
        layer for group in zip_longest(*stages) for layer in group if layer is not None
    ]


def batches(order, packing, cap):
    """Batch rollback layers subject to a per-rank packed-copy budget."""
    used = [0] * len(packing)
    current = []
    for index in order:
        costs = [sizes.get(index, 0) for sizes in packing]
        if current and any(a + b > cap for a, b in zip(used, costs)):
            yield current
            used = [0] * len(packing)
            current = []
        current.append(index)
        used = [a + b for a, b in zip(used, costs)]
    if current:
        yield current


def pack_sizes(parameters, args, peer):
    from . import block_wire

    blocks = block_wire.parts(args, peer)
    attention = block_wire.parts(args, peer, attention=True)
    sizes = defaultdict(int)
    for name, p in parameters.items():
        if block_wire.block_count(name, blocks, attention) > 1:
            sizes[layer_id(name)] += p.numel() * p.element_size()
    return dict(sizes)


def split(plan, window):
    views, tensors, names = defaultdict(list), defaultdict(list), defaultdict(list)
    for view in plan.views:
        index = layer_id(view.tensor_id)
        if index != layer_id(view.parameter_names[0]):
            raise ValueError("a logical tensor crosses layer boundaries")
        views[window[index]].append(view)
    for tensor in plan.tensors:
        tensors[window[layer_id(tensor.tensor_id)]].append(tensor)
    for name in plan.physical.registered_tids().keys() - plan.local_buffers:
        names[window[layer_id(name)]].append(name)
    # Ranks outside a layer's PP stage still publish their rank and endpoint.
    return {
        i: (
            tuple(names[i]),
            replace(
                plan,
                views=tuple(views[i]),
                tensors=tuple(tensors[i]),
                initializations=(),
                local_buffers=frozenset(),
                derived_state=(),
            ),
        )
        for i in set(window.values())
    }


def retire(parameters, names, aliases):
    """Release the old private parameter storage only after peer reset.

    The detached target views for retained parameters already own their storage.
    Other parameters in a shared allocation keep that allocation alive until the
    last consumer is retired. Clear the data even if loader cycles retain the slot.
    """
    for name in names:
        param = parameters.pop(name)
        if name not in aliases:
            param.data = param.new_empty(0)

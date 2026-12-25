# SPDX-License-Identifier: Apache-2.0
"""Inspect a model's current tensor layout without exporting its bytes."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from .exporter import _model_device, _places, _registries, _tensor_entries
from .format import (
    Local,
    ModuleLevel,
    Place,
    Registry,
    SnapshotError,
    TensorEntry,
    Walk,
    _walk_registrations,
    build_storage_table,
    walk_model,
)
from .memory import _localize, _locals


@dataclass(frozen=True)
class TensorLayout:
    """A detached description. Tensor and storage IDs are local to this walk.

    Use registered names to match tensors between walks. Offsets are bytes
    relative to the owning storage. Strides are in elements. No tensor,
    address or allocation owner is retained.
    """

    storage_nbytes: tuple[int, ...]
    tensors: tuple[TensorEntry, ...]
    registered: tuple[Registry, ...]
    places: tuple[Place, ...]
    local: tuple[Local, ...]

    def registered_tids(self) -> dict[str, int]:
        """Map each nonempty registration on a module's first path to its tensor ID."""
        return {
            f"{reg.module}.{entry.name}" if reg.module else entry.name: entry.tid
            for reg in self.registered
            for entry in reg.entries
            if entry.tid is not None
        }


def describe(model: nn.Module, *, registered_only: bool = False) -> TensorLayout:
    """Describe the current views of a materialized or meta model.

    This neither predicts post-load changes nor certifies that export would
    succeed. It needs no construction baseline, reads no tensor data, and
    produces no installable snapshot or digest. With registered_only, inspect
    only parameters and buffers. This skips arbitrary Python state, including
    unregistered aliases and process-local fields, and is not an export check.
    """
    device = _model_device(model)
    if registered_only:
        walk = Walk()
        _walk_registrations(model, walk, keep_objects=False)
    else:
        walk = walk_model(model, module_level=ModuleLevel())
    problems = walk.problems + _localize(walk, device, allow_meta=True)
    table = build_storage_table(walk.tensors, device, allow_meta=True)
    problems += table.problems
    if problems:
        raise SnapshotError("cannot describe model tensor layout", problems)
    tids, entries = _tensor_entries(walk, table)
    return TensorLayout(
        storage_nbytes=tuple(size for _, size, _ in table.storages),
        tensors=tuple(entries),
        registered=tuple(_registries(walk, tids)),
        places=tuple(_places(walk, tids)),
        local=tuple(_locals(walk)),
    )

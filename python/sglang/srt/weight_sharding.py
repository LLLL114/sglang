# SPDX-License-Identifier: Apache-2.0
"""Logical weight shards declared by native modules.

A layer implements describe_weight_shards(builder, path) for its own parameters
and buffers. Names are logical, offsets and extents are in elements, byte_offset
is relative to the local tensor. Consumers choose their own admission policy,
allocation strategy and transport. No communication happens here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import Any, Literal, Protocol, runtime_checkable

import msgspec
import torch

from sglang.srt.weight_cache import load_diff


class WeightManifestError(RuntimeError):
    pass


class WeightPartition(msgspec.Struct, frozen=True, kw_only=True):
    """Explicit module partition, independent of fragment geometry.

    Dense ranks with the same partition rank are replicas. Expert partitions
    use the layer's EP/MoE-TP coordinates and a leading expert dimension.
    """

    kind: Literal["dense", "expert"] = "dense"
    rank: int = 0
    size: int = 1
    dim: int | None = None
    replicas: int = 1

    def __post_init__(self):
        if (
            self.kind not in ("dense", "expert")
            or self.replicas < 1
            or self.size < 1
            or not 0 <= self.rank < self.size
        ):
            raise WeightManifestError("invalid declared weight partition")
        if self.dim is not None and self.dim < 0:
            raise WeightManifestError("partition dimension must be nonnegative")


class LogicalWeightTensor(msgspec.Struct, frozen=True, kw_only=True):
    tensor_id: str
    global_shape: tuple[int, ...]
    dtype: str
    itemsize: int
    partition: WeightPartition
    layout_fingerprint: str

    def definition(self):
        """The descriptor fields that must agree across declaring ranks."""
        return (
            self.global_shape,
            self.dtype,
            self.itemsize,
            self.layout_fingerprint,
            self.partition.kind,
            self.partition.size,
            self.partition.dim,
            self.partition.replicas,
        )


def _storage_key(parameter: Any) -> tuple:
    return (
        int(parameter.untyped_storage().data_ptr()),
        int(parameter.storage_offset()),
        tuple(int(value) for value in parameter.shape),
        tuple(int(value) for value in parameter.stride()),
        str(parameter.dtype).removeprefix("torch."),
    )


@dataclass(frozen=True)
class WeightRegion:
    tensor_id: str
    global_shape: tuple[int, ...]
    global_offset: tuple[int, ...]
    local_shape: tuple[int, ...]
    parameter: torch.Tensor | None
    parameter_names: tuple[str, ...]
    byte_offset: int
    partition: WeightPartition
    layout_fingerprint: str
    itemsize: int
    tid: int | None = None

    @property
    def nbytes(self) -> int:
        return prod(self.local_shape) * self.itemsize


@dataclass(frozen=True)
class WeightInitialization:
    parameter: torch.Tensor | None
    parameter_names: tuple[str, ...]
    byte_offset: int
    nbytes: int
    value: bool | int | float
    tid: int | None = None


def registered_tensors(model):
    return dict(
        (
            *model.named_parameters(remove_duplicate=False),
            *model.named_buffers(remove_duplicate=False),
        )
    )


def _layout_storage_key(tensor):
    # Meta tensors have no allocation and all report the same null data pointer.
    return ("meta", id(tensor)) if tensor.is_meta else _storage_key(tensor)


@dataclass(frozen=True)
class WeightLayoutPlan:
    tensors: tuple[LogicalWeightTensor, ...]
    views: tuple[WeightRegion, ...]
    initializations: tuple[WeightInitialization, ...]
    local_buffers: frozenset[str]
    derived_state: tuple[str, ...]
    bindings: dict[str, tuple]

    def detach(self, model):
        """Annotate the rank-local Load Diff inventory without pinning any storage."""
        self.validate_bindings(model)
        physical = load_diff.describe(model, registered_only=True)
        tids = physical.registered_tids()

        def annotate(region):
            name = region.parameter_names[0]
            return replace(region, parameter=None, tid=tids[name])

        return DetachedLayout(
            self.tensors,
            tuple(map(annotate, self.views)),
            tuple(map(annotate, self.initializations)),
            self.local_buffers,
            self.derived_state,
            physical,
        )

    def validate_bindings(self, model) -> None:
        tensors = registered_tensors(model)
        signatures = {}

        def signature(tensor):
            identity = id(tensor)
            if identity not in signatures:
                signatures[identity] = _layout_storage_key(tensor)
            return signatures[identity]

        if set(tensors) != self.bindings.keys() | self.local_buffers:
            raise WeightManifestError(
                "registered tensor names changed after layout construction"
            )
        for name, expected in self.bindings.items():
            if signature(tensors[name]) != expected:
                raise WeightManifestError(
                    f"weight storage changed after layout construction: {name}"
                )
        for region in (*self.views, *self.initializations):
            if signature(region.parameter) != self.bindings[region.parameter_names[0]]:
                raise WeightManifestError(
                    f"declared tensor storage changed: {region.parameter_names[0]}"
                )

    def initialize_local_regions(self) -> None:
        with torch.no_grad():
            for region in self.initializations:
                itemsize = region.parameter.element_size()
                region.parameter.view(-1).narrow(
                    0, region.byte_offset // itemsize, region.nbytes // itemsize
                ).fill_(region.value)

    def validate_derived_state(self, model) -> None:
        for name in self.derived_state:
            module_name, _, attr = name.rpartition(".")
            module = model.get_submodule(module_name) if module_name else model
            if not isinstance(
                getattr(module, attr, None), (torch.Tensor, bool, int, float)
            ):
                raise WeightManifestError(
                    f"derived weight state was not rebuilt: {name}"
                )


@dataclass(frozen=True)
class DetachedLayout:
    """Logical regions reference a local tensor ID, never a remote rank's ID."""

    tensors: tuple[LogicalWeightTensor, ...]
    views: tuple[WeightRegion, ...]
    initializations: tuple[WeightInitialization, ...]
    local_buffers: frozenset[str]
    derived_state: tuple[str, ...]
    physical: load_diff.TensorLayout

    def rebind(self, model):
        """Allow new allocations and byte offsets, but preserve registrations and views."""
        builder = WeightLayoutBuilder(model)
        current = load_diff.describe(model, registered_only=True)
        if current.registered != self.physical.registered:
            raise WeightManifestError(
                "registered tensor names or aliases changed before rebind"
            )
        tids = self.physical.registered_tids()
        for name, tid in tids.items():
            before = self.physical.tensors[tid]
            after = current.tensors[tid]
            if (before.dtype, before.shape, before.stride) != (
                after.dtype,
                after.shape,
                after.stride,
            ):
                raise WeightManifestError(f"layout geometry changed: {name}")

        def materialize(region):
            name = region.parameter_names[0]
            tensor = builder.tensors[name]
            if (
                region.tid != tids[name]
                or builder._parameter_names(tensor) != region.parameter_names
            ):
                raise WeightManifestError(f"layout aliases changed: {name}")
            rebound = replace(region, parameter=tensor, tid=None)
            builder._check_range(rebound)
            return rebound

        builder._views = list(map(materialize, self.views))
        builder._initializations = list(map(materialize, self.initializations))
        builder._declarations = {t.tensor_id: t for t in self.tensors}
        for name in self.local_buffers:
            builder.local_buffer(name)
        builder.derived(*self.derived_state)
        result = builder.build()
        result.validate_derived_state(model)
        return result


class WeightLayoutBuilder:
    """Account for every parameter/buffer without inspecting tensor values.

    Each declared region is a logical box stored as one contiguous byte range.
    Helpers emit a fixed number of boxes per fusion segment or expert; arbitrary
    tensor transforms and per-element fragmentation are deliberately unsupported.
    """

    def __init__(self, model: Any, *, allow_meta: bool = False):
        self.model = model
        self.allow_meta = allow_meta
        self.tensors = registered_tensors(model)
        self._names = {}
        for name, tensor in self.tensors.items():
            self._names.setdefault(_layout_storage_key(tensor), []).append(name)
        self._views = []
        self._initializations = []
        self._local_buffers = set()
        self._derived_state = []
        self._view_index = set()
        self._initialization_index = set()
        self._declarations = {}
        self._declared_children = set()

    def claim_child(self, module):
        """The parent has declared this child using its custom loader semantics."""
        self._declared_children.add(id(module))

    def _parameter_names(self, tensor):
        names = self._names.get(_layout_storage_key(tensor))
        if names is None:
            raise WeightManifestError(
                "layout region does not reference registered storage"
            )
        if (
            tensor.is_sparse
            or not tensor.is_contiguous()
            or (tensor.is_meta and not self.allow_meta)
        ):
            raise WeightManifestError(f"unsupported runtime storage: {names[0]}")
        # Preserve registration order. Load Diff, like named_modules(), records
        # the first path of a shared module, which need not sort first.
        return tuple(names)

    @staticmethod
    def check_shape(tensor, expected):
        if tuple(tensor.shape) != tuple(expected):
            raise WeightManifestError(
                f"unexpected weight shape: {tuple(tensor.shape)} != {tuple(expected)}"
            )

    def replicated(self, tensor, name):
        self.region(tensor, name, global_shape=tuple(tensor.shape))

    def region(
        self,
        tensor,
        tensor_id,
        *,
        global_shape,
        global_offset=None,
        local_shape=None,
        byte_offset=0,
        partition=WeightPartition(),
        layout_fingerprint="sglang:row-major",
    ):
        global_shape = tuple(global_shape)
        local_shape = tuple(local_shape if local_shape is not None else tensor.shape)
        global_offset = tuple(
            global_offset if global_offset is not None else (0,) * len(global_shape)
        )
        if (
            not tensor_id
            or not layout_fingerprint
            or not (len(global_shape) == len(global_offset) == len(local_shape))
            or any(
                g <= 0 or n <= 0 or o < 0 or o + n > g
                for g, o, n in zip(global_shape, global_offset, local_shape)
            )
        ):
            raise WeightManifestError(f"invalid logical region: {tensor_id}")
        names = self._parameter_names(tensor)
        self._declare(
            tensor,
            tensor_id,
            global_shape=global_shape,
            partition=partition,
            layout_fingerprint=layout_fingerprint,
        )
        region = WeightRegion(
            tensor_id,
            global_shape,
            global_offset,
            local_shape,
            tensor,
            names,
            byte_offset,
            partition,
            layout_fingerprint,
            itemsize=tensor.element_size(),
        )
        self._check_range(region)
        # The same exact storage can be exposed by multiple names (tied heads).
        # _declare already checked that this tensor ID has one dtype,
        # global shape, partition and packing.
        key = (names, byte_offset, tensor_id, global_offset, local_shape)
        if key not in self._view_index:
            self._view_index.add(key)
            self._views.append(region)

    def declare(
        self,
        tensor,
        tensor_id,
        *,
        global_shape,
        partition=WeightPartition(),
        layout_fingerprint="sglang:row-major",
    ):
        """Keep ownership even when this rank has only vocabulary padding."""
        self._parameter_names(tensor)
        self._declare(
            tensor,
            tensor_id,
            global_shape=global_shape,
            partition=partition,
            layout_fingerprint=layout_fingerprint,
        )

    def _declare(
        self,
        tensor,
        tensor_id,
        *,
        global_shape,
        partition=WeightPartition(),
        layout_fingerprint="sglang:row-major",
    ):
        """Declare already validated storage without repeating its lookup."""
        shape = tuple(global_shape) or (1,)
        if (
            not tensor_id
            or any(n <= 0 for n in shape)
            or (partition.dim is not None and partition.dim >= len(shape))
        ):
            raise WeightManifestError(f"invalid tensor declaration: {tensor_id}")
        declaration = LogicalWeightTensor(
            tensor_id=tensor_id,
            global_shape=shape,
            dtype=str(tensor.dtype).removeprefix("torch."),
            itemsize=tensor.element_size(),
            partition=partition,
            layout_fingerprint=layout_fingerprint,
        )
        if self._declarations.setdefault(tensor_id, declaration) != declaration:
            raise WeightManifestError(f"conflicting tensor declaration: {tensor_id}")

    def initialize(self, tensor, *, byte_offset, nbytes, value=0):
        if nbytes == 0:
            return
        region = WeightInitialization(
            tensor, self._parameter_names(tensor), byte_offset, nbytes, value
        )
        self._check_range(region)
        key = (region.parameter_names, byte_offset, nbytes, value)
        if key not in self._initialization_index:
            self._initializations.append(region)
            self._initialization_index.add(key)

    @staticmethod
    def _check_range(region):
        itemsize = region.parameter.element_size()
        if (
            region.byte_offset < 0
            or region.nbytes <= 0
            or region.byte_offset % itemsize
            or region.nbytes % itemsize
            or region.byte_offset + region.nbytes > region.parameter.numel() * itemsize
        ):
            raise WeightManifestError(
                f"layout byte range is out of bounds: {region.parameter_names[0]}"
            )

    def local_buffer(self, name):
        try:
            buffer = self.model.get_buffer(name)
        except AttributeError:
            buffer = None
        if buffer is None:
            raise WeightManifestError(
                f"local initialization must name a buffer: {name}"
            )
        # A reused module (e.g. rotary cache) has just one declaration.
        for alias in self._names.get(_layout_storage_key(buffer), ()):
            if self.tensors[alias] is not buffer:
                continue
            try:
                self.model.get_buffer(alias)
            except AttributeError:
                raise WeightManifestError(
                    f"local buffer aliases a registered parameter: {alias}"
                ) from None
            self._local_buffers.add(alias)
        self._local_buffers.add(name)

    def derived(self, *names):
        for name in names:
            if name in self.tensors:
                raise WeightManifestError(
                    f"derived state must not replace registered storage: {name}"
                )
            self._derived_state.append(name)

    def build(self):
        # Exact aliases were grouped above. Different overlapping views cannot
        # independently own the same bytes, even if both declarations are full.
        intervals = sorted(
            (
                tensor.data_ptr(),
                tensor.data_ptr() + tensor.numel() * tensor.element_size(),
                names[0],
            )
            for names in self._names.values()
            if (tensor := self.tensors[names[0]]).numel() and not tensor.is_meta
        )
        for previous, current in zip(intervals, intervals[1:]):
            if current[0] < previous[1]:
                raise WeightManifestError(
                    f"overlapping registered tensor storage: {previous[2]}, {current[2]}"
                )
        grouped, signatures = {}, {}
        for region in (*self._views, *self._initializations):
            identity = id(region.parameter)
            if identity not in signatures:
                signatures[identity] = _layout_storage_key(region.parameter)
            grouped.setdefault(signatures[identity], []).append(region)
        for key, names in self._names.items():
            local = set(names) & self._local_buffers
            if local:
                if local != set(names) or key in grouped:
                    raise WeightManifestError(
                        f"conflicting local buffer declaration: {names[0]}"
                    )
                continue
            tensor = self.tensors[names[0]]
            cursor = 0
            for region in sorted(grouped.get(key, ()), key=lambda r: r.byte_offset):
                if region.byte_offset != cursor:
                    raise WeightManifestError(
                        f"layout regions overlap or leave a gap: {names[0]}"
                    )
                cursor += region.nbytes
            if cursor != tensor.numel() * tensor.element_size():
                raise WeightManifestError(
                    f"layout does not cover complete tensor: {names[0]}"
                )
        plan = WeightLayoutPlan(
            tuple(self._declarations[name] for name in sorted(self._declarations)),
            tuple(self._views),
            tuple(self._initializations),
            frozenset(self._local_buffers),
            tuple(self._derived_state),
            {
                n: _layout_storage_key(t)
                for n, t in self.tensors.items()
                if n not in self._local_buffers
            },
        )
        plan.validate_bindings(self.model)
        return plan


@runtime_checkable
class SupportsWeightSharding(Protocol):
    def describe_weight_shards(self, builder: WeightLayoutBuilder, path: str) -> None:
        """Declare this module's layout without loading data or traversing children."""
        ...


def describe_weight_shards(
    model: torch.nn.Module, *, allow_meta: bool = False
) -> WeightLayoutPlan:
    """Collect logical regions for live or meta tensors. Reject uncovered bytes.

    The caller validates the model and backend. Live plans expose the bound
    parameters to a peer publisher. Use plan.detach(model) before replacing
    or releasing storage, e.g. when streaming between resident ranks.
    """
    builder = WeightLayoutBuilder(model, allow_meta=allow_meta)
    for path, module in model.named_modules():
        if id(module) not in builder._declared_children and isinstance(
            module, SupportsWeightSharding
        ):
            module.describe_weight_shards(builder, path)
    return builder.build()

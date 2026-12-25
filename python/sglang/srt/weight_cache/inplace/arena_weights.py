# SPDX-License-Identifier: Apache-2.0
"""Bounded parameter arenas for private daemon weights."""

import gc
import weakref

from .tensor_aliases import capture_tensor_aliases, rebind_tensor_aliases

# Per allocation and per source release unit, not a cap on total resident memory.
CAP_BYTES = 1 << 30


def parameter_slots(model):
    """Count a module reachable on two paths once, but keep distinct tied slots."""
    return {
        f"{prefix}.{name}" if prefix else name: value
        for prefix, module in model.named_modules()
        for name, value in module.named_parameters(
            recurse=False, remove_duplicate=False
        )
    }


def chunks(parameters, names):
    batches, batch, size, dtype = [], [], 0, None
    for name in sorted(names):
        value = parameters[name]
        nbytes = value.numel() * value.element_size()
        if nbytes > CAP_BYTES or not value.is_contiguous():
            raise ValueError(
                "arena requires contiguous parameters no larger than 1 GiB"
            )
        if batch and (size + nbytes > CAP_BYTES or value.dtype != dtype):
            batches.append((batch, size))
            batch, size = [], 0
        batch.append(name)
        size += nbytes
        dtype = value.dtype
    if batch:
        batches.append((batch, size))
    return batches


def source_chunks(parameters, names):
    """Keep registered parameters of each old storage in one release unit."""
    names = set(names)
    if not names <= parameters.keys():
        raise KeyError(next(iter(names - parameters.keys())))
    if len({str(p.device) for p in parameters.values()}) > 1:
        raise ValueError("source arenas require a single source device")
    # Retain storage identities, not owners that would pin the old allocations.
    groups = {}
    for name, value in parameters.items():
        storage = value.untyped_storage()
        if not value.numel() or not storage.data_ptr():
            raise ValueError("source arenas require nonempty materialized storage")
        key = (str(value.device), storage.data_ptr())
        groups.setdefault(key, []).append(name)
    batches, batch, size, dtype = [], [], 0, None
    for members in sorted(groups.values(), key=min):
        if not names.intersection(members):
            continue
        intervals, payload, member_dtype = [], 0, parameters[members[0]].dtype
        for name in members:
            value = parameters[name]
            nbytes = value.numel() * value.element_size()
            offset = value.storage_offset() * value.element_size()
            if (
                not value.is_contiguous()
                or value.dtype != member_dtype
                or offset < 0
                or offset + nbytes > value.untyped_storage().nbytes()
            ):
                raise ValueError("unsupported source storage member range or dtype")
            intervals.append((offset, offset + nbytes))
            payload += nbytes
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("overlapping source storage members")
        if payload > CAP_BYTES:
            raise ValueError("source storage release unit exceeds the 1 GiB arena cap")
        if batch and (size + payload > CAP_BYTES or member_dtype != dtype):
            batches.append((batch, size))
            batch, size = [], 0
        batch.extend(sorted(members))
        size += payload
        dtype = member_dtype
    if batch:
        batches.append((batch, size))
    return batches


def detach_source_weights(source):
    """Unlink private parameters after a PP transfer with disjoint target storage."""
    refs = [weakref.ref(p) for p in source.parameters()]
    for module in source.modules():
        module._parameters.clear()
    return refs


def active_blocks(snapshot, pointers):
    """Find old tensor addresses still backed by active allocator blocks."""
    alive = []
    for segment in snapshot:
        cursor = segment["address"]
        for block in segment["blocks"]:
            address = block.get("address", cursor)
            if block["state"].startswith("active"):
                alive.extend(
                    p for p in pointers if address <= p < address + block["size"]
                )
            cursor = address + block["size"]
    return sorted(set(alive))


def _allocate_views(torch, parameters, names, size, device):
    first = parameters[names[0]]
    arena = torch.empty(size // first.element_size(), dtype=first.dtype, device=device)
    views = {}
    offset = 0
    for name in names:
        value = parameters[name]
        views[name] = arena.narrow(0, offset, value.numel()).view(value.shape)
        offset += value.numel()
    return arena, views


def _replace_parameter(torch, model, name, value):
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    previous = parent._parameters[leaf]
    replacement = torch.nn.Parameter(value, requires_grad=previous.requires_grad)
    replacement.__dict__.update(previous.__dict__)
    parent._parameters[leaf] = replacement
    return replacement


def _source_aliases(model, parameters, batches):
    # Keep the temporary alias list scoped here. Holding even the last original
    # tensor in the caller would prevent release of its backing allocation.
    aliases = {}
    registered = {n: parameters[n] for members, _ in batches for n in members}
    if registered:
        for alias in capture_tensor_aliases(model, registered):
            aliases.setdefault(alias[2], []).append(alias)
    return aliases


def separate_retained_storage(torch, model, parameters, aliases):
    """Detach only storage units that mix live aliases and changing weights."""
    if not aliases:
        return
    retained = {parameters[n].untyped_storage().data_ptr() for n in aliases}
    mixed = {
        n
        for n, p in parameters.items()
        if n not in aliases and p.untyped_storage().data_ptr() in retained
    }
    if mixed:
        compact_source(torch, model, parameters, mixed, {}, [])


def compact_source(torch, model, parameters, names, profile, owners):
    """Replace old storage one chunk at a time. Keep the new arenas through transfer."""
    changed = set(names)
    batches = source_chunks(parameters, changed)
    aliases_by_name = _source_aliases(model, parameters, batches)
    sizes = []
    relocated = 0
    for names, _ in batches:
        torch.cuda.synchronize()
        pointers = [parameters[n].data_ptr() for n in names]
        # A prior target arena may hold both changed and retained parameters.
        # Separate them so the retained ones cannot pin the transferred weights.
        for moving in (True, False):
            members = [n for n in names if (n in changed) == moving]
            if not members:
                continue
            size = sum(
                parameters[n].numel() * parameters[n].element_size() for n in members
            )
            if not moving:
                relocated += size
            sizes.append(size)
            arena, views = _allocate_views(
                torch, parameters, members, size, parameters[members[0]].device
            )
            owners.append(arena)
            with torch.no_grad():
                for name, view in views.items():
                    view.copy_(parameters[name])
                    parameters[name] = _replace_parameter(torch, model, name, view)
        for name in names:
            rebind_tensor_aliases(aliases_by_name.pop(name, ()), parameters)
        torch.cuda.synchronize()
        if active_blocks(torch.cuda.memory_snapshot(), pointers):
            gc.collect()
            if active_blocks(torch.cuda.memory_snapshot(), pointers):
                raise RuntimeError(
                    "old changed-source allocation remains active after arena replacement"
                )
        torch.cuda.empty_cache()
    profile.update(
        source_arena_payload_bytes=sum(sizes),
        source_changed_payload_bytes=sum(sizes) - relocated,
        source_relocated_alias_payload_bytes=relocated,
        source_arena_count=len(sizes),
        source_arena_max_bytes=max(sizes, default=0),
        source_release_unit_max_bytes=max((s for _, s in batches), default=0),
        source_release_verified=True,
    )


def allocate_target(torch, model, sources, aliases, profile):
    return allocate_parameters(torch, parameter_slots(model), sources, aliases, profile)


def allocate_parameters(torch, parameters, sources, aliases, profile):
    result = {n: sources[n].detach() for n in aliases}
    from .windows import layer_id

    # Separate layers, and separate EP-stable dense parameters from experts.
    # A single retained attention view would otherwise pin the old experts.
    groups = {}
    for name in parameters.keys() - aliases:
        groups.setdefault((layer_id(name), ".experts." in name), []).append(name)
    batches = [batch for k in sorted(groups) for batch in chunks(parameters, groups[k])]
    profile.update(
        target_arena_count=len(batches),
        target_arena_payload_bytes=sum(s for _, s in batches),
        target_arena_max_bytes=max((s for _, s in batches), default=0),
    )
    for names, size in batches:
        _, views = _allocate_views(
            torch, parameters, names, size, torch.cuda.current_device()
        )
        result.update(views)
    return result


def install_target(torch, model, allocated, source_model):
    aliases = capture_tensor_aliases(
        model,
        {
            **dict(model.named_parameters(remove_duplicate=False)),
            **dict(model.named_buffers(remove_duplicate=False)),
        },
    )
    replacements = {
        name: _replace_parameter(torch, model, name, value)
        for name, value in allocated.items()
    }
    source_buffers = dict(source_model.named_buffers(remove_duplicate=False))
    for name, buffer in model.named_buffers(remove_duplicate=False):
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        parent._buffers[leaf] = replacements[name] = source_buffers.get(name, buffer)
    rebind_tensor_aliases(aliases, replacements)


def retain_derived(source, target, names):
    """Reuse derived attributes only for an unchanged attention layout."""
    for name in names:
        parent, _, attr = name.rpartition(".")
        setattr(
            target.get_submodule(parent),
            attr,
            getattr(source.get_submodule(parent), attr),
        )

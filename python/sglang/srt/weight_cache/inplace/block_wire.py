# SPDX-License-Identifier: Apache-2.0
"""Pair-specific down-weight blocks with one layer of packing scratch."""


def parts(args, peer_args, *, attention=False):
    """Block the wider local shard into the narrower peer's column ranges."""

    def width(layout):
        return layout.tp_size // (layout.dp_size if attention else layout.ep_size)

    local, peer = width(args), width(peer_args)
    if max(local, peer) % min(local, peer):
        raise ValueError("Shard counts must divide one another")
    return max(1, peer // local)


def block_count(name, blocks, attention_blocks):
    if name.endswith("experts.w2_weight"):
        return blocks
    if "self_attn.o_proj." in name:
        return attention_blocks
    return 1


def _blocked_parameters(parameters, blocks, attention_blocks):
    for name, value in parameters.items():
        count = block_count(name, blocks, attention_blocks)
        if count == 1:
            continue
        if value.shape[-1] % count:
            raise ValueError("down width must divide wire blocks")
        yield value, count


def validate(parameters, blocks, *, attention_blocks=1):
    for _ in _blocked_parameters(parameters, blocks, attention_blocks):
        pass


def convert(parameters, blocks, *, pack, attention_blocks=1):
    peak = total = 0
    for value, count in _blocked_parameters(parameters, blocks, attention_blocks):
        value = value.detach()
        value = value.view(1, *value.shape) if len(value.shape) == 2 else value
        experts, hidden, width = value.shape
        chunk = width // count
        scratch = value.clone()
        size = scratch.numel() * scratch.element_size()
        peak, total = max(peak, size), total + size
        if pack:
            wire = value.view(count, experts, hidden, chunk)
            for block in range(count):
                wire[block].copy_(scratch[:, :, block * chunk : (block + 1) * chunk])
        else:
            wire = scratch.view(count, experts, hidden, chunk)
            for block in range(count):
                value[:, :, block * chunk : (block + 1) * chunk].copy_(wire[block])
        del wire, scratch
    return dict(scratch_peak_bytes=peak, scratch_total_bytes=total)


def packed_sources(parameters, args, peer_args):
    """Pack split columns without ever writing into the resident source."""
    blocks = parts(args, peer_args)
    attention = parts(args, peer_args, attention=True)
    result = {}
    for name, value in parameters.items():
        count = block_count(name, blocks, attention)
        value = value.detach()
        if count > 1:
            # [expert, hidden, block, width] -> [block, expert, hidden, width].
            width = value.shape[-1]
            value = (
                value.reshape(-1, count, width // count)
                .transpose(0, 1)
                .contiguous()
                .view_as(value)
            )
        result[name] = value
    return result

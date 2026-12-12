from __future__ import annotations

import torch
import torch.distributed as dist

from ..distributed.runtime import RUNTIME


def shrink_tensor(value: torch.Tensor, dim: int) -> torch.Tensor:
    if not RUNTIME.sequence_parallel:
        return value
    length = value.shape[dim]
    if length % RUNTIME.sp_size:
        raise ValueError(
            f"dimension {dim} length {length} is not divisible by {RUNTIME.sp_size}"
        )
    local = length // RUNTIME.sp_size
    return value.narrow(dim, RUNTIME.sp_rank * local, local)


def all_to_all_4d(
    value: torch.Tensor, scatter_dim: int = 2, gather_dim: int = 1
) -> torch.Tensor:
    if not RUNTIME.sequence_parallel:
        return value
    if value.ndim != 4:
        raise ValueError(f"all_to_all_4d expects 4-D input, got {value.shape}")
    world = RUNTIME.sp_size
    if scatter_dim == 2 and gather_dim == 1:
        batch, shard_seq, heads, head_dim = value.shape
        if heads % world:
            raise ValueError("attention heads must be divisible by sp_size")
        local_heads = heads // world
        source = (
            value.reshape(batch, shard_seq, world, local_heads, head_dim)
            .transpose(0, 2)
            .contiguous()
        )
        target = torch.empty_like(source)
        dist.all_to_all_single(target, source, group=RUNTIME.group)
        return (
            target.reshape(shard_seq * world, batch, local_heads, head_dim)
            .transpose(0, 1)
            .contiguous()
        )
    if scatter_dim == 1 and gather_dim == 2:
        batch, sequence, local_heads, head_dim = value.shape
        if sequence % world:
            raise ValueError("sequence length must be divisible by sp_size")
        local_sequence = sequence // world
        source = (
            value.reshape(batch, world, local_sequence, local_heads, head_dim)
            .transpose(0, 3)
            .transpose(0, 1)
            .contiguous()
            .reshape(world, local_heads, local_sequence, batch, head_dim)
        )
        target = torch.empty_like(source)
        dist.all_to_all_single(target, source, group=RUNTIME.group)
        return (
            target.reshape(local_heads * world, local_sequence, batch, head_dim)
            .transpose(0, 2)
            .contiguous()
        )
    raise ValueError("supported all-to-all layouts are (2 -> 1) and (1 -> 2)")


def all_gather(value: torch.Tensor, dim: int = 1) -> torch.Tensor:
    if not RUNTIME.sequence_parallel:
        return value
    parts = [torch.empty_like(value) for _ in range(RUNTIME.sp_size)]
    dist.all_gather(parts, value.contiguous(), group=RUNTIME.group)
    return torch.cat(parts, dim=dim)

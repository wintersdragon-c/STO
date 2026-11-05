"""Data-parallel helpers for STO over torch.distributed (gloo, CPU tensors over TCP).

Each rank is one process with one GPU and a full model replica. Ranks split the requests and
the FE records into contiguous blocks; rank 0 alone solves each layer and broadcasts the update,
which every rank writes. Without an initialized process group every helper is the plain
single-process operation.
"""

import math

import torch
import torch.distributed as torch_dist

from .residuals import compute_layer_residuals

CHUNK = 1 << 26  # elements per broadcast or point-to-point message


def is_dist():
    return torch_dist.is_available() and torch_dist.is_initialized()


def rank():
    return torch_dist.get_rank() if is_dist() else 0


def world():
    return torch_dist.get_world_size() if is_dist() else 1


def barrier():
    if is_dist():
        torch_dist.barrier()


def shard_bounds(n, block=1):
    """[start, stop) of this rank's contiguous share of n items, cut at multiples of block."""
    blocks = -(-n // block)
    per, extra = divmod(blocks, world())
    first = rank() * per + min(rank(), extra)
    last = first + per + (rank() < extra)
    return min(first * block, n), min(last * block, n)


def all_gather_cpu(value):
    """Every rank's picklable value, in rank order, on every rank."""
    if not is_dist():
        return [value]
    values = [None] * world()
    torch_dist.all_gather_object(values, value)
    return values


def gather_cpu(value):
    """Every rank's picklable value, in rank order, on rank 0 (None on the other ranks)."""
    if not is_dist():
        return [value]
    values = [None] * world() if rank() == 0 else None
    torch_dist.gather_object(value, values, dst=0)
    return values


def from_root(fn, *args):
    """fn(*args) evaluated on rank 0 and its picklable result broadcast to every rank."""
    if not is_dist():
        return fn(*args)
    value = [fn(*args) if rank() == 0 else None]
    torch_dist.broadcast_object_list(value, src=0)
    return value[0]


def assert_same(value, what):
    """Fail on every rank whose value differs from rank 0's."""
    assert from_root(lambda: value) == value, f"rank {rank()}: {what} differs from rank 0"


def broadcast_cpu(tensor=None, src=0):
    """Rank src's CPU tensor on every rank; the other ranks pass None."""
    if not is_dist():
        return tensor
    meta = [(tuple(tensor.shape), tensor.dtype) if rank() == src else None]
    torch_dist.broadcast_object_list(meta, src=src)
    tensor = tensor.contiguous() if rank() == src else torch.empty(meta[0][0], dtype=meta[0][1])
    for chunk in tensor.view(-1).split(CHUNK):
        torch_dist.broadcast(chunk, src=src)
    return tensor


def send_cpu(tensor, dst):
    """Send a CPU tensor to rank dst, which receives it with recv_cpu."""
    tensor = tensor.contiguous()
    torch_dist.send(torch.tensor([tensor.numel()]), dst)
    for chunk in tensor.view(-1).split(CHUNK):
        torch_dist.send(chunk, dst)


def recv_cpu(out, src):
    """Receive the tensor rank src sends with send_cpu into the contiguous CPU tensor out."""
    numel = torch.empty(1, dtype=torch.long)
    torch_dist.recv(numel, src)
    assert numel.item() == out.numel(), f"rank {src} sent {numel.item()} elements for {tuple(out.shape)}"
    for chunk in out.view(-1).split(CHUNK):
        torch_dist.recv(chunk, src)


def compute_on_owners(fn, count, out):
    """out[i] = fn(i) for i < count, with fn(i) evaluated on rank i % world.

    out is rank 0's preallocated CPU tensor and None on the other ranks. Rank 0 collects the
    items in index order while every rank works through its own items.
    """
    for i in range(count):
        owner = i % world()
        if owner == rank():
            value = fn(i)
            if rank() == 0:
                out[i] = value
            else:
                send_cpu(value, 0)
        elif rank() == 0:
            recv_cpu(out[i], owner)


def layer_keys(compute_ks, model, tok, requests, hparams, layer, context_templates):
    """compute_ks for all requests, each rank computing one block; the keys on rank 0, else None.

    The host's get_reprs_at_idxs runs the flattened (request, template) prompts in batches of
    128. Blocks of lcm(T, 128) / T requests, T prompts per request, keep every batch, and so
    every key, identical to the single-process call.
    """
    if not is_dist():
        return compute_ks(model, tok, requests, hparams, layer, context_templates)
    per_request = sum(len(group) for group in context_templates)
    start, stop = shard_bounds(len(requests), math.lcm(per_request, 128) // per_request)
    keys = None
    if start < stop:
        keys = compute_ks(model, tok, requests[start:stop], hparams, layer, context_templates).cpu()
    parts = gather_cpu(keys)
    if rank() != 0:
        return None
    return torch.cat([part for part in parts if part is not None]).to(next(model.parameters()).device)


def layer_residuals(model, tok, requests, hparams, layer, context_templates):
    """compute_layer_residuals for all requests, each rank optimizing one contiguous block.

    Blocks are cut at multiples of solver_batch_size, so every request is optimized in the same
    batch as in a single process. Every rank returns the full (hidden_dim, n) targets on the
    model's device and all per-request diagnostics, in request order.
    """
    if not is_dist():
        return compute_layer_residuals(model, tok, requests, hparams, layer, context_templates)
    start, stop = shard_bounds(len(requests), max(1, hparams.solver_batch_size))
    assert start < stop, f"rank {rank()} has no requests"
    targets, diagnostics = compute_layer_residuals(
        model, tok, requests[start:stop], hparams, layer, context_templates
    )
    parts = all_gather_cpu((targets.cpu(), diagnostics))
    return (
        torch.cat([part[0] for part in parts], dim=1).to(targets.device),
        [diag for part in parts for diag in part[1]],
    )

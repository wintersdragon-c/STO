"""Per-layer residual targets for all requests, per request or in request blocks."""

import torch

from .compute_r import compute_r
from .compute_r_batched import compute_r_batch


def compute_layer_residuals(model, tok, requests, hparams, layer, context_templates):
    """Return the residual targets (hidden_dim, n) and per-request diagnostics."""
    if hparams.solver_batch_size <= 1:
        r_list, layer_diagnostics = [], []
        for request in requests:
            residual, diag = compute_r(
                model, tok, request, hparams, layer, context_templates
            )
            r_list.append(residual)
            layer_diagnostics.append(diag)
        return torch.stack(r_list, dim=1), layer_diagnostics

    blocks, layer_diagnostics = [], []
    for start in range(0, len(requests), hparams.solver_batch_size):
        block, block_diagnostics = compute_r_batch(
            model,
            tok,
            requests[start : start + hparams.solver_batch_size],
            hparams,
            layer,
            context_templates,
        )
        blocks.append(block)
        layer_diagnostics.extend(block_diagnostics)
    return torch.cat(blocks, dim=1), layer_diagnostics

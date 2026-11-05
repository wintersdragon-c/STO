"""STO on FE's MEMIT editor: FE's seed, context templates, keys, covariance and closed-form solve,
with each layer's residual from STO's per-layer optimization written before the next layer.

Copied from FE algs/memit/memit_main.py (apply_memit_to_model + batch_edit) for one joint batch;
the z-cache residual `zs - cur_zs` is replaced by compute_layer_residuals, and the update of
layer i is written immediately so later layers optimize on the partly edited model.
"""

import json
from copy import deepcopy
from pathlib import Path

import torch

from algs.memit.compute_ks import compute_ks
from algs.memit.memit_main import get_context_templates, set_random_seed, upd_matrix_match_shape
from locate_edit_utils.layer_stats import get_cov
from util import nethook

from .dist import broadcast_cpu, from_root, layer_keys, layer_residuals, rank
from .hparams import STOHyperParams


def layer_scale(hparams: STOHyperParams, i: int) -> float:
    """Share of layer i's residual written into layer i."""
    scale = hparams.layer_update_scales[i] if hparams.layer_update_scales is not None else 1.0
    if hparams.residual_allocation == "dynamic_remaining":
        return scale / (len(hparams.layers) - i)
    return scale


def layer_mu(hparams: STOHyperParams, i: int) -> float:
    mu = hparams.mom2_update_weight
    return float(mu[i] if isinstance(mu, (list, tuple)) else mu)


def apply_sto_fe_to_model(model, tok, requests, hparams: STOHyperParams, cfg, run_dir=None):
    assert list(cfg.llms.layers) == list(hparams.layers), (cfg.llms.layers, hparams.layers)
    for key in ("rewrite_module_tmp", "fact_token", "layer_module_tmp"):
        assert cfg.llms[key] == getattr(hparams, key), key
    set_random_seed(0)
    requests = deepcopy(requests)
    for request in requests:
        if request["target_new"]["str"][0] != " ":
            request["target_new"]["str"] = " " + request["target_new"]["str"]
    root = rank() == 0
    weights = {
        f"{cfg.llms.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{cfg.llms.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in cfg.llms.layers
    }
    weights_copy = {name: weight.detach().clone() for name, weight in weights.items()}
    covs = None
    if root:
        covs = [
            get_cov(cfg, model, tok, layer, cfg.llms.mom2_dataset, cfg.llms.mom2_n_samples, cfg.llms.mom2_dtype,
                    force_recompute=False, cache_filename_suffix=cfg.cache_filename_suffix)
            for layer in cfg.llms.layers
        ]
    # FE generates the templates right after set_random_seed(0) on the unedited model
    context_templates = from_root(get_context_templates, model, tok)

    def keys_fn(model, tok, requests, _hparams, layer, context_templates):
        return compute_ks(model, tok, requests, cfg, layer, context_templates)

    deltas, diagnostics = {}, []
    try:
        for i, layer in enumerate(cfg.llms.layers):
            print(f"\n\nSTO-FE LAYER {layer}\n")
            layer_ks = layer_keys(keys_fn, model, tok, requests, hparams, layer, context_templates)
            targets, layer_diagnostics = layer_residuals(model, tok, requests, hparams, layer, context_templates)
            weight_name = f"{cfg.llms.rewrite_module_tmp.format(layer)}.weight"
            if not root:
                deltas[weight_name] = broadcast_cpu()
                with torch.no_grad():
                    weights[weight_name][...] = weights_copy[weight_name] + deltas[weight_name].to(weights[weight_name].device)
                continue
            layer_ks = layer_ks.T
            print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")
            targets = targets.repeat_interleave(layer_ks.size(1) // targets.size(1), dim=1)
            layer_ks, targets = layer_ks.double(), targets.double()
            scale = layer_scale(hparams, i)
            resid = targets * scale
            device = layer_ks.device
            upd_matrix = torch.linalg.solve(
                layer_ks @ layer_ks.T + layer_mu(hparams, i) * covs[i].to(device).double()
                + cfg.algs.L2 * torch.eye(layer_ks.shape[0], device=device).double(),
                layer_ks @ resid.T,
            )
            upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)
            delta = upd_matrix.float()
            with torch.no_grad():
                weights[weight_name][...] = weights_copy[weight_name] + delta
            deltas[weight_name] = broadcast_cpu(delta.detach().cpu())
            n = len(requests)
            diagnostics.append({
                "layer": layer,
                "per_request": layer_diagnostics,
                "avg_sparsity": sum(d["sparsity"] for d in layer_diagnostics) / n,
                "avg_nll": sum(d["nll"] for d in layer_diagnostics) / n,
                "residual_allocation": hparams.residual_allocation,
                "write_scale": scale,
                "mu": layer_mu(hparams, i),
                "raw_residual_norm": float(targets.norm().item()),
                "write_residual_norm": float(resid.norm().item()),
                "update_norm": float(upd_matrix.norm().item()),
            })
            print(f"STO-FE layer {layer}: avg_sparsity={diagnostics[-1]['avg_sparsity']:.3f} "
                  f"avg_nll={diagnostics[-1]['avg_nll']:.4f} upd_norm={diagnostics[-1]['update_norm']:.2f}", flush=True)
            del layer_ks, targets, resid, upd_matrix, delta
            torch.cuda.empty_cache()
    finally:
        with torch.no_grad():
            for name, weight in weights.items():
                weight[...] = weights_copy[name]
    with torch.no_grad():
        for name, delta in deltas.items():
            weights[name][...] = weights_copy[name] + delta.to(weights[name].device)
    if run_dir is not None and root:
        (Path(run_dir) / "sto_diagnostics.json").write_text(json.dumps(diagnostics, indent=1, ensure_ascii=True))
    return model

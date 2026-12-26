from pathlib import Path

import torch

from algs.memit.memit_main import upd_matrix_match_shape
from algs.prune.prune_main import prune_norm
from algs.rect.rect_main import rect_norm


def _memit_like_update(cfg, i, layer_ks, resid, cov):
    device = layer_ks.device
    upd_type = torch.float
    kk = (layer_ks @ layer_ks.T).to(upd_type)
    eye = cfg.algs.L2 * torch.eye(layer_ks.shape[0], dtype=upd_type, device=device)
    if cfg.algs.L2 != 0:
        lhs = kk + eye
    else:
        lhs = kk + float(cfg.llms.mom2_update_weight[i]) * cov.to(device) + eye
    return torch.linalg.solve(lhs, layer_ks.to(upd_type) @ resid.T)


def load_projections(cfg):
    name = cfg.llms.name.replace("/", "-")
    suffix = ("-" if cfg.cache_filename_suffix != "" else "") + cfg.cache_filename_suffix
    projections = []
    for layer in cfg.llms.layers:
        path = Path(f"{cfg.cache_dir}/null_space_project/{name}/layer-{layer}{suffix}.pt")
        assert path.exists(), f"missing null-space projection {path} (build it with python src/fe_projections.py gpt2)"
        projections.append(torch.load(path, map_location="cpu"))
    return projections


def make_solve(host, cfg, covs):
    if host == "alphaedit":
        projections = load_projections(cfg)

    def solve(i, layer_ks, targets, scale, w0):
        resid = targets.float() * scale
        if host == "rect":
            upd_matrix = rect_norm(cfg, _memit_like_update(cfg, i, layer_ks, resid, covs[i]))
            upd_matrix = upd_matrix_match_shape(upd_matrix, w0.shape)
        elif host == "prune":
            upd_matrix = upd_matrix_match_shape(_memit_like_update(cfg, i, layer_ks, resid, covs[i]), w0.shape)
            upd_matrix = prune_norm(cfg, w0, upd_matrix)
        elif host == "alphaedit":
            device = layer_ks.device
            upd_type = torch.float
            p = projections[i].to(device)
            upd_matrix = torch.linalg.solve(
                p @ (layer_ks @ layer_ks.T).to(upd_type)
                + cfg.algs.L2 * torch.eye(layer_ks.shape[0], dtype=upd_type, device=device),
                p @ layer_ks.to(upd_type) @ resid.T,
            )
            upd_matrix = upd_matrix_match_shape(upd_matrix, w0.shape)
            del p
        else:
            raise ValueError(host)
        mu = None if host == "alphaedit" or cfg.algs.L2 != 0 else float(cfg.llms.mom2_update_weight[i])
        return upd_matrix.float(), resid, mu

    return solve

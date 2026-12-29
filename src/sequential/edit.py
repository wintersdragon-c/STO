import torch

from alphaedit_sequential import apply_AlphaEdit_to_model
from alphaedit_sequential.AlphaEdit_main import get_cov
from util import nethook


def get_project(model, tok, layer, hparams):
    force_recompute = False
    cov = get_cov(
        model,
        tok,
        hparams.rewrite_module_tmp.format(layer),
        hparams.mom2_dataset,
        hparams.mom2_n_samples
        if not force_recompute
        else hparams.mom2_n_samples // 10,
        hparams.mom2_dtype,
        force_recompute=force_recompute,
    ).cpu()
    U, S, _ = torch.linalg.svd(cov, full_matrices=False)
    threshold = hparams.nullspace_threshold
    small_singular_indices = (S < threshold).nonzero(as_tuple=True)[0]
    print(len(small_singular_indices))
    return U[:, small_singular_indices] @ U[:, small_singular_indices].T


def edit(model, tok, records, hparams, edits_per_round):
    names = [f"{hparams.rewrite_module_tmp.format(layer)}.weight" for layer in hparams.layers]
    width = nethook.get_parameter(model, names[-1]).shape[0]
    cache_c = torch.zeros((len(names), width, width), device="cpu")
    projection = torch.zeros_like(cache_c)
    for i, layer in enumerate(hparams.layers):
        projection[i] = get_project(model, tok, layer, hparams)
    original = {name: nethook.get_parameter(model, name).detach().clone().cpu() for name in names}
    for start in range(0, len(records), edits_per_round):
        batch = records[start : start + edits_per_round]
        requests = [
            {"case_id": record["case_id"], **rewrite}
            for record in batch
            for rewrite in (
                record["requested_rewrite"]
                if isinstance(record["requested_rewrite"], list)
                else [record["requested_rewrite"]]
            )
        ]
        model, cache_c = apply_AlphaEdit_to_model(
            model, tok, requests, hparams, cache_template=None, cache_c=cache_c, P=projection
        )
    return {
        name: (nethook.get_parameter(model, name).detach().cpu().float() - original[name].float()).contiguous()
        for name in names
    }


def apply_delta(model, delta):
    with torch.no_grad():
        for name, change in delta.items():
            weight = nethook.get_parameter(model, name)
            weight[...] += change.to(device=weight.device, dtype=weight.dtype)

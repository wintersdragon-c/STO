"""
Per-layer sparse residual solver for STO.

Returns R_l (the residual delta) directly — NOT target_init + delta.
The caller uses R_l as the value matrix in the closed-form writeback.
"""
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from rome import repr_tools
except ImportError:  # FE code base
    from locate_edit_utils import repr_tools
from util import nethook
from .target_tokenization import contextual_target_supervision

from .hparams import STOHyperParams, validate_min_steps_before_nll_stop


def _get_device(model):
    """Return the device of the model."""
    return next(model.parameters()).device


def _measure_sparsity(delta: torch.Tensor, threshold: float) -> float:
    return (delta.detach().abs() < threshold).float().mean().item()


def _get_effective_l1_lambda(hparams: STOHyperParams, layer: int) -> float:
    layer_scales = getattr(hparams, "solver_l1_layer_scales", None)
    if layer_scales is None:
        return float(hparams.solver_l1_lambda)
    try:
        layer_index = hparams.layers.index(layer)
    except ValueError as exc:
        raise ValueError(f"Layer {layer} is not present in hparams.layers") from exc
    return float(hparams.solver_l1_lambda) * float(layer_scales[layer_index])


def compute_r(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: STOHyperParams,
    layer: int,
    context_templates: List[List[str]],
    step_trace_path=None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Solve for the per-layer sparse residual R_l via gradient descent.

    The learnable variable is `delta` (shape: hidden_dim). The optimization
    injects `delta` at the fact-lookup token of `layer` and minimizes
    NLL + KL + weight_decay + L1 over the target prediction.

    Returns:
        residual: the optimized delta (R_l) — shape (hidden_dim,).
                  This IS the residual, not target_init + delta.
        diagnostics: dict with per-step loss components for tuning.
    """
    device = _get_device(model)

    lm_w, ln_f = (
        nethook.get_parameter(model, f"{hparams.lm_head_module}.weight").T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError:
        lm_b = None
    if lm_b is None:  # AlphaEdit's nethook raises for a missing bias, FE's returns None
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    rewriting_prompt_templates = [
        context.format(request["prompt"])
        for context_types in context_templates
        for context in context_types
    ]
    target_id_lists, target_prefix_texts = [], []
    for prompt_template in rewriting_prompt_templates:
        prompt_text = prompt_template.format(request["subject"])
        cur_target_ids, cur_target_prefix_text = contextual_target_supervision(
            tok,
            prompt_text,
            request["target_new"]["str"],
        )
        target_id_lists.append(cur_target_ids)
        target_prefix_texts.append(cur_target_prefix_text)

    if not target_id_lists or not target_id_lists[0]:
        raise ValueError(f"Empty contextual target tokens for request {request!r}")
    if any(cur_target_ids != target_id_lists[0] for cur_target_ids in target_id_lists):
        raise ValueError(
            "Contextual target tokenization differs across STO context templates: "
            f"{target_id_lists}"
        )
    target_ids = torch.tensor(target_id_lists[0], dtype=torch.long, device=device)

    rewriting_prompts, kl_prompts = [
        prompt_template + target_prefix_text
        for prompt_template, target_prefix_text in zip(
            rewriting_prompt_templates, target_prefix_texts
        )
    ], ["{} is a"]
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [prompt.format(request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to(device)

    rewriting_targets = torch.tensor(-100, device=device).repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids) : ex_len] = target_ids

    lookup_idxs = [
        _find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        for i, prompt in enumerate(all_prompts)
    ]

    loss_layer = max(hparams.v_loss_layer, layer)

    hidden_dim = getattr(model.config, "n_embd", None) or model.config.hidden_size
    delta = torch.zeros((hidden_dim,), requires_grad=True, device=device)
    target_init, kl_distr_init = None, None

    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init
        if cur_layer == hparams.layer_module_tmp.format(layer):
            hidden = _extract_hidden(cur_out)
            if target_init is None:
                target_init = hidden[0, lookup_idxs[0]].detach().clone()
            for i, idx in enumerate(lookup_idxs):
                hidden[i, idx, :] += delta
        return cur_out

    opt = torch.optim.Adam([delta], lr=hparams.solver_lr)
    nethook.set_requires_grad(False, model)

    step_trace = []
    last_diag = {}
    skip_threshold = getattr(hparams, "solver_skip_layer_loss_threshold", None)
    skip_nll_threshold = getattr(hparams, "solver_skip_layer_nll_threshold", None)
    early_stop_nll = getattr(hparams, "solver_early_stop_nll", None)
    min_nll_stop_steps = validate_min_steps_before_nll_stop(
        getattr(hparams, "solver_min_steps_before_nll_stop", 1)
    )
    effective_l1_lambda = _get_effective_l1_lambda(hparams, layer)
    for it in range(hparams.solver_num_steps):
        opt.zero_grad()

        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.layer_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits
            kl_logits = torch.stack(
                [
                    logits[i - len(kl_prompts), idx, :]
                    for i, idx in enumerate(lookup_idxs[-len(kl_prompts) :])
                ],
                dim=0,
            )
            kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()

        full_repr = _extract_hidden(
            tr[hparams.layer_module_tmp.format(loss_layer)].output
        )[: len(rewriting_prompts)]
        log_probs = torch.log_softmax(ln_f(full_repr) @ lm_w + lm_b, dim=2)
        loss_per_token = torch.gather(
            log_probs, 2,
            torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2),
        ).squeeze(2)
        mask = (rewriting_targets != -100).float()

        nll_loss_each = -(loss_per_token * mask).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()
        kl_loss = hparams.solver_kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        wd_loss = hparams.solver_weight_decay * (
            torch.norm(delta) / torch.norm(target_init) ** 2
        )
        l1_loss = effective_l1_lambda * torch.norm(delta, p=1)
        total_loss = nll_loss + kl_loss + wd_loss + l1_loss
        nll_value = float(nll_loss.item())
        total_value = float(total_loss.item())

        sparsity = _measure_sparsity(delta, hparams.solver_sparsity_threshold)
        step_record = {
            "step": it,
            "nll": nll_value,
            "kl": kl_loss.item(),
            "wd": wd_loss.item(),
            "l1": l1_loss.item(),
            "total": total_value,
            "sparsity": sparsity,
            "avg_prob": torch.exp(-nll_loss_each).mean().item(),
            "delta_norm": delta.detach().norm().item(),
            "effective_l1_lambda": effective_l1_lambda,
        }
        step_trace.append(step_record)

        last_diag = {
            **step_record,
            "stop_step": it + 1,
            "skipped": False,
            "skip_reason": None,
        }

        if it % 5 == 0 or it == hparams.solver_num_steps - 1:
            print(
                f"  compute_r L{layer} step {it}: "
                f"loss={total_value:.4f} "
                f"(nll={nll_value:.4f} kl={kl_loss.item():.4f} "
                f"wd={wd_loss.item():.4f} l1={l1_loss.item():.4f}) "
                f"sparsity={sparsity:.3f}"
            )

        if (
            it == 0
            and skip_threshold is not None
            and total_value < skip_threshold
        ):
            print(
                f"  compute_r L{layer} step {it}: "
                f"skip layer because initial loss {total_value:.4f} "
                f"< skip_threshold {float(skip_threshold):.4f}"
            )
            last_diag = {
                **step_record,
                "stop_step": it + 1,
                "skipped": True,
                "skip_reason": "initial_total_loss_below_threshold",
                "skip_threshold": float(skip_threshold),
            }
            break

        if (
            it == 0
            and skip_nll_threshold is not None
            and nll_value < skip_nll_threshold
        ):
            print(
                f"  compute_r L{layer} step {it}: "
                f"skip layer because initial nll {nll_value:.4f} "
                f"< nll_skip_threshold {float(skip_nll_threshold):.4f}"
            )
            last_diag = {
                **step_record,
                "stop_step": it + 1,
                "skipped": True,
                "skip_reason": "initial_nll_below_threshold",
                "skip_nll_threshold": float(skip_nll_threshold),
            }
            break

        if (
            early_stop_nll is not None
            and it + 1 >= min_nll_stop_steps
            and nll_value < early_stop_nll
        ):
            last_diag = {
                **step_record,
                "stop_step": it + 1,
                "skipped": False,
                "skip_reason": "nll_below_threshold",
                "early_stop_nll": float(early_stop_nll),
                "solver_min_steps_before_nll_stop": min_nll_stop_steps,
            }
            break

        if total_loss < hparams.solver_early_stop_loss:
            break
        if it == hparams.solver_num_steps - 1:
            break

        total_loss.backward()
        opt.step()

        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    # Write structured step trace if path provided
    if step_trace_path is not None:
        import json
        with open(step_trace_path, "a") as f:
            for rec in step_trace:
                rec["layer"] = layer
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    # Return the RESIDUAL (delta), not target_init + delta
    return delta.detach(), last_diag


def _extract_hidden(layer_output):
    if isinstance(layer_output, tuple):
        return layer_output[0]
    return layer_output


def _find_fact_lookup_idx(prompt, subject, tok, fact_token_strategy, verbose=True):
    if fact_token_strategy == "last":
        ret = -1
    elif "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        ret = repr_tools.get_words_idxs_in_templates(
            tok=tok, context_templates=[prompt], words=[subject],
            subtoken=fact_token_strategy[len("subject_"):],
        )[0][0]
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")
    if verbose:
        sentence = prompt.format(subject)
        print(f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
              tok.decode(tok(sentence)["input_ids"][ret]))
    return ret

"""
Batched per-layer sparse residual solver for STO.

compute_r_batch optimizes one residual row per request in a single forward
pass per step. Row r follows the trajectory compute_r produces for request r
alone: the prompts of different requests are independent sequences, the
objective is the sum of the per-request losses, Adam acts elementwise with a
step count shared by all rows, and every stopping rule is applied per row.
Rows of stopped requests leave the batch, and the blocks up to the edit layer,
whose output is fixed during the layer's optimization, run only at step 0.
After step 0 the blocks above the edit layer process each prompt only from its
edit position on: under causal attention the earlier positions do not depend on
delta, so they enter as the keys and values recorded at step 0.
"""
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from util import nethook

from .compute_r import (
    _extract_hidden,
    _find_fact_lookup_idx,
    _get_device,
    _get_effective_l1_lambda,
)
from .hparams import STOHyperParams, validate_min_steps_before_nll_stop
from .target_tokenization import contextual_target_supervision


def _prepare_request(tok, request: Dict, hparams: STOHyperParams, context_templates):
    """Prompts, contextual target ids and lookup indices, built as compute_r builds them."""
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

    rewriting_prompts = [
        prompt_template + target_prefix_text
        for prompt_template, target_prefix_text in zip(
            rewriting_prompt_templates, target_prefix_texts
        )
    ]
    all_prompts = rewriting_prompts + ["{} is a"]
    lookup_idxs = [
        _find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        for i, prompt in enumerate(all_prompts)
    ]
    return {
        "texts": [prompt.format(request["subject"]) for prompt in all_prompts],
        "target_ids": target_id_lists[0],
        "lookup_idxs": lookup_idxs,
    }


def compute_r_batch(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    hparams: STOHyperParams,
    layer: int,
    context_templates: List[List[str]],
) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
    """
    Solve the per-layer sparse residuals of several requests at once.

    Returns:
        residuals: (hidden_dim, len(requests)); column r is the residual
                   compute_r returns for requests[r].
        diagnostics: one dict per request with compute_r's keys and meaning.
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

    prepared = [
        _prepare_request(tok, request, hparams, context_templates) for request in requests
    ]
    n_req = len(prepared)
    n_rw = len(prepared[0]["texts"]) - 1

    # Rows 0 .. n_req*n_rw-1 hold the rewriting prompts (request-major); the
    # last n_req rows hold each request's KL prompt.
    kl_row0 = n_req * n_rw
    input_tok = tok(
        [text for item in prepared for text in item["texts"][:-1]]
        + [item["texts"][-1] for item in prepared],
        return_tensors="pt",
        padding=True,
    ).to(device)
    lengths = input_tok["attention_mask"].sum(1).tolist()
    full_width = input_tok["input_ids"].shape[1]
    # Suffix batches gather positions by row length, which assumes right padding.
    assert torch.equal(
        input_tok["attention_mask"].bool(),
        torch.arange(full_width, device=device) < input_tok["attention_mask"].sum(1, keepdim=True),
    ), "compute_r_batch expects right-padded prompts"

    layout = []
    for r, item in enumerate(prepared):
        rows = [r * n_rw + j for j in range(n_rw)] + [kl_row0 + r]
        # compute_r pads a request's prompts to that request's longest prompt,
        # so a negative lookup index counts back from that width.
        width = max(lengths[row] for row in rows)
        target_ids = item["target_ids"]
        layout.append({
            "rows": rows,
            "edit": [(row, idx if idx >= 0 else idx + width) for row, idx in zip(rows, item["lookup_idxs"])],
            "nll": [
                (row, t, lengths[row] - len(target_ids) + t, token)
                for row in rows[:-1]
                for t, token in enumerate(target_ids)
            ],
            "target_len": len(target_ids),
        })
    max_target_len = max(len(item["target_ids"]) for item in prepared)
    # Each row's suffix starts at its edit position; its NLL positions lie at or after it.
    starts = {row: pos for item in layout for row, pos in item["edit"]}
    assert all(pos >= starts[row] for item in layout for row, _, pos, _ in item["nll"]), (
        "an NLL position precedes the edit position; the suffix batches need fact_token subject_*"
    )

    def as_index(values):
        return torch.tensor(values, dtype=torch.long, device=device)

    layer_cache, prefix_kv = None, None

    def build(act, suffix):
        """Batch tensors for the still-active requests act; rows of stopped requests are dropped.
        The step-0 batch holds the full prompts with the right padding trimmed to the longest
        remaining row. A suffix batch holds each row from its edit position on, right-padded;
        the earlier positions enter the blocks above the edit layer as left-padded step-0 keys
        and values, and the edit layer replays its step-0 output at the suffix positions.
        delta keeps one row per request, so edit_req indexes it with the request's own position."""
        sel = [row for r in act for row in layout[r]["rows"][:-1]] + [layout[r]["rows"][-1] for r in act]
        new_row = {row: i for i, row in enumerate(sel)}
        shift = {row: starts[row] if suffix else 0 for row in sel}
        edit = [(new_row[row], pos - shift[row], r) for r in act for row, pos in layout[r]["edit"]]
        nll = [(new_row[row], t, pos - shift[row], token) for r in act for row, t, pos, token in layout[r]["nll"]]
        sel_t = as_index(sel)
        if suffix:
            start, length = as_index([starts[row] for row in sel]), as_index([lengths[row] for row in sel])
            prefix_width, width = int(start.max()), int((length - start).max())
            offsets = torch.arange(width, device=device)
            source = (start[:, None] + offsets).clamp(max=full_width - 1)
            prefix_source = torch.arange(prefix_width, device=device) - (prefix_width - start[:, None])
            inputs = {
                "input_ids": input_tok["input_ids"][sel_t[:, None], source],
                "attention_mask": torch.cat(
                    [prefix_source >= 0, start[:, None] + offsets < length[:, None]], dim=1
                ).long(),
                "position_ids": start[:, None] + offsets,
                "cache_position": torch.arange(prefix_width, prefix_width + width, device=device),
            }
            columns = prefix_source.clamp(min=0)
            prefix = {
                i: tuple(t.transpose(1, 2)[sel_t[:, None], columns].transpose(1, 2) for t in kv)
                for i, kv in prefix_kv.items()
            }
        else:
            width = max(lengths[row] for row in sel)
            inputs = {k: input_tok[k][sel_t, :width] for k in ("input_ids", "attention_mask")}
        b = {
            "act": as_index(act),
            "inputs": inputs,
            "edit_rows": as_index([e[0] for e in edit]),
            "edit_pos": as_index([e[1] for e in edit]),
            "edit_req": as_index([e[2] for e in edit]),
            "nll_rows": as_index([e[0] for e in nll]),
            "nll_cols": as_index([e[1] for e in nll]),
            "nll_pos": as_index([e[2] for e in nll]),
            "nll_ids": as_index([e[3] for e in nll]),
            "row_target_len": as_index([layout[r]["target_len"] for r in act for _ in range(n_rw)]),
        }
        stride = n_rw + 1
        b["init_rows"], b["init_pos"] = b["edit_rows"][0::stride], b["edit_pos"][0::stride]
        b["kl_rows"], b["kl_pos"] = b["edit_rows"][n_rw::stride], b["edit_pos"][n_rw::stride]
        if suffix:
            b["cached"] = layer_cache[sel_t[:, None], source]
            b["prefix"] = prefix
        return b

    n_layers = model.config.num_hidden_layers

    def prefix_cache(prefix):
        """A cache with the step-0 keys and values of the positions before each row's suffix in the
        blocks above the edit layer. GPT-J and Qwen2 attention append the suffix through update;
        GPT-2 reads the cache by index as (key, value) pairs and takes the past length from block 0.
        Blocks 0..layer are stubbed, so their entries only carry that length (block 0) or are empty."""
        first = prefix[layer + 1]
        empty = first[0].new_zeros(0)
        cache = DynamicCache()
        cache.key_cache = [first[0]] + [empty] * layer + [prefix[i][0] for i in range(layer + 1, n_layers)]
        cache.value_cache = [first[1]] + [empty] * layer + [prefix[i][1] for i in range(layer + 1, n_layers)]
        return cache

    loss_layer = max(hparams.v_loss_layer, layer)
    layer_name = hparams.layer_module_tmp.format(layer)
    loss_layer_name = hparams.layer_module_tmp.format(loss_layer)

    hidden_dim = getattr(model.config, "n_embd", None) or model.config.hidden_size
    delta = torch.zeros((n_req, hidden_dim), requires_grad=True, device=device)
    target_init, kl_distr_init = None, None
    batch = build(list(range(n_req)), suffix=False)
    batch_act = list(range(n_req))

    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init, layer_cache
        if cur_layer == layer_name:
            hidden = _extract_hidden(cur_out)
            if target_init is None:
                target_init = hidden[batch["init_rows"], batch["init_pos"]].detach().clone()
                layer_cache = hidden.detach().clone()
            hidden[batch["edit_rows"], batch["edit_pos"]] += delta[batch["edit_req"]]
        return cur_out

    def keep_kl_positions(module, args):
        # The model's own vocabulary logits are read only at the KL lookup tokens.
        return (args[0][batch["kl_rows"], batch["kl_pos"]].unsqueeze(1),) + tuple(args[1:])

    # Blocks 0..layer see neither delta nor any weight change during this layer's
    # optimization, so after step 0 their forward is replaced: blocks below the edit
    # layer pass their input through and the edit layer returns its step-0 output
    # (a fresh copy, since edit_output_fn adds delta in place).
    stubbed = [nethook.get_module(model, hparams.layer_module_tmp.format(i)) for i in range(layer + 1)]

    def passthrough(*args, **kwargs):
        return (args[0] if args else kwargs["hidden_states"],)

    def replay(*args, **kwargs):
        return (batch["cached"].clone(),)

    opt = torch.optim.Adam([delta], lr=hparams.solver_lr)
    nethook.set_requires_grad(False, model)

    skip_threshold = getattr(hparams, "solver_skip_layer_loss_threshold", None)
    skip_nll_threshold = getattr(hparams, "solver_skip_layer_nll_threshold", None)
    early_stop_nll = getattr(hparams, "solver_early_stop_nll", None)
    min_nll_stop_steps = validate_min_steps_before_nll_stop(
        getattr(hparams, "solver_min_steps_before_nll_stop", 1)
    )
    effective_l1_lambda = _get_effective_l1_lambda(hparams, layer)
    active = [True] * n_req
    last_diag = [{} for _ in range(n_req)]
    head_hook = model.get_output_embeddings().register_forward_pre_hook(keep_kl_positions)
    try:
        for it in range(hparams.solver_num_steps):
            running = [r for r in range(n_req) if active[r]]
            if it == 1 or running != batch_act:
                batch, batch_act = build(running, suffix=it > 0), running
            if it == 1:
                assert isinstance(_last_out, tuple), "decoder blocks are expected to return tuples"
                for module in stubbed[:-1]:
                    module.forward = passthrough
                stubbed[-1].forward = replay
            opt.zero_grad()

            with nethook.TraceDict(
                module=model,
                layers=[loss_layer_name, layer_name],
                retain_input=False,
                retain_output=True,
                edit_output=edit_output_fn,
            ) as tr:
                if it == 0:
                    out = model(**batch["inputs"], use_cache=True)
                    prefix_width = max(starts.values())
                    prefix_kv = {
                        i: tuple(t[:, :, :prefix_width].detach().clone() for t in out.past_key_values[i])
                        for i in range(layer + 1, n_layers)
                    }
                else:
                    out = model(**batch["inputs"], past_key_values=prefix_cache(batch["prefix"]), use_cache=False)
                kl_logits = out.logits[:, 0, :]
                del out
                kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
                if kl_distr_init is None:
                    kl_distr_init = kl_log_probs.detach().clone()
            _last_out = tr[layer_name].output

            # Only the target positions carry NLL mass; every other position of
            # compute_r's dense (prompt, position) grid is masked to zero.
            n_act = len(running)
            full_repr = _extract_hidden(tr[loss_layer_name].output)
            log_probs = torch.log_softmax(
                ln_f(full_repr[batch["nll_rows"], batch["nll_pos"]]) @ lm_w + lm_b, dim=1
            )
            loss_per_token = torch.zeros(
                (n_act * n_rw, max_target_len), dtype=log_probs.dtype, device=device
            ).index_put(
                (batch["nll_rows"], batch["nll_cols"]),
                log_probs.gather(1, batch["nll_ids"].unsqueeze(1)).squeeze(1),
            )
            nll_loss_each = (-loss_per_token.sum(1) / batch["row_target_len"]).view(n_act, n_rw)
            nll_loss = nll_loss_each.mean(1)
            kl_loss = hparams.solver_kl_factor * torch.nn.functional.kl_div(
                kl_distr_init[batch["act"]], kl_log_probs, log_target=True, reduction="none"
            ).sum(1)
            delta_act = delta[batch["act"]]
            wd_loss = hparams.solver_weight_decay * (
                torch.norm(delta_act, dim=1) / torch.norm(target_init[batch["act"]], dim=1) ** 2
            )
            l1_loss = effective_l1_lambda * torch.norm(delta_act, p=1, dim=1)
            total_loss = nll_loss + kl_loss + wd_loss + l1_loss

            with torch.no_grad():
                values = {
                    "nll": nll_loss,
                    "kl": kl_loss,
                    "wd": wd_loss,
                    "l1": l1_loss,
                    "total": total_loss,
                    "sparsity": (
                        delta_act.detach().abs() < hparams.solver_sparsity_threshold
                    ).float().mean(1),
                    "avg_prob": torch.exp(-nll_loss_each).mean(1),
                    "delta_norm": delta_act.detach().norm(dim=1),
                }
                values = {key: value.cpu().tolist() for key, value in values.items()}
                below_early_stop_loss = (
                    total_loss < hparams.solver_early_stop_loss
                ).tolist()

            for i, r in enumerate(running):
                step_record = {
                    "step": it,
                    "nll": values["nll"][i],
                    "kl": values["kl"][i],
                    "wd": values["wd"][i],
                    "l1": values["l1"][i],
                    "total": values["total"][i],
                    "sparsity": values["sparsity"][i],
                    "avg_prob": values["avg_prob"][i],
                    "delta_norm": values["delta_norm"][i],
                    "effective_l1_lambda": effective_l1_lambda,
                }
                nll_value, total_value = step_record["nll"], step_record["total"]
                last_diag[r] = {
                    **step_record,
                    "stop_step": it + 1,
                    "skipped": False,
                    "skip_reason": None,
                }

                if (
                    it == 0
                    and skip_threshold is not None
                    and total_value < skip_threshold
                ):
                    print(
                        f"  compute_r_batch L{layer} request {r} step {it}: "
                        f"skip layer because initial loss {total_value:.4f} "
                        f"< skip_threshold {float(skip_threshold):.4f}"
                    )
                    last_diag[r] = {
                        **step_record,
                        "stop_step": it + 1,
                        "skipped": True,
                        "skip_reason": "initial_total_loss_below_threshold",
                        "skip_threshold": float(skip_threshold),
                    }
                elif (
                    it == 0
                    and skip_nll_threshold is not None
                    and nll_value < skip_nll_threshold
                ):
                    print(
                        f"  compute_r_batch L{layer} request {r} step {it}: "
                        f"skip layer because initial nll {nll_value:.4f} "
                        f"< nll_skip_threshold {float(skip_nll_threshold):.4f}"
                    )
                    last_diag[r] = {
                        **step_record,
                        "stop_step": it + 1,
                        "skipped": True,
                        "skip_reason": "initial_nll_below_threshold",
                        "skip_nll_threshold": float(skip_nll_threshold),
                    }
                elif (
                    early_stop_nll is not None
                    and it + 1 >= min_nll_stop_steps
                    and nll_value < early_stop_nll
                ):
                    last_diag[r] = {
                        **step_record,
                        "stop_step": it + 1,
                        "skipped": False,
                        "skip_reason": "nll_below_threshold",
                        "early_stop_nll": float(early_stop_nll),
                        "solver_min_steps_before_nll_stop": min_nll_stop_steps,
                    }
                elif (
                    not below_early_stop_loss[i]
                    and it != hparams.solver_num_steps - 1
                ):
                    # Keeps optimizing; any other branch ends this request.
                    continue
                active[r] = False

            if it % 5 == 0 or it == hparams.solver_num_steps - 1:
                def mean(key):
                    return sum(values[key]) / len(running)

                print(
                    f"  compute_r_batch L{layer} step {it}: "
                    f"requests={len(running)}/{n_req} "
                    f"mean loss={mean('total'):.4f} "
                    f"(nll={mean('nll'):.4f} kl={mean('kl'):.4f} "
                    f"wd={mean('wd'):.4f} l1={mean('l1'):.4f}) "
                    f"sparsity={mean('sparsity'):.3f}"
                )

            optimized = [r for r in range(n_req) if active[r]]
            if not optimized:
                break

            stopped = torch.tensor(
                [not flag for flag in active], dtype=torch.bool, device=device
            )
            held = delta.detach().clone()
            position = {r: i for i, r in enumerate(running)}
            total_loss[as_index([position[r] for r in optimized])].sum().backward()
            opt.step()

            with torch.no_grad():
                max_norm = hparams.clamp_norm_factor * target_init.norm(dim=1)
                norms = delta.norm(dim=1)
                clamp = (norms > max_norm) & ~stopped
                delta[clamp] = (
                    delta[clamp] * max_norm[clamp].unsqueeze(1) / norms[clamp].unsqueeze(1)
                )
                # Adam momentum moves rows with zero gradient; a stopped row keeps
                # the value it had when it stopped.
                delta[stopped] = held[stopped]
    finally:
        head_hook.remove()
        for module in stubbed:
            module.__dict__.pop("forward", None)

    return delta.detach().T, last_diag

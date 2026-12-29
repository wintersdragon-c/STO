import typing
from itertools import chain

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from dsets import AttributeSnippets
from sto.target_tokenization import contextual_target_token_ids, encode_token_ids, normalize_target_suffix


def token_match_accuracy_from_ids(predicted_ids: list[int], target_ids: list[int]) -> float:
    if not target_ids:
        return 0.0
    matches = sum(
        int(predicted_ids[idx] == target_ids[idx])
        for idx in range(min(len(predicted_ids), len(target_ids)))
    )
    return float(matches / len(target_ids))


def _normalize_target_suffix(target: str) -> str:
    return normalize_target_suffix(target)


def teacher_forced_token_match_accuracy(
    model,
    tok,
    prompts: typing.List[str],
    target: str,
    batch_size: int = 8,
) -> list:
    if isinstance(prompts, str):
        prompts = [prompts]

    normalized_target = _normalize_target_suffix(target)
    target_ids = tok.encode(normalized_target, add_special_tokens=False)
    if len(target_ids) == 0:
        return [1.0 for _ in prompts]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if getattr(tok, "pad_token_id", None) is None:
        tok.pad_token_id = tok.eos_token_id
    device = next(model.parameters()).device
    scores = []
    original_padding_side = getattr(tok, "padding_side", "right")
    try:
        for prompt in prompts:
            prompt_target_tok = tok(
                prompt + normalized_target,
                padding=False,
                truncation=False,
                return_tensors="pt",
            ).to(device)
            prompt_tok = tok(
                prompt,
                padding=False,
                truncation=False,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(**prompt_target_tok).logits

            if "attention_mask" in prompt_tok:
                prompt_len = int(prompt_tok["attention_mask"][0].sum().item())
            elif getattr(tok, "pad_token_id", None) is not None:
                prompt_len = int((prompt_tok["input_ids"][0] != tok.pad_token_id).sum().item())
            else:
                prompt_len = int(prompt_tok["input_ids"].shape[-1])

            answer_row = torch.argmax(logits, dim=-1)[0].detach().cpu().tolist()
            label_row = prompt_target_tok["input_ids"][0].detach().cpu().tolist()
            predicted_ids = answer_row[prompt_len - 1 : -1]
            target_label_ids = label_row[prompt_len:]
            scores.append(token_match_accuracy_from_ids(predicted_ids, target_label_ids))
    finally:
        tok.padding_side = original_padding_side
    return scores


def test_batch_prediction(
    model,
    tok,
    prefixes: typing.List[str],
    which_correct: str,
    target_new: str,
    target_true: str,
):

    normalized_target_new = _normalize_target_suffix(target_new)
    normalized_target_true = _normalize_target_suffix(target_true)
    prefix_lens = [
        len(encode_token_ids(tok, prefix, add_special_tokens=True))
        for prefix in prefixes
    ]
    prompt_tok = tok(
        [
            f"{prefix}{suffix}"
            for prefix in prefixes
            for suffix in [normalized_target_new, normalized_target_true]
        ],
        padding=True,
        return_tensors="pt",
    ).to(next(model.parameters()).device)

    choice_token_ids = [
        contextual_target_token_ids(tok, prefix, target)
        for prefix in prefixes
        for target in [normalized_target_new, normalized_target_true]
    ]

    with torch.no_grad():
        logits = model(**prompt_tok).logits

    probs = np.zeros((logits.size(0),), dtype=np.float32)
    targets_correct = []

    for i in range(logits.size(0)):
        cur_tok_ids = choice_token_ids[i]
        cur_len = len(cur_tok_ids)
        if cur_len == 0:
            continue

        for j in range(cur_len):
            cur_tok = cur_tok_ids[j]
            probs[i] += -torch.nn.functional.log_softmax(
                logits[i, prefix_lens[i // 2] + j - 1, :], dim=0
            )[cur_tok].item()
        probs[i] /= cur_len

        if (which_correct[i // 2] == 0 and i % 2 == 0) or (
            which_correct[i // 2] == 1 and i % 2 == 1
        ):
            correct = True
            for j in range(cur_len):
                cur_tok = cur_tok_ids[j]

                if logits[i, prefix_lens[i // 2] + j - 1, :].argmax().item() != cur_tok:
                    correct = False
                    break
            targets_correct.append(correct)

    return [
        {"target_new": probs[i].item(), "target_true": probs[i + 1].item()}
        for i in range(0, len(probs), 2)
    ], targets_correct


def compute_rewrite_quality_counterfact(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    record: typing.Dict,
    snips: AttributeSnippets,
    vec: TfidfVectorizer,
    *,
    compute_accuracy: bool = True,
) -> typing.Dict:
    subject, target_new, target_true = (
        record["requested_rewrite"][x] for x in ["subject", "target_new", "target_true"]
    )
    rewrite_prompts = [record["requested_rewrite"]["prompt"].format(subject)]
    paraphrase_prompts = record["paraphrase_prompts"]

    prob_prompts = [
        rewrite_prompts,
        paraphrase_prompts,
    ]
    which_correct = [
        [0 for _ in range(len(rewrite_prompts))],
        [0 for _ in range(len(paraphrase_prompts))],
    ]
    probs, _targets_correct = test_batch_prediction(
        model,
        tok,
        list(chain(*prob_prompts)),
        list(chain(*which_correct)),
        target_new["str"],
        target_true["str"],
    )
    cutoffs = [0] + np.cumsum(list(map(len, prob_prompts))).tolist()
    rewrite_probs, paraphrase_probs = [
        probs[cutoffs[i - 1] : cutoffs[i]] for i in range(1, len(cutoffs))
    ]

    ret = {
        "eff": {
            "success": float(np.mean([row["target_true"] > row["target_new"] for row in rewrite_probs])) if rewrite_probs else 0.0,
        },
        "gen": {
            "success": float(np.mean([row["target_true"] > row["target_new"] for row in paraphrase_probs])) if paraphrase_probs else 0.0,
        },
    }

    if compute_accuracy:
        rewrite_acc = teacher_forced_token_match_accuracy(model, tok, rewrite_prompts, target_new["str"])
        paraphrase_acc = teacher_forced_token_match_accuracy(model, tok, paraphrase_prompts, target_new["str"])
        ret["eff"]["acc"] = float(np.mean(rewrite_acc)) if rewrite_acc else 0.0
        ret["gen"]["acc"] = float(np.mean(paraphrase_acc)) if paraphrase_acc else 0.0

    return ret


def compute_rewrite_quality_zsre(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    record: typing.Dict,
    snips: AttributeSnippets,
    vec: TfidfVectorizer,
    *,
    compute_accuracy: bool = True,
) -> typing.Dict:
    subject, target_new, target_true = (
        record["requested_rewrite"][x] for x in ["subject", "target_new", "target_true"]
    )
    rewrite_prompts = [record["requested_rewrite"]["prompt"].format(subject)]
    paraphrase_prompts = record["paraphrase_prompts"]
    prob_prompts = [rewrite_prompts, paraphrase_prompts]
    which_correct = [[0 for _ in prompts] for prompts in prob_prompts]
    probs, _targets_correct = test_batch_prediction(
        model,
        tok,
        [prompt for prompt_group in prob_prompts for prompt in prompt_group],
        [label for label_group in which_correct for label in label_group],
        target_new["str"],
        target_true["str"],
    )
    cutoffs = [0] + np.cumsum(list(map(len, prob_prompts))).tolist()
    rewrite_probs, paraphrase_probs = [
        probs[cutoffs[i - 1] : cutoffs[i]] for i in range(1, len(cutoffs))
    ]
    ret = {
        "eff": {
            "success": float(np.mean([row["target_true"] > row["target_new"] for row in rewrite_probs])) if rewrite_probs else 0.0,
        },
        "gen": {
            "success": float(np.mean([row["target_true"] > row["target_new"] for row in paraphrase_probs])) if paraphrase_probs else 0.0,
        },
    }
    if compute_accuracy:
        rewrite_acc = teacher_forced_token_match_accuracy(model, tok, rewrite_prompts, target_new["str"])
        paraphrase_acc = teacher_forced_token_match_accuracy(model, tok, paraphrase_prompts, target_new["str"])
        ret["eff"]["acc"] = float(np.mean(rewrite_acc)) if rewrite_acc else 0.0
        ret["gen"]["acc"] = float(np.mean(paraphrase_acc)) if paraphrase_acc else 0.0
    return ret


def compute_dkl(pre_log_probs: torch.Tensor, post_log_probs: torch.Tensor) -> torch.Tensor:
    pre = pre_log_probs.to(dtype=torch.float32)
    post = post_log_probs.to(dtype=torch.float32)
    pre_prob = pre.exp()
    return torch.sum(pre_prob * (pre - post), dim=-1)


def topk_overlap(pre_topk: torch.Tensor, post_topk: torch.Tensor, k: int) -> torch.Tensor:
    pre = pre_topk[:, :k]
    post = post_topk[:, :k]
    overlaps = []
    for row_pre, row_post in zip(pre, post):
        overlaps.append(len(set(row_pre.tolist()) & set(row_post.tolist())) / float(k))
    return torch.tensor(overlaps, device=pre_topk.device, dtype=torch.float32)


def collect_neighborhood_rows(dataset, case_ids: list[int]) -> list[dict]:
    by_case = {record["case_id"]: record for record in dataset}
    rows = []
    for case_id in case_ids:
        record = by_case[case_id]
        for prompt_idx, prompt in enumerate(record.get("neighborhood_prompts", [])):
            prompt_text = prompt["prompt"] if isinstance(prompt, dict) else prompt
            rows.append({"case_id": case_id, "prompt_idx": prompt_idx, "prompt": prompt_text})
    return rows


def last_token_log_probs(model, tok, prompts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tokens = tok(prompts, padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**tokens).logits
        last_idx = tokens["attention_mask"].sum(dim=1) - 1
        gathered = logits[torch.arange(logits.shape[0], device=device), last_idx]
        log_probs = torch.nn.functional.log_softmax(gathered.float(), dim=-1)
        top10 = torch.topk(log_probs, k=10, dim=-1).indices
    return log_probs, top10


def neighborhood_reference(model, tok, records, batch_size):
    rows = collect_neighborhood_rows(records, [r["case_id"] for r in records])
    device = next(model.parameters()).device
    reference = []
    for start in range(0, len(rows), batch_size):
        prompts = [r["prompt"] for r in rows[start : start + batch_size]]
        log_probs, top10 = last_token_log_probs(model, tok, prompts, device)
        reference.append((prompts, log_probs.to(torch.float16).cpu(), top10.cpu()))
    return reference


def evaluate_final(model, tok, records, dataset, reference):
    score = {"mcf": compute_rewrite_quality_counterfact, "zsre": compute_rewrite_quality_zsre}[dataset]
    cases = [
        score(model, tok, record, None, None, compute_accuracy=True)
        for record in sorted(records, key=lambda r: r["case_id"])
    ]
    metrics = {
        f"{group}_{metric}": float(np.mean([case[group][metric] for case in cases], dtype=float))
        for group in ("eff", "gen") for metric in ("success", "acc")
    }
    device = next(model.parameters()).device
    values = {"dkl": [], "top1": [], "top5": [], "top10": []}
    for prompts, pre_log, pre_top10 in reference:
        post_log, post_top10 = last_token_log_probs(model, tok, prompts, device)
        values["dkl"].extend(compute_dkl(pre_log.to(device=device, dtype=torch.float32), post_log).tolist())
        for k in (1, 5, 10):
            values[f"top{k}"].extend(topk_overlap(pre_top10.to(device), post_top10, k).tolist())
    for key, scores in values.items():
        metrics[f"locality_{key}"] = sum(scores) / len(scores)
    return metrics

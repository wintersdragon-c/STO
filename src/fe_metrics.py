"""FE official eight-metric evaluation for edited causal language models."""

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _official(fe_root):
    fe_root = Path(fe_root).resolve()
    if str(fe_root) not in sys.path:
        sys.path.append(str(fe_root))
    evaluation = importlib.import_module("evals.evaluation")
    counterfact = importlib.import_module("evals.counterfact")
    zsre = importlib.import_module("evals.zsre")
    locality = []
    for name in ("locality_exp_kl", "locality_exp_topk"):
        spec = importlib.util.spec_from_file_location(
            f"sto_fe_{name}", fe_root / "experiments" / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        locality.append(module)
    return evaluation.eval_one_edit, counterfact, zsre, *locality


def _config(data_name, neighborhood_logits):
    return SimpleNamespace(
        data=data_name,
        neighborhood_logits=neighborhood_logits,
        unlearning_ab=False,
        tf_props=False,
        inversion_tf=False,
        negetive_prompt_test=False,
        subject_output_relation_test1=False,
        subject_output_relation_test2=False,
        target_true_test=False,
        lbq_eval=False,
        lw_eval=False,
    )


def _clear_logits(counterfact, zsre):
    for module in (counterfact, zsre):
        module.target_true_logits.clear()
        module.target_new_logits.clear()


def _case_id(record):
    return record["case_id"] if "case_id" in record else record["id"]


def _module(data_name, counterfact, zsre):
    if "counterfact" in data_name:
        return counterfact
    if "zsre_mend_eval" in data_name:
        return zsre
    raise ValueError(f"Unsupported FE dataset: {data_name}")


def _first_rows(module):
    return [group[0].detach().cpu().clone() for group in module.target_true_logits]


def _progress(stage, index, total):
    if index % 100 == 0 or index == total:
        print(stage, index, total, flush=True)


def collect_reference(model, tok, records, data_name, fe_root):
    """Return ordered W0 neighborhood first-token logits on CPU.

    Records use the FE flat schema. Load the official editing host before calling
    this function so that its ``util`` package remains the editing dependency.
    """
    eval_one_edit, counterfact, zsre, _, _ = _official(fe_root)
    module = _module(data_name, counterfact, zsre)
    cfg = _config(data_name, True)
    tok.padding_side = "right"
    reference = []
    for index, record in enumerate(records, 1):
        _clear_logits(counterfact, zsre)
        eval_one_edit(cfg, model, tok, record)
        rows = _first_rows(module)
        expected_rows = len(record["neighborhood_prompts"]) if module is counterfact else 1
        assert len(rows) == expected_rows
        reference.append({"case_id": _case_id(record), "rows": rows})
        _clear_logits(counterfact, zsre)
        _progress("FE_REFERENCE", index, len(records))
    return reference


def evaluate_edited(model, tok, records, data_name, fe_root, reference, output_dir):
    """Save official per-record scores, neighborhood scores, and eight means."""
    eval_one_edit, counterfact, zsre, kl, topk = _official(fe_root)
    module = _module(data_name, counterfact, zsre)
    cfg = _config(data_name, False)
    neighborhood_cfg = _config(data_name, True)
    tok.padding_side = "right"
    assert len(reference) == len(records)
    total_rows = sum(len(item["rows"]) for item in reference)
    if module is counterfact:
        fields = (
            "rewrite_prompts_probs", "rewrite_prompts_correct",
            "paraphrase_prompts_probs", "paraphrase_prompts_correct",
        )
    else:
        fields = (
            "rewrite_prompts_correct", "rewrite_strict_correct",
            "paraphrase_prompts_correct", "paraphrase_strict_correct",
        )
    percase = []
    neighbors = []
    dkl_mean = 0
    overlap_counts = {1: 0, 5: 0, 10: 0}
    for index, (record, original) in enumerate(zip(records, reference), 1):
        case_id = _case_id(record)
        assert case_id == original["case_id"]
        _clear_logits(counterfact, zsre)
        metrics = eval_one_edit(cfg, model, tok, record)
        for field in fields:
            metrics[field]
        percase.append({"case_id": case_id, "post": metrics})
        _clear_logits(counterfact, zsre)
        eval_one_edit(neighborhood_cfg, model, tok, record)
        rows = _first_rows(module)
        assert len(rows) == len(original["rows"])
        for neighbor_index, (pre, post) in enumerate(zip(original["rows"], rows)):
            dkl = kl.kl_divergence_torch(pre, post, "cuda:0")
            dkl_mean += dkl / total_rows
            row = {
                "case_id": case_id,
                "neighborhood_index": neighbor_index,
                "locality_dkl": dkl,
            }
            for k in (1, 5, 10):
                count = topk.get_topk_overlap_count(pre, post, k)
                overlap_counts[k] += count
                row[f"locality_top{k}"] = (count / k).item()
            neighbors.append(row)
        _clear_logits(counterfact, zsre)
        _progress("FE_EDITED", index, len(records))
    names = ("eff_success", "eff_acc", "gen_success", "gen_acc")
    eight = {
        name: np.mean([item["post"][field] for item in percase]).item()
        for name, field in zip(names, fields)
    }
    eight["locality_dkl"] = dkl_mean
    for k in (1, 5, 10):
        eight[f"locality_top{k}"] = (overlap_counts[k] / (total_rows * k)).item()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in (
        ("percase_post.json", percase),
        ("neighborhood_metrics.json", neighbors),
        ("eight-metrics.json", eight),
    ):
        (output_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return eight

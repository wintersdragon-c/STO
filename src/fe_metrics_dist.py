"""FE official eight-metric evaluation with the records split over torch.distributed ranks.

Each rank takes one contiguous block of the records (sto.dist.shard_bounds). Rank 0 gathers
the per-record scores, the per-neighbor rows and the integer top-k overlap counts in record
order and aggregates them with the formulas of fe_metrics.evaluate_edited. Without an
initialized process group both entry points are the fe_metrics single-process path.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from fe_metrics import (
    _case_id, _clear_logits, _config, _first_rows, _module, _official, _progress,
    collect_reference, evaluate_edited,
)
from sto.dist import from_root, gather_cpu, is_dist, rank, recv_cpu, send_cpu, shard_bounds, world


def _gather_reference(reference):
    """The full ordered W0 reference on rank 0 (None on the other ranks) from every rank's block."""
    if not is_dist():
        return reference
    layout = gather_cpu([(item["case_id"], len(item["rows"])) for item in reference])
    if rank() != 0:
        send_cpu(torch.stack([row for item in reference for row in item["rows"]]), 0)
        return None
    sample = reference[0]["rows"][0]
    full = list(reference)
    for source in range(1, world()):
        block = torch.empty((sum(count for _, count in layout[source]), *sample.shape), dtype=sample.dtype)
        recv_cpu(block, source)
        offset = 0
        for case_id, count in layout[source]:
            full.append({"case_id": case_id, "rows": [block[offset + j].clone() for j in range(count)]})
            offset += count
    return full


def shard_reference(model, tok, records, data_name, fe_root, ref_file):
    """This rank's block of the ordered W0 reference, and whether ref_file supplied it.

    A cache hit loads ref_file (memory-mapped under dist) and keeps this rank's block. A miss
    collects the block on this rank; with ref_file set, rank 0 assembles the full reference and
    writes it atomically under the same name.
    """
    start, stop = shard_bounds(len(records))
    hit = from_root(lambda: ref_file is not None and ref_file.exists())
    if hit:
        reference = torch.load(ref_file, weights_only=True, mmap=is_dist())
        assert len(reference) == len(records)
        assert [item["case_id"] for item in reference] == [record["case_id"] for record in records]
        if is_dist():
            reference = [
                {"case_id": item["case_id"], "rows": [row.clone() for row in item["rows"]]}
                for item in reference[start:stop]
            ]
        return reference, True
    reference = collect_reference(model, tok, records[start:stop], data_name, fe_root)
    if ref_file is not None:
        full = _gather_reference(reference)
        if rank() == 0:
            ref_file.parent.mkdir(parents=True, exist_ok=True)
            partial = ref_file.with_name(f"{ref_file.name}.{os.getpid()}.tmp")
            torch.save(full, partial)
            os.replace(partial, ref_file)
    return reference, False


def evaluate_edited_dist(model, tok, records, data_name, fe_root, reference, output_dir):
    """fe_metrics.evaluate_edited over this rank's block of records, aggregated on rank 0.

    records is the full ordered list and reference this rank's block of the W0 reference (the
    full reference without dist). Rank 0 writes percase_post.json, neighborhood_metrics.json and
    eight-metrics.json in record order and returns the eight means; other ranks return None.
    """
    if not is_dist():
        return evaluate_edited(model, tok, records, data_name, fe_root, reference, output_dir)
    start, stop = shard_bounds(len(records))
    records = records[start:stop]
    eval_one_edit, counterfact, zsre, kl, topk = _official(fe_root)
    module = _module(data_name, counterfact, zsre)
    cfg = _config(data_name, False)
    neighborhood_cfg = _config(data_name, True)
    tok.padding_side = "right"
    assert len(reference) == len(records)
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
    percase, neighbors, counts = [], [], []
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
            row = {
                "case_id": case_id,
                "neighborhood_index": neighbor_index,
                "locality_dkl": kl.kl_divergence_torch(pre, post, "cuda:0"),
            }
            row_counts = {}
            for k in (1, 5, 10):
                count = topk.get_topk_overlap_count(pre, post, k)
                row_counts[k] = count.item()
                row[f"locality_top{k}"] = (count / k).item()
            neighbors.append(row)
            counts.append(row_counts)
        _clear_logits(counterfact, zsre)
        _progress("FE_EDITED", index, len(records))
    parts = gather_cpu((percase, neighbors, counts))
    if rank() != 0:
        return None
    percase = [item for part in parts for item in part[0]]
    neighbors = [row for part in parts for row in part[1]]
    counts = [row_counts for part in parts for row_counts in part[2]]
    # evaluate_edited's aggregation: total_rows is the number of reference rows, one per neighbor
    # row; D_KL accumulates dkl / total_rows in record order; top-k divides the summed integer
    # overlap counts (a CUDA int64 tensor there) by total_rows * k.
    total_rows = len(neighbors)
    names = ("eff_success", "eff_acc", "gen_success", "gen_acc")
    eight = {
        name: np.mean([item["post"][field] for item in percase]).item()
        for name, field in zip(names, fields)
    }
    dkl_mean = 0
    for row in neighbors:
        dkl_mean += row["locality_dkl"] / total_rows
    eight["locality_dkl"] = dkl_mean
    for k in (1, 5, 10):
        overlap = torch.tensor(sum(row_counts[k] for row_counts in counts), device="cuda:0")
        eight[f"locality_top{k}"] = (overlap / (total_rows * k)).item()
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

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
HOST = Path(os.environ.get("STO_ALPHAEDIT_ROOT", ROOT / "vendor/AlphaEdit")).resolve()


def bind_paths(output):
    paths = yaml.safe_load((HOST / "globals.yml").read_text())
    paths.update(
        DATA_DIR=str(Path(os.environ.get("STO_DATA_ROOT", ROOT / "data")).resolve()),
        STATS_DIR=str(Path(os.environ.get("STO_BASELINE_STATS", ROOT / "cache/baselines/stats")).resolve()),
        RESULTS_DIR=str(output),
        HPARAMS_DIR=str(ROOT / "configs/sequential"),
        KV_DIR=str(output / "z-cache"),
    )
    (output / "globals.yml").write_text(yaml.safe_dump(paths))
    os.chdir(output)
    sys.path[:0] = [str(HOST), str(ROOT / "src")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["mcf", "zsre"])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--edits-per-round", type=int, required=True)
    parser.add_argument("--locality-batch-size", type=int, required=True)
    parser.add_argument("--hparams", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.n <= 0 or args.edits_per_round <= 0 or args.n % args.edits_per_round:
        parser.error("Use a positive number of complete editing rounds")
    output = args.output.resolve()
    config = args.hparams.resolve()
    checkpoint = Path(os.environ.get("STO_MODEL_ROOT", ROOT / "models")).resolve() / "gpt2"
    output.mkdir(parents=True, exist_ok=False)
    bind_paths(output)

    from alphaedit_sequential import AlphaEditHyperParams
    from dsets import MultiCounterFactDataset, MENDQADataset
    from sequential.edit import apply_delta, edit
    from sequential.metrics import evaluate_final, neighborhood_reference
    from util.globals import DATA_DIR, STATS_DIR

    hparams = AlphaEditHyperParams.from_json(config)
    for layer in hparams.layers:
        module = hparams.rewrite_module_tmp.format(layer)
        name = f"{module}_{hparams.mom2_dtype}_mom2_{hparams.mom2_n_samples}.npz"
        stat = STATS_DIR / hparams.model_name / f"{hparams.mom2_dataset}_stats" / name
        if not stat.is_file():
            raise FileNotFoundError(f"Missing {stat}. Run python src/baselines/download_stats.py gpt2")

    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).cuda()
    model.config._name_or_path = hparams.model_name
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tok.pad_token = tok.eos_token
    loader = MultiCounterFactDataset if args.dataset == "mcf" else MENDQADataset
    records = loader(DATA_DIR, tok=tok, size=args.n)[:]
    if len(records) != args.n:
        raise ValueError(f"Expected {args.n} records, found {len(records)}")
    delta = edit(model, tok, records, hparams, args.edits_per_round)
    del model
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).cuda()
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tok.pad_token = tok.eos_token
    reference = neighborhood_reference(model, tok, records, args.locality_batch_size)
    apply_delta(model, delta)
    metrics = evaluate_final(model, tok, records, args.dataset, reference)
    (output / "eight-metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

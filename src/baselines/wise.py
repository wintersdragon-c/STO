import argparse
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fe_common import DATA, FE_STO, MODEL_ROOT, SHARED_DATA, load_model, setup, write_json
from fe_metrics import collect_reference, evaluate_edited


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['gpt2', 'gptj', 'qwen'])
    parser.add_argument('dataset', choices=DATA)
    parser.add_argument('--variant')
    parser.add_argument('--hparams', type=Path, required=True)
    parser.add_argument('--n', type=int, default=2000)
    parser.add_argument('--dtype', choices=['bfloat16'], default='bfloat16')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.variant and args.model != 'gpt2':
        parser.error('--variant applies only to GPT2-XL')

    setup()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    from load import load_data

    cfg = OmegaConf.merge(OmegaConf.load(FE_STO / 'configs/config.yaml'), OmegaConf.load(args.hparams))
    aligned_positions = False
    if args.model == 'gpt2':
        if not args.variant or args.variant not in cfg.variants:
            parser.error(f'Choose a GPT2-XL --variant from {list(cfg.variants)}')
        variant = cfg.variants[args.variant]
        aligned_positions = variant.aligned_positions
        cfg.llms.inner_params = variant.inner_params
        cfg.llms.merge_freq = variant.merge_freq
    if args.model == 'qwen':
        from algs.wise_qwen import apply_wise_to_model
        cfg.llms.update(cfg.edit_inputs[args.dataset])
    elif aligned_positions:
        from algs.wise_gpt2 import apply_wise_to_model
    else:
        from algs.wise import apply_wise_to_model
    cfg.data = DATA[args.dataset]
    cfg.data_dir = str(SHARED_DATA)
    cfg.cache_dir = cfg.results_dir = str(args.output.resolve())
    if not 1 <= args.n <= cfg.num_edits:
        parser.error(f'--n must be between 1 and {cfg.num_edits}')
    assert cfg.seed == 0 and cfg.model_dtype == args.dtype and cfg.edit_batch == 1
    assert cfg.algs.name == 'wise' and not cfg.llms.retrieve and not cfg.llms.replay
    assert cfg.optimizer == 'SGD' and cfg.weight_decay == 1e-5

    data = json.loads((SHARED_DATA / f'{cfg.data}.json').read_text())
    if len(data) < 2 * cfg.num_edits:
        raise ValueError('WISE requires the full FE dataset for unrelated prompts.')
    records = data[:args.n]
    requests = load_data(cfg)[:args.n]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'selected-records.json', records)

    tok = AutoTokenizer.from_pretrained(MODEL_ROOT / args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, score_tok = load_model(args.model, args.dtype)
    with torch.no_grad():
        reference = collect_reference(model, score_tok, records, cfg.data, FE_STO)
    editor = apply_wise_to_model(model, tok, requests, cfg)
    assert editor.get_adapter_layer().editing_total_cnt == len(records)
    with torch.no_grad():
        evaluate_edited(editor, score_tok, records, cfg.data, FE_STO, reference, args.output)


if __name__ == '__main__':
    main()

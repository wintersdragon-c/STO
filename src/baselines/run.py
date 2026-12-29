import argparse
import json
import os
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(os.environ.get('STO_ROOT', str(Path(__file__).resolve().parents[2]))).resolve()
ALPHAEDIT = Path(os.environ.get('STO_ALPHAEDIT_ROOT', str(ROOT / 'vendor/AlphaEdit'))).resolve()
FE = Path(os.environ.get('STO_FE_ROOT', str(ROOT / 'vendor/FE'))).resolve()
SOURCE = Path(__file__).resolve().parent
MODELS = {'gpt2': 'gpt2-xl', 'gptj': 'EleutherAI/gpt-j-6B', 'qwen': 'Qwen/Qwen2.5-7B-Instruct'}
DATA = {'mcf': 'multi_counterfact_20877', 'zsre': 'zsre_mend_eval_19086'}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2))


def bind_host(run_dir, host):
    config = yaml.safe_load((host / 'globals.yml').read_text())
    config.update(
        RESULTS_DIR=str(run_dir),
        DATA_DIR=os.environ.get('STO_DATA_ROOT', str(ROOT / 'data')),
        STATS_DIR=os.environ.get('STO_BASELINE_STATS', str(ROOT / 'cache/baselines/stats')),
        HPARAMS_DIR=os.environ.get('STO_BASELINE_HPARAMS', str(ROOT / 'configs/baselines')),
        KV_DIR=str(run_dir / 'z-cache'),
    )
    (run_dir / 'globals.yml').write_text(yaml.safe_dump(config))
    os.chdir(run_dir)
    sys.path.insert(0, str(host))
    sys.path.insert(1, str(SOURCE.parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('algorithm', choices=['MEMIT', 'OneLayer', 'EAMET'])
    parser.add_argument('dataset', choices=DATA)
    parser.add_argument('--n', type=int, default=2000)
    parser.add_argument('--output', required=True)
    parser.add_argument('--hparams', required=True, help='Baseline hyperparameter JSON.')
    parser.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32'])
    parser.add_argument('--require-all-layer-updates', action='store_true')
    args = parser.parse_args()
    eamet = args.algorithm == 'EAMET'
    one_layer = args.algorithm == 'OneLayer'
    if args.algorithm == 'MEMIT' and args.model == 'gptj':
        parser.error('For GPT-J, choose OneLayer or EAMET.')
    if one_layer and not (args.model == 'gptj' or (args.model == 'gpt2' and args.dataset == 'zsre')):
        parser.error('OneLayer supports GPT2-XL on zsRE and GPT-J on both datasets.')
    path = Path(args.hparams).resolve()
    run_dir = Path(args.output).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    host = ROOT / 'vendor/EAMET' if eamet else ALPHAEDIT
    bind_host(run_dir, host)
    assert (transformers.__version__, __import__('scipy').__version__) == ('4.51.3', '1.13.1')
    assert torch.cuda.device_count() == 1
    if eamet:
        if args.model == 'gptj':
            sys.path.insert(0, str(host / 'gptj_only'))
        from eamet import EAMETHyperParams, apply_eamet_to_model
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    identity = MODELS[args.model]
    if eamet:
        hparams = EAMETHyperParams.from_json(path)
    else:
        from memit.memit_hparams import MEMITHyperParams
        from memit.memit_main import apply_memit_to_model
        hparams = MEMITHyperParams.from_json(path)
    if one_layer and hparams.layers != [17 if args.model == 'gpt2' else 8]:
        parser.error('OneLayer edits only the final decisive layer.')
    if args.model == 'qwen' or eamet or one_layer:
        from util.globals import STATS_DIR
        stats_name = identity.replace('/', '_') if eamet else identity.split('/')[-1]
        directory = STATS_DIR / stats_name / 'wikipedia_stats'
        for layer in hparams.layers:
            module = hparams.rewrite_module_tmp.format(layer)
            stats = directory / f'{module}_{hparams.mom2_dtype}_mom2_{hparams.mom2_n_samples}.npz'
            if not stats.is_file():
                script = f'download_stats.py {args.model}' if eamet or one_layer else f'qwen_stats.py {layer}'
                if eamet and args.model == 'qwen':
                    script = 'qwen_eamet_stats.py'
                raise FileNotFoundError(f'Missing {stats}. Run src/baselines/{script} first.')
    from util import nethook
    from fe_metrics import collect_reference, evaluate_edited
    data_path = Path(os.environ.get('STO_DATA_ROOT', str(ROOT / 'data'))) / f'{DATA[args.dataset]}.json'
    records = json.loads(data_path.read_text())[:args.n]
    assert len(records) == args.n
    for index, record in enumerate(records):
        record['case_id'] = record.get('case_id', record.get('id', index))
    write_json(run_dir / 'selected-records.json', records)
    model_path = Path(os.environ.get('STO_MODEL_ROOT', str(ROOT / 'models'))) / args.model
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=getattr(torch, args.dtype), local_files_only=True).eval().cuda()
    model.config._name_or_path = identity
    protocol = {
        'model': identity, 'model_path': str(model_path), 'model_dtype': str(model.dtype),
        'algorithm': args.algorithm, 'dataset': DATA[args.dataset], 'seed': 0,
        'record_count': len(records), 'num_edits': len(records), 'joint_batches': 1,
        'hparams': asdict(hparams), 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
        'gpu': torch.cuda.get_device_name(0),
        'host_commit': subprocess.check_output(['git', '-C', str(host), 'rev-parse', 'HEAD'], text=True).strip(),
        'fe_commit': subprocess.check_output(['git', '-C', str(FE), 'rev-parse', 'HEAD'], text=True).strip(),
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'locality': 'FE official first-answer-token pre||post and top-k overlap',
        'solve': 'EAMET with CPU float64 inverse' if eamet else 'official GPU float64 MEMIT',
    }
    if eamet:
        assert model.config.model_type == ('qwen2' if args.model == 'qwen' else args.model)
        protocol.update(init_policy='normalized_target' if args.model == 'gpt2' else 'threshold100',
                        diagnostic_transpose=args.model == 'gpt2')
    write_json(run_dir / 'protocol.json', protocol)
    print('MODEL_LOADED', identity, model.dtype, 'N', len(records), flush=True)
    eval_context = torch.no_grad if eamet else nullcontext
    with eval_context():
        reference = collect_reference(model, tok, records, DATA[args.dataset], FE)
    requests = [
        {'case_id': item['case_id'], 'subject': item['subject'], 'prompt': item['prompt'],
         'target_new': {'str': item['target_new']}, 'target_true': {'str': item['target_true']}}
        for item in records
    ]
    names = [f'{hparams.rewrite_module_tmp.format(layer)}.weight' for layer in hparams.layers]
    original = {name: nethook.get_parameter(model, name).detach().cpu().float().clone() for name in names}
    started = time.time()
    if eamet:
        model, _ = apply_eamet_to_model(
            model, tok, requests, hparams, return_orig_weights=True,
            cache_template=str(run_dir / 'z-cache/lr{}_layer{}_case{}.npz'),
        )
        torch.cuda.synchronize()
    else:
        model, _ = apply_memit_to_model(
            model, tok, requests, hparams,
            cache_template=str(run_dir / 'z-cache/layer_{}_clamp_{}_case_{}.npz'),
        )
    edit_seconds = time.time() - started
    saved = {name: nethook.get_parameter(model, name).detach().cpu().float().clone() for name in names}
    changes = {name: torch.linalg.vector_norm(saved[name] - original[name]).item() for name in names}
    assert all(np.isfinite(value) for value in changes.values())
    assert any(value > 0 for value in changes.values())
    if args.require_all_layer_updates:
        assert all(value > 0 for value in changes.values())
    write_json(run_dir / 'edit-evidence.json', {'update_norm_cpu_fp32': changes, 'edit_seconds': edit_seconds, 'max_cuda_allocated_bytes': torch.cuda.max_memory_allocated()})
    del original, saved
    model.eval()
    print('EDIT_COMPLETE', args.algorithm, edit_seconds, changes, flush=True)
    with eval_context():
        metrics = evaluate_edited(model, tok, records, DATA[args.dataset], FE, reference, run_dir)
    assert len(metrics) == 8 and all(np.isfinite(value) for value in metrics.values())
    write_json(run_dir / 'completion.json', {'status': 'completed', 'record_count': len(records), 'edit_seconds': edit_seconds, 'max_cuda_allocated_bytes': torch.cuda.max_memory_allocated(), 'metrics': metrics})
    print('FE_EIGHT_COMPLETE', json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()

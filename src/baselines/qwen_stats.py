"""Collect Qwen FP32 mom2 with the AlphaEdit author's statistics function."""

import importlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
import torch
import transformers
from datasets import Dataset, DatasetDict, concatenate_datasets
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(os.environ.get('STO_ROOT', str(Path(__file__).resolve().parents[2]))).resolve()
HOST = Path(os.environ.get('STO_ALPHAEDIT_ROOT', str(ROOT / 'vendor/AlphaEdit'))).resolve()
STATS = Path(os.environ.get('STO_BASELINE_STATS', str(ROOT / 'cache/baselines/stats'))).resolve()
MODEL = Path(os.environ.get('STO_MODEL_ROOT', str(ROOT / 'models'))).resolve() / 'qwen'
READINESS = Path(os.environ.get('STO_WIKIPEDIA_READINESS', str(ROOT / 'data/wikipedia-readiness.json'))).resolve()
IDENTITY = 'Qwen/Qwen2.5-7B-Instruct'


def main():
    layer_to_collect = int(sys.argv[1])
    assert layer_to_collect in range(4, 9)
    assert (transformers.__version__, scipy.__version__) == ('4.51.3', '1.13.1')
    assert torch.cuda.device_count() == 1
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    STATS.mkdir(parents=True, exist_ok=True)
    os.chdir(HOST)
    sys.path.insert(0, str(HOST))
    stats = importlib.import_module('rome.layer_stats')
    from util.nethook import set_requires_grad

    readiness = json.loads(READINESS.read_text())
    train = concatenate_datasets([
        Dataset.from_file(item['filename']) for item in readiness['cache_files']
    ])
    assert readiness['config'] == '20220301.en'
    assert len(train) == readiness['rows'] == 6458670
    wikipedia = DatasetDict(train=train)

    def load_wikipedia(ds_name, config):
        assert (ds_name, config) == ('wikipedia', '20200501.en')
        return wikipedia

    stats.load_dataset = load_wikipedia
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.float32
    ).eval().cuda()
    model.config._name_or_path = IDENTITY
    set_requires_grad(False, model)
    protocol = {
        'source': 'https://github.com/jianghoucheng/AlphaEdit',
        'source_commit': subprocess.check_output(
            ['git', '-C', str(HOST), 'rev-parse', 'HEAD'], text=True
        ).strip(),
        'entry': 'rome.layer_stats.layer_stats',
        'model': IDENTITY,
        'model_path': str(MODEL),
        'model_dtype': str(model.dtype),
        'statistics_dtype': 'float32',
        'dataset': 'wikipedia',
        'dataset_config': readiness['config'],
        'dataset_readiness': str(READINESS),
        'dataset_cache_files': readiness['cache_files'],
        'sample_size': 100000,
        'random_sample': 1,
        'seed': 0,
        'num_workers': 0,
        'layers': [],
    }
    report = STATS / f'qwen-stats-L{layer_to_collect}-source.json'

    def save_protocol():
        report.write_text(json.dumps(protocol, indent=2) + '\n')

    official_tally = stats.tally

    def tally_without_workers(*args, **kwargs):
        kwargs['num_workers'] = 0
        return official_tally(*args, **kwargs)

    stats.tally = tally_without_workers
    save_protocol()
    for layer in [layer_to_collect]:
        module = f'model.layers.{layer}.mlp.down_proj'
        stat = stats.layer_stats(
            model, tok, module, STATS, 'wikipedia', ['mom2'],
            sample_size=100000, precision='float32',
        )
        path = STATS / IDENTITY.rsplit('/', 1)[-1] / 'wikipedia_stats' / (
            f'{module}_float32_mom2_100000.npz'
        )
        protocol['layers'].append({
            'layer': layer,
            'module': module,
            'path': str(path),
            'token_count': stat.mom2.count,
            'shape': list(stat.mom2.mom2.shape),
        })
        save_protocol()
        print('QWEN_STAT_DONE', layer, stat.mom2.count, tuple(stat.mom2.mom2.shape), flush=True)
        del stat
    print('QWEN_STATS_DONE', flush=True)


if __name__ == '__main__':
    main()

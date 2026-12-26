import argparse
import importlib
import json
import os
import random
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
FE_CACHE = Path(os.environ.get('STO_FE_CACHE', str(ROOT / 'cache/fe'))).resolve()
MODEL = Path(os.environ.get('STO_MODEL_ROOT', str(ROOT / 'models'))).resolve() / 'qwen'
READINESS = Path(os.environ.get('STO_WIKIPEDIA_READINESS', str(ROOT / 'data/wikipedia-readiness.json'))).resolve()
IDENTITY = 'Qwen/Qwen2.5-7B-Instruct'


def main():
    parser = argparse.ArgumentParser(description='Collect FP32 second moments for a Qwen2.5-7B-Instruct layer.')
    parser.add_argument('layer', type=int, choices=range(4, 9))
    layer = parser.parse_args().layer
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
    official_tally = stats.tally

    def tally_without_workers(*args, **kwargs):
        kwargs['num_workers'] = 0
        return official_tally(*args, **kwargs)

    stats.tally = tally_without_workers
    module = f'model.layers.{layer}.mlp.down_proj'
    stats.layer_stats(
        model, tok, module, STATS, 'wikipedia', ['mom2'],
        sample_size=100000, precision='float32',
    )
    source = STATS / IDENTITY.rsplit('/', 1)[-1] / 'wikipedia_stats' / f'{module}_float32_mom2_100000.npz'
    target = FE_CACHE / 'stats' / IDENTITY.replace('/', '-') / f'layer-{layer}.npz'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() != source.resolve(strict=True):
        target.symlink_to(source)


if __name__ == '__main__':
    main()

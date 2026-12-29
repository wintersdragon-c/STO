import importlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fe_common import ROOT, SHARED_DATA, load_model

    host = ROOT / 'vendor/EAMET'
    dest = Path(os.environ.get('STO_BASELINE_STATS', ROOT / 'cache/baselines/stats')).resolve()
    hp = json.loads((ROOT / 'configs/baselines/EAMET/qwen.json').read_text())
    corpus = Dataset.from_file(str(SHARED_DATA / 'wikipedia-20200501.en/wikipedia-train.arrow'))
    assert len(corpus) == 6078422 and set(corpus.column_names) == {'title', 'text'}
    os.chdir(host)
    sys.path.insert(0, str(host))
    stats = importlib.import_module('rome.layer_stats')

    def local_corpus(name, version):
        assert (name, version) == ('wikipedia', '20200501.en')
        return {'train': corpus}

    stats.load_dataset = local_corpus
    assert torch.cuda.device_count() == 1
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tok = load_model('qwen', 'bfloat16')
    for layer in hp['layers']:
        module = hp['rewrite_module_tmp'].format(layer)
        stats.layer_stats(
            model, tok, module, dest, hp['mom2_dataset'], ['mom2'],
            sample_size=hp['mom2_n_samples'], precision=hp['mom2_dtype'], download=False,
        )


if __name__ == '__main__':
    main()

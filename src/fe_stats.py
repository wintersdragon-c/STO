"""Collect mom2 with FE's own get_cov: wikipedia 20220301.en, bf16 model, float32 statistics.

    fe_stats.py {gpt2,gptj,qwen} --layers 13 14 --cache-dir DIR

Writes DIR/stats/<FE model name>/layer-<L>.npz, the path FE's memit_main reads.
"""

import argparse
import importlib
import json
import os
from pathlib import Path

from datasets import Dataset, DatasetDict, concatenate_datasets

import fe_common

READINESS = Path(os.environ.get('STO_WIKIPEDIA_READINESS', str(fe_common.SHARED_DATA / 'wikipedia-readiness.json'))).resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=fe_common.MODELS)
    parser.add_argument('--layers', type=int, nargs='+', required=True)
    parser.add_argument('--cache-dir', required=True)
    args = parser.parse_args()
    fe_common.setup(fe_root=fe_common.FE_STO)
    cfg, _ = fe_common.compose(args.model, dtype='bfloat16')
    cfg.cache_dir = str(Path(args.cache_dir).resolve())
    stats = importlib.import_module('locate_edit_utils.layer_stats')
    from util.nethook import set_requires_grad

    readiness = json.loads(READINESS.read_text())
    assert readiness['config'] == '20220301.en'
    train = concatenate_datasets([Dataset.from_file(item['filename']) for item in readiness['cache_files']])
    assert len(train) == readiness['rows']
    wikipedia = DatasetDict(train=train)

    def load_wikipedia(ds_name, config):
        assert (ds_name, config) == ('wikipedia', '20220301.en')
        return wikipedia

    stats.load_dataset = load_wikipedia
    official_tally = stats.tally

    def tally_without_workers(*a, **k):
        # CPFS has no unix sockets for DataLoader workers; workers do not change the samples
        return official_tally(*a, **{**k, 'num_workers': 0})

    stats.tally = tally_without_workers
    model, tok = fe_common.load_model(args.model, 'bfloat16')
    set_requires_grad(False, model)
    name = cfg.llms.name.replace('/', '-')
    for layer in args.layers:
        path = Path(f'{cfg.cache_dir}/stats/{name}/layer-{layer}.npz')
        assert not path.exists(), path
        path.parent.mkdir(parents=True, exist_ok=True)
        cov = stats.get_cov(cfg, model, tok, layer, cfg.llms.mom2_dataset, cfg.llms.mom2_n_samples, cfg.llms.mom2_dtype)
        assert path.exists() and cov.isfinite().all()
        print('FE_STAT_DONE', args.model, layer, tuple(cov.shape), cov.dtype, flush=True)
    print('FE_STATS_DONE', flush=True)


if __name__ == '__main__':
    main()

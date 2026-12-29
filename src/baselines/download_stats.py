import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


ROOT = Path(os.environ.get('STO_ROOT', str(Path(__file__).resolve().parents[2]))).resolve()


def download(item):
    source_model, local_model, module, layer, dimension = item
    name = f'{module.format(layer)}_float32_mom2_100000.npz'
    url = f'https://memit.baulab.info/data/stats/{source_model}/wikipedia_stats/{name}'
    path = Path(os.environ.get('STO_BASELINE_STATS', str(ROOT / 'cache/baselines/stats'))) / local_model / 'wikipedia_stats' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix('.npz.partial')
    if not path.exists():
        subprocess.run(['curl', '-fL', '--retry', '2', '--connect-timeout', '10', '--max-time', '1800', '--limit-rate', '32M', '-C', '-', '-o', str(partial), url], check=True)
        partial.rename(path)
    with np.load(path) as stat:
        matrix = stat['mom2.mom2']
        count = int(stat['mom2.count'])
        assert matrix.shape == (dimension, dimension) and count > 0
        assert np.isfinite(matrix).all()
    if local_model == 'EleutherAI_gpt-j-6B' and layer == 8:
        alias = path.parents[2] / 'gpt-j-6B' / 'wikipedia_stats' / name
        alias.parent.mkdir(parents=True, exist_ok=True)
        if not alias.exists():
            alias.hardlink_to(path)
    evidence = {'url': url, 'file': str(path), 'bytes': path.stat().st_size, 'shape': [dimension, dimension], 'count': count, 'asset': 'official precomputed MEMIT Wikipedia100K float32 second moment'}
    print('OFFICIAL_STAT_READY', json.dumps(evidence), flush=True)
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', nargs='?', choices=['gpt2', 'gptj'], default='gpt2')
    args = parser.parse_args()
    if args.model == 'gptj':
        tasks = [('EleutherAI_gpt-j-6B', 'EleutherAI_gpt-j-6B', 'transformer.h.{}.mlp.fc_out', layer, 16384)
                 for layer in range(3, 9)]
        manifest = 'official-assets-gptj.json'
    else:
        tasks = [('gpt2-xl', 'gpt2-xl', 'transformer.h.{}.mlp.c_proj', layer, 6400) for layer in range(13, 18)]
        manifest = 'official-assets.json'
    with ThreadPoolExecutor(max_workers=2) as pool:
        evidence = list(pool.map(download, tasks))
    (Path(os.environ.get('STO_BASELINE_STATS', str(ROOT / 'cache/baselines/stats'))) / manifest).write_text(json.dumps(evidence, indent=2))
    print('OFFICIAL_STATS_COMPLETE', flush=True)

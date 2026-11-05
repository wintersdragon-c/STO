"""Run one of the 18 table configurations; print the command unless --execute is set."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def command(job, output):
    args = [sys.executable, str(ROOT / job['entrypoint']), job['model']]
    if job['method'] != 'STO':
        args.append(job['method'])
    args.extend([job['dataset'], '--n', str(job['num_candidates']),
                 '--hparams', str(ROOT / job['hparams']), '--output', str(output)])
    if job['method'] == 'STO':
        args.extend(['--dtype', job['dtype']])
    elif job['require_all_layer_updates']:
        args.append('--require-all-layer-updates')
    return args


def main():
    jobs = json.loads((ROOT / 'configs/experiments.json').read_text())['experiments']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--job', choices=[job['id'] for job in jobs])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpu', default='0', help='One CUDA device index or UUID.')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.list:
        for job in jobs:
            print(job['id'])
        return
    if not args.job:
        parser.error('--job is required unless --list is used')
    if ',' in args.gpu:
        parser.error('--gpu must identify one device')
    job = next(item for item in jobs if item['id'] == args.job)
    output = (args.output or ROOT / 'outputs' / job['id']).resolve()
    cmd = command(job, output)
    print('CUDA_VISIBLE_DEVICES=' + shlex.quote(args.gpu) + ' ' + shlex.join(cmd), flush=True)
    if args.execute:
        if output.exists():
            parser.error(f'Choose a new output directory: {output} already exists')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, STO_GPUS=args.gpu)
        for key in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
            env.pop(key, None)
        subprocess.run(cmd, env=env, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()

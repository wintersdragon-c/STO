import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def scaling_jobs():
    config = json.loads((ROOT / 'configs/scaling.json').read_text())
    for figure, panel in config['figures'].items():
        for method, settings in config['methods'].items():
            for n in config['edit_counts']:
                yield {
                    'id': f'figure{figure}-{method.lower()}-{n}',
                    'model': config['model'], 'model_id': config['model_id'],
                    'dataset': panel['dataset'], 'method': method,
                    'dtype': config['dtype'], 'seed': config['seed'],
                    'num_candidates': n, 'edit_count': n, 'evaluation_count': n,
                    **settings,
                    'hparams': panel['sto_hparams'] if method == 'STO' else settings['hparams'],
                }


def alphaedit_config(job, datasets):
    cfg = json.loads((ROOT / job['hparams']).read_text())
    cfg['algs'] = cfg.pop('editors')['AlphaEdit']['algs']
    cfg.update(job['overrides'])
    cfg['cache_dir'] = str(Path(os.environ.get('STO_FE_CACHE', ROOT / 'cache/fe')).resolve())
    cfg.update(data=datasets[job['dataset']], model_dtype=job['dtype'], seed=job['seed'])
    for field in job['size_fields']:
        cfg[field] = job['edit_count']
    return cfg


def command(job, output, host_only=False):
    args = [sys.executable, str(ROOT / job['entrypoint']), job['model']]
    if job['method'] != 'STO':
        args.append(job['method'])
    args.extend([job['dataset'], '--n', str(job['num_candidates'])])
    if 'host' in job:
        args.extend(['--host', job['host']])
    if host_only:
        args.append('--host-only')
    else:
        args.extend(['--hparams', str(ROOT / job['hparams'])])
    args.extend(['--output', str(output), '--dtype', job['dtype']])
    if job.get('require_all_layer_updates'):
        args.append('--require-all-layer-updates')
    return args


def main():
    manifest = json.loads((ROOT / 'configs/experiments.json').read_text())
    jobs = manifest['experiments'] + list(scaling_jobs())
    parser = argparse.ArgumentParser(description='Preview configurations or run edits.')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--job', choices=[job['id'] for job in jobs])
    parser.add_argument('--host-only', action='store_true', help='Run the Table 3 baseline without STO.')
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
    if args.host_only and 'host' not in job:
        parser.error('--host-only requires a Table 3 job')
    name = job['id'].removesuffix('-sto') if args.host_only else job['id']
    output = (args.output or ROOT / 'outputs' / name).resolve()
    if job['method'] == 'AlphaEdit':
        if args.execute:
            parser.error('AlphaEdit uses the upstream FE entry point. Omit --execute to print its configuration.')
        print(json.dumps({'entrypoint': job['entrypoint'], 'cfg': alphaedit_config(job, manifest['datasets']),
                          'metrics_path': str(output / 'eight-metrics.json')}, indent=2))
        return
    cmd = command(job, output, args.host_only)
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

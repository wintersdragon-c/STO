import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def fe_baseline_jobs(manifest):
    baselines = manifest['fe_baselines']
    for model, settings in baselines['models'].items():
        cfg = json.loads((ROOT / settings['hparams']).read_text())
        for dataset in manifest['datasets']:
            for method in baselines['entrypoints']:
                yield {
                    'id': f'{model}-{dataset}-{method.lower()}',
                    'model': model, 'dataset': dataset, 'method': method,
                    'dtype': cfg['model_dtype'], 'num_candidates': cfg['num_edits'],
                    'entrypoint': 'src/run_sto.py', 'host': method.lower(), 'host_only': True,
                }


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


def sequential_jobs():
    config = json.loads((ROOT / 'configs/sequential.json').read_text())
    for dataset, hparams in config['sto_hparams'].items():
        name = f"{config['model']}-{dataset}-sequential-alphaedit"
        for method in ('AlphaEdit', 'STO'):
            yield {
                'id': name if method == 'AlphaEdit' else name + '-sto',
                'method': method, 'host': 'alphaedit', 'dataset': dataset,
                'hparams': config['alphaedit_hparams'] if method == 'AlphaEdit' else hparams,
                'entrypoint': 'src/sequential/run.py', 'sequential': config,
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
    if 'sequential' in job:
        config = job['sequential']
        hparams = config['alphaedit_hparams'] if host_only else job['hparams']
        return [sys.executable, str(ROOT / job['entrypoint']), job['dataset'],
                '--n', str(config['dataset_size_limit']), '--edits-per-round', str(config['num_edits']),
                '--locality-batch-size', str(config['locality_batch_size']),
                '--hparams', str(ROOT / hparams), '--output', str(output)]
    args = [sys.executable, str(ROOT / job['entrypoint']), job['model']]
    if job['method'] in ('MEMIT', 'OneLayer', 'EAMET'):
        args.append(job['method'])
    args.extend([job['dataset'], '--n', str(job['num_candidates'])])
    if 'wise_variant' in job:
        args.extend(['--variant', job['wise_variant']])
    if 'host' in job:
        args.extend(['--host', job['host']])
    if host_only or job.get('host_only'):
        args.append('--host-only')
    else:
        args.extend(['--hparams', str(ROOT / job['hparams'])])
    args.extend(['--output', str(output), '--dtype', job['dtype']])
    if job.get('require_all_layer_updates'):
        args.append('--require-all-layer-updates')
    return args


def main():
    manifest = json.loads((ROOT / 'configs/experiments.json').read_text())
    jobs = manifest['experiments'] + list(fe_baseline_jobs(manifest)) + list(scaling_jobs()) + list(sequential_jobs())
    parser = argparse.ArgumentParser(description='Preview configurations or run edits.')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--job', choices=[job['id'] for job in jobs])
    parser.add_argument('--host-only', action='store_true', help='Run a Table 3 or 7 host without STO.')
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
    if args.host_only and ('host' not in job or job['method'] != 'STO'):
        parser.error('--host-only requires a Table 3 or 7 job')
    name = job['id'].removesuffix('-sto') if args.host_only else job['id']
    output = (args.output or ROOT / 'outputs' / name).resolve()
    cmd = command(job, output, args.host_only)
    environment = dict(CUDA_VISIBLE_DEVICES=args.gpu, **job.get('sequential', {}).get('environment', {}))
    preview = ' '.join(f'{key}={shlex.quote(value)}' for key, value in environment.items()) + ' ' + shlex.join(cmd)
    if not args.execute and job['method'] == 'AlphaEdit' and 'size_fields' in job:
        print(json.dumps({'entrypoint': manifest['fe_baselines']['entrypoints']['AlphaEdit'],
                          'cfg': alphaedit_config(job, manifest['datasets']), 'command': preview,
                          'metrics_path': str(output / 'eight-metrics.json')}, indent=2))
        return
    print(preview, flush=True)
    if args.execute:
        if output.exists():
            parser.error(f'Choose a new output directory: {output} already exists')
        env = dict(os.environ, STO_GPUS=args.gpu, **environment)
        for key in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
            env.pop(key, None)
        subprocess.run(cmd, env=env, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()

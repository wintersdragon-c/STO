import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed
import transformers
from omegaconf import OmegaConf

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE))
import fe_common
from fe_common import DATA, write_json

DEFAULT_FE = fe_common.FE_STO
DEFAULT_CACHE = fe_common.FE_CACHE


def init_dist():
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world == 1:
        return 0, 1
    import datetime
    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
    rank = int(os.environ['RANK'])
    torch.distributed.init_process_group('gloo', init_method=f"tcp://127.0.0.1:{os.environ['MASTER_PORT']}",
                                         rank=rank, world_size=world, timeout=datetime.timedelta(hours=4))
    return rank, world


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=fe_common.MODELS)
    parser.add_argument('dataset', choices=DATA)
    parser.add_argument('--n', type=int, default=2000)
    parser.add_argument('--output', required=True)
    parser.add_argument('--hparams')
    parser.add_argument('--host', default='memit', choices=['memit', 'rect', 'prune', 'alphaedit'])
    parser.add_argument('--host-only', action='store_true')
    parser.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32', 'float64'])
    parser.add_argument('--fe-root', default=str(DEFAULT_FE))
    parser.add_argument('--cache-dir', default=str(DEFAULT_CACHE))
    parser.add_argument('--ref-cache')
    parser.add_argument('--case-ids')
    args = parser.parse_args()
    assert args.host_only != bool(args.hparams), 'STO runs need --hparams; --host-only runs take none'
    assert not args.host_only or args.host != 'memit', "FE's MEMIT editor reads a z cache; host-only covers rect/prune/alphaedit"
    rank, world = init_dist()
    assert not args.host_only or world == 1, 'FE editors run in one process'
    root = rank == 0
    run_dir = Path(args.output).resolve()
    if root:
        run_dir.mkdir(parents=True, exist_ok=False)
    if world > 1:
        torch.distributed.barrier()
    fe_common.setup(fe_root=args.fe_root)
    sys.path.remove(str(SOURCE))
    sys.path.insert(1, str(SOURCE))
    from sto import STOHyperParams, dist
    from sto.main_fe import apply_sto_fe_to_model
    from fe_metrics_dist import evaluate_edited_dist, shard_reference
    from util import nethook
    gpus = os.environ.get('STO_GPUS', os.environ['CUDA_VISIBLE_DEVICES']).split(',')
    assert len(gpus) == world and gpus[rank] == os.environ['CUDA_VISIBLE_DEVICES'], (gpus, rank)
    hparams_path = Path(args.hparams).resolve() if args.hparams else None
    hparams = STOHyperParams.from_json(hparams_path) if hparams_path else None
    assert hparams is None or hparams.solver_host == 'memit'
    records = fe_common.load_records(args.dataset, args.n, args.case_ids)
    cfg, overrides = fe_common.compose(args.model, editor=args.host, dtype=args.dtype, dataset=args.dataset,
                                       records=len(records), zs_dir=run_dir / 'unused-z')
    cfg.cache_dir = str(Path(args.cache_dir).resolve())
    if args.host != 'memit' and hparams is not None:
        assert hparams.L2 is None, 'host parameters stay at the FE editor values'
    name = cfg.llms.name.replace('/', '-')
    for layer in cfg.llms.layers:
        assert Path(f'{cfg.cache_dir}/stats/{name}/layer-{layer}.npz').exists(), f'missing covariance for layer {layer}'
    dist.assert_same((vars(args), records, asdict(hparams) if hparams else None), 'arguments, records and hparams')
    if world > 1:
        block = max(1, hparams.solver_batch_size)
        assert -(-len(records) // block) >= world, f'{len(records)} requests in blocks of {block} leave ranks without work'
    if root:
        write_json(run_dir / 'selected-records.json', records)
    ref_file = None
    if args.ref_cache:
        def cache_file():
            sha = hashlib.sha256((run_dir / 'selected-records.json').read_bytes()).hexdigest()
            suffix = '' if args.dtype == 'float32' else f'_{args.dtype}'
            return Path(args.ref_cache).resolve() / f'{args.model}_{args.dataset}_n{args.n}_{sha}{suffix}.pt'
        ref_file = dist.from_root(cache_file)
    model, tok = fe_common.load_model(args.model, args.dtype)
    if root:
        editor_name = 'MEMIT' if args.host == 'memit' else args.host
        protocol = {
            'model': cfg.llms.name, 'model_path': str(fe_common.MODEL_ROOT / args.model), 'model_dtype': str(model.dtype),
            'algorithm': f'FE {args.host} (algs/{args.host})' if args.host_only else f'STO on FE {editor_name} (sto/main_fe.py)',
            'dataset': DATA[args.dataset], 'seed': 0,
            'record_count': len(records), 'num_edits': len(records), 'joint_batches': 1,
            'hparams': asdict(hparams) if hparams else None, 'hparams_path': str(hparams_path) if hparams_path else None,
            'hparams_sha256': hashlib.sha256(hparams_path.read_bytes()).hexdigest() if hparams_path else None,
            'overrides': overrides, 'cfg': OmegaConf.to_container(cfg, resolve=True),
            'stats': f'{cfg.cache_dir}/stats/{name}', 'fe_root': str(fe_common.FE_ROOT), 'fe_commit': fe_common.fe_commit(),
            'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'gpu': torch.cuda.get_device_name(0),
            'torch': torch.__version__, 'transformers': transformers.__version__,
            'locality': 'FE official first-answer-token pre||post and top-k overlap',
            'solve': (f'FE {args.host} editor as released' if args.host_only else
                      'FE MEMIT GPU float64' if args.host == 'memit' else f'FE {args.host} closed-form step, GPU float32')
                     + ('' if args.host_only else ', STO residual per layer written before the next layer'),
            'ref_cache': str(ref_file) if ref_file else None, 'world_size': world, 'sto_gpus': gpus,
            'case_ids': args.case_ids,
        }
        if args.host != 'memit':
            protocol.update(host=args.host, host_only=args.host_only)
        write_json(run_dir / 'protocol.json', protocol)
    print('MODEL_LOADED', cfg.llms.name, model.dtype, 'N', len(records), 'rank', rank, 'of', world, flush=True)
    reference, ref_cache_hit = shard_reference(model, tok, records, DATA[args.dataset], fe_common.FE_ROOT, ref_file)
    if ref_file is not None and root:
        protocol.update(ref_cache_hit=ref_cache_hit)
        write_json(run_dir / 'protocol.json', protocol)
    requests = [
        {'case_id': item['case_id'], 'subject': item['subject'], 'prompt': item['prompt'],
         'target_new': {'str': item['target_new']}, 'target_true': {'str': item['target_true']}}
        for item in records
    ]
    names = [f'{cfg.llms.rewrite_module_tmp.format(layer)}.weight' for layer in cfg.llms.layers]
    original = {n: nethook.get_parameter(model, n).detach().cpu().float().clone() for n in names}
    started = time.time()
    if args.host_only:
        import importlib
        from algs.memit.memit_main import set_random_seed
        set_random_seed(0)
        editor = importlib.import_module(f'algs.{args.host}')
        model = getattr(editor, f'apply_{args.host}_to_model')(model, tok, records, cfg)
    else:
        model = apply_sto_fe_to_model(model, tok, requests, hparams, cfg, run_dir=run_dir, host=args.host)
    edit_seconds = time.time() - started
    changes = {n: torch.linalg.vector_norm(nethook.get_parameter(model, n).detach().cpu().float() - original[n]).item()
               for n in names}
    assert all(np.isfinite(value) for value in changes.values()) and any(value > 0 for value in changes.values())
    dist.assert_same(changes, 'edited weights')
    del original
    if root:
        write_json(run_dir / 'edit-evidence.json', {'update_norm_cpu_fp32': changes, 'edit_seconds': edit_seconds,
                                                    'max_cuda_allocated_bytes': torch.cuda.max_memory_allocated()})
    model.eval()
    label = 'STO-FE' if args.host == 'memit' else f'STO-FE-{args.host}'
    print('EDIT_COMPLETE', f'FE-{args.host}' if args.host_only else label, edit_seconds, changes, flush=True)
    metrics = evaluate_edited_dist(model, tok, records, DATA[args.dataset], fe_common.FE_ROOT, reference, run_dir)
    if root:
        assert len(metrics) == 8 and all(np.isfinite(value) for value in metrics.values())
        write_json(run_dir / 'completion.json', {'status': 'completed', 'record_count': len(records), 'edit_seconds': edit_seconds,
                                                 'max_cuda_allocated_bytes': torch.cuda.max_memory_allocated(), 'metrics': metrics})
        print('FE_EIGHT_COMPLETE', json.dumps(metrics), flush=True)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

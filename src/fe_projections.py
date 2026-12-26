import argparse
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig

import fe_common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=fe_common.MODELS)
    parser.add_argument('--fe-root', default=str(fe_common.FE_STO))
    parser.add_argument('--cache-dir', default=str(fe_common.FE_CACHE))
    args = parser.parse_args()
    fe_common.setup(fe_root=args.fe_root)
    cfg, _ = fe_common.compose(args.model, editor='alphaedit')
    cfg.cache_dir = str(Path(args.cache_dir).resolve())
    editor = importlib.import_module('algs.alphaedit.2-alphaedit_main')
    model = SimpleNamespace(config=AutoConfig.from_pretrained(fe_common.MODEL_ROOT / args.model, local_files_only=True))
    name = cfg.llms.name.replace('/', '-')
    print('FE_P', name, 'threshold', cfg.algs.nullspace_threshold, 'commit', fe_common.fe_commit(), flush=True)
    for layer in cfg.llms.layers:
        assert Path(f'{cfg.cache_dir}/stats/{name}/layer-{layer}.npz').exists(), f'missing covariance for layer {layer}'
        path = Path(f'{cfg.cache_dir}/null_space_project/{name}/layer-{layer}.pt')
        if path.exists():
            print('PROJECT_EXISTS', layer, path, flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        project = editor.get_project(model, None, layer, cfg)
        partial = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        torch.save(project.cpu(), partial)
        os.replace(partial, path)
        print('PROJECT_READY', layer, 'rank', round(project.trace().item()), path, flush=True)


if __name__ == '__main__':
    main()

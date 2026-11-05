"""Shared setup for STO: FE code path, Hydra config,
records, model and tokenizer. FE processes import FE modules only, never sto.* or the AlphaEdit host."""

import hashlib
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
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(os.environ.get('STO_ROOT', str(Path(__file__).resolve().parents[1]))).resolve()
TUNE = ROOT / 'tune'
FE_STO = Path(os.environ.get('STO_FE_ROOT', str(ROOT / 'vendor/FE'))).resolve()
FE_CACHE = Path(os.environ.get('STO_FE_CACHE', str(ROOT / 'cache/fe'))).resolve()
FE_Z = TUNE / 'fe-z'
SHARED_DATA = Path(os.environ.get('STO_DATA_ROOT', str(ROOT / 'data'))).resolve()
MODEL_ROOT = Path(os.environ.get('STO_MODEL_ROOT', str(ROOT / 'models'))).resolve()
# short name -> (FE llms.name, FE llms yaml)
MODELS = {
    'gpt2': ('gpt2-xl', 'gpt2-xl'),
    'gptj': ('EleutherAI/gpt-j-6B', 'gpt-j-6b'),
    'qwen': ('Qwen/Qwen2.5-7B-Instruct', 'qwen2.5-7b'),
}
DATA = {'mcf': 'multi_counterfact_20877', 'zsre': 'zsre_mend_eval_19086'}
FE_ROOT = None


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2))


def setup(fe_root=FE_STO, dtype='float32'):
    """Put the FE copy first on sys.path and fix versions, seeds, TF32 and the default dtype."""
    global FE_ROOT
    FE_ROOT = Path(fe_root)
    sys.path.insert(0, str(FE_ROOT))
    assert (transformers.__version__, scipy.__version__) == ('4.51.3', '1.13.1')
    assert torch.cuda.device_count() == 1
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # FE's compute_z allocates delta with the default dtype.
    torch.set_default_dtype(getattr(torch, dtype))
    # FE-memit prints "z error" as a tensor (4 decimals by default); compute_z's "Delta norm" is a full float.
    torch.set_printoptions(precision=10)


def fe_commit(root=None):
    return subprocess.check_output(['git', '-C', str(root or FE_ROOT), 'rev-parse', 'HEAD'], text=True).strip()


def compose(model, editor='memit', dtype='float32', dataset=None, records=None, zs_dir=None, upstream=None):
    """FE config from FE's own configs/ (Hydra compose) with the fixed protocol overrides.

    upstream maps llms keys to values; sto_l1_lambda is the only key FE's yaml lacks, so it alone
    is added with '+' and a misspelled key fails the compose."""
    from hydra import compose as hydra_compose, initialize_config_dir

    overrides = [f'llms={MODELS[model][1]}', f'llms.name={MODELS[model][0]}', f'algs={editor}', f'model_dtype={dtype}', 'seed=0', 'gpu=0',
                 f'data_dir={SHARED_DATA}', f'cache_dir={FE_CACHE}', 'z_method=firstforward']
    if dataset:
        overrides += [f'data={DATA[dataset]}', f'num_edits={records}', f'bs={records}',
                      f'num_z_samples={records}', f'zs_cache_dir={zs_dir}']
    overrides += [f"{'+' if key == 'sto_l1_lambda' else ''}llms.{key}={value}" for key, value in (upstream or {}).items()]
    with initialize_config_dir(config_dir=str(FE_ROOT / 'configs'), version_base=None):
        return hydra_compose('config', overrides=overrides), overrides


def load_records(dataset, n, case_ids=None):
    """The first n FE records with case_id added, optionally the ordered subset of a manifest."""
    records = json.loads((SHARED_DATA / f'{DATA[dataset]}.json').read_text())[:n]
    assert len(records) == n
    for index, record in enumerate(records):
        record['case_id'] = record.get('case_id', record.get('id', index))
    if case_ids:
        keep = json.loads(Path(case_ids).read_text())
        records = [record for record in records if record['case_id'] in set(keep)]
        assert [record['case_id'] for record in records] == keep, 'manifest must be an ordered subset of the first n records'
    return records


def ref_cache_file(ref_cache, model, dataset, n, selected):
    """W0 reference cache name for the selected-records.json at path selected."""
    records_sha256 = hashlib.sha256(Path(selected).read_bytes()).hexdigest()
    return Path(ref_cache) / f'{model}_{dataset}_n{n}_{records_sha256}.pt'


def load_model(model, dtype='float32'):
    path = MODEL_ROOT / model
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    net = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dtype), local_files_only=True).eval().cuda()
    net.config._name_or_path = MODELS[model][0]
    return net, tok

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'AlphaEdit': ('https://github.com/jianghoucheng/AlphaEdit.git',
                  'b84624f44dfe8fc6cd9e41df916c44124a0c46dc'),
    'FE': ('https://github.com/jugechengzi/FE.git',
           '4de0dbaa7810ee3416eae5039f52395103db8c0f'),
    'EAMET': ('https://github.com/ybdai7/EAMET-massive-editing.git',
              '849b858083cb2e4542919ddb994a49bbd7ecadba'),
}


def main():
    vendor = ROOT / 'vendor'
    vendor.mkdir(exist_ok=True)
    for name, (url, commit) in SOURCES.items():
        dest = vendor / name
        if not dest.exists():
            subprocess.run(['git', 'clone', '--no-checkout', url, str(dest)], check=True)
            subprocess.run(['git', '-C', str(dest), 'checkout', '--detach', commit], check=True)
        actual = subprocess.check_output(['git', '-C', str(dest), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != commit:
            raise RuntimeError(f'{name}: expected {commit}, found {actual}; existing files retained')
    alphaedit = vendor / 'AlphaEdit'
    sequential = alphaedit / 'alphaedit_sequential'
    if not sequential.exists():
        shutil.copytree(alphaedit / 'AlphaEdit', sequential, ignore=shutil.ignore_patterns('__pycache__'))
    fe = vendor / 'FE'
    for model in ('qwen', 'gpt2'):
        wise = fe / f'algs/wise_{model}'
        if not wise.exists():
            shutil.copytree(fe / 'algs/wise', wise, ignore=shutil.ignore_patterns('__pycache__'))
    eamet = vendor / 'EAMET'
    gptj_util = eamet / 'gptj_only/util'
    if not gptj_util.exists():
        shutil.copytree(eamet / 'util', gptj_util, ignore=shutil.ignore_patterns('__pycache__'))
    for repo, name in ((alphaedit, 'alphaedit_sequential.patch'),
                       (fe, 'fe_optional_import.patch'), (fe, 'wise_qwen.patch'), (fe, 'wise_gpt2.patch'),
                       (eamet, 'eamet_gpt2.patch'), (eamet, 'eamet_gptj.patch')):
        apply = ['git', '-C', str(repo), 'apply', '--unidiff-zero']
        patch = ROOT / 'src/patches' / name
        check = subprocess.run([*apply, '--reverse', '--check', str(patch)], capture_output=True)
        if check.returncode:
            subprocess.run([*apply, '--check', str(patch)], check=True)
            subprocess.run([*apply, str(patch)], check=True)
    data = ROOT / 'data'
    data.mkdir(exist_ok=True)
    hashes = {}
    for name in ('multi_counterfact_20877.json', 'zsre_mend_eval_19086.json'):
        source, dest = fe / 'data' / name, data / name
        if dest.exists() and dest.read_bytes() != source.read_bytes():
            raise RuntimeError(f'Existing dataset differs from pinned source: {dest}')
        if not dest.exists():
            shutil.copyfile(source, dest)
        hashes[name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (data / 'source-hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print('Pinned sources and MCF/zsRE data are ready.')


if __name__ == '__main__':
    main()

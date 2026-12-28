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
    fe = vendor / 'FE'
    wise = fe / 'algs/wise_qwen'
    if not wise.exists():
        shutil.copytree(fe / 'algs/wise', wise, ignore=shutil.ignore_patterns('__pycache__'))
    apply = ['git', '-C', str(fe), 'apply', '--unidiff-zero']
    for name in ('fe_optional_import.patch', 'wise_qwen.patch'):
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

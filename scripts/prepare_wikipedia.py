"""Prepare the Wikipedia 20220301.en corpus used by covariance collection."""
import json
import os
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]


def main():
    target = Path(os.environ.get('STO_WIKIPEDIA_READINESS', ROOT / 'data/wikipedia-readiness.json'))
    if target.exists():
        raise FileExistsError(f'Readiness file already exists: {target}')
    dataset = load_dataset('wikipedia', '20220301.en', split='train', trust_remote_code=True)
    assert len(dataset) == 6458670
    assert dataset.cache_files
    for item in dataset.cache_files:
        assert Path(item['filename']).is_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({'config': '20220301.en', 'rows': len(dataset),
                                  'cache_files': dataset.cache_files}, indent=2) + '\n')
    print('Wikipedia readiness written:', target)


if __name__ == '__main__':
    main()

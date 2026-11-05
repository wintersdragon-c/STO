# Sparse Target Optimization (STO)

Code for **Capacity Allocation at the Source: Sparse Target Optimization for LLM Knowledge Editing**.

STO promotes sparsity during target construction to improve knowledge editing. This repository provides GPU code and configurations for GPT2-XL, Qwen2.5-7B-Instruct, and GPT-J in Tables 1, 2, and 4. The original experiments ran on Ascend 910B-64G NPUs; GPU experiments further support STO's effectiveness and overall advantages.

## Files

- `src/`: STO, baseline runners, evaluation, and the FE compatibility patch.
- `configs/`: model and dataset configurations.
- `scripts/`: dependency setup and experiment launcher.

## Run

Each configuration uses one batch of 2,000 edits on MCF or zsRE.

```bash
python scripts/run.py --list
python scripts/run.py --job gpt2-mcf-sto --gpu 0 --execute
```

## Sources

The MEMIT and AlphaEdit baselines are based on official code and configurations from [MEMIT](https://github.com/kmeng01/memit), [AlphaEdit](https://github.com/jianghoucheng/AlphaEdit), and [EasyEdit](https://github.com/zjunlp/EasyEdit). We use the official eight-metric evaluation from [FE](https://github.com/jugechengzi/FE).

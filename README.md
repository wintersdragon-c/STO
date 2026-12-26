# Sparse Target Optimization (STO)

## Table 1 · GPT2-XL

- [`configs/experiments.json`](configs/experiments.json) sets the model precision (BF16) for MCF and zsRE. [`configs/sto/`](configs/sto/) holds the solver settings.
- [`configs/baselines/`](configs/baselines/) contains the [MEMIT](configs/baselines/MEMIT/gpt2.json) and [FE](configs/baselines/FE/gpt2.json) hyperparameters.
- [`scripts/`](scripts/) sets up dependencies and data. [`run.py`](scripts/run.py) launches STO and MEMIT.
- [`src/`](src/) contains STO, the MEMIT runner, covariance utilities and FE evaluation.

## Baseline sources

- [MEMIT](https://github.com/kmeng01/memit) uses the [implementation](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/memit/memit_main.py#L24) and [GPT2-XL settings](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/hparams/MEMIT/gpt2-xl.json) distributed by the AlphaEdit authors.
- [AlphaEdit](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/alphaedit/alphaedit_main.py#L41), [PRUNE](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/prune/prune_main.py#L133) and [RECT](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/rect/rect_main.py#L58) use the [FE](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f) editors, [GPT2-XL settings](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/gpt2-xl.yaml#L44-L88) and [method configurations](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/algs).

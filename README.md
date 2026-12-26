# Sparse Target Optimization (STO)

## Tables 1 and 2, Figures 2 and 5

- [`configs/experiments.json`](configs/experiments.json) lists the MCF and zsRE runs and sets the model precision to BF16 for GPT2-XL and Qwen2.5-7B-Instruct.
- [`configs/scaling.json`](configs/scaling.json) covers Figure 2 (zsRE, Table 1 settings) and Figure 5 (MCF, STO with early stopping). [`plot_scaling.py`](scripts/plot_scaling.py) reads `outputs/<job-id>/eight-metrics.json` for each run.
- [`configs/sto/`](configs/sto/) holds the solver settings. [`configs/baselines/`](configs/baselines/) holds the [MEMIT](configs/baselines/MEMIT/) and [FE](configs/baselines/FE/) hyperparameters.
- [`scripts/`](scripts/) prepares dependencies and data. [`run.py`](scripts/run.py) lists job IDs (`--list`), launches STO and MEMIT, and prints the FE configuration for AlphaEdit.
- [`src/`](src/) contains STO, the MEMIT runner, [Qwen covariance collection](src/baselines/qwen_stats.py) and FE evaluation.

## Baseline sources

- [MEMIT](https://github.com/kmeng01/memit) uses the [AlphaEdit authors’ implementation](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/memit/memit_main.py#L24) and their [GPT2-XL configuration](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/hparams/MEMIT/gpt2-xl.json). For Qwen2.5-7B-Instruct , we use [EasyEdit’s Qwen2.5-7B hyperparameters](https://github.com/zjunlp/EasyEdit/blob/5bb37e7ae545c4f3409e6f009fb7f2858954f170/hparams/MEMIT/qwen2.5-7b.yaml#L5-L24).
- [AlphaEdit](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/alphaedit/alphaedit_main.py#L41), [PRUNE](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/prune/prune_main.py#L133) and [RECT](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/rect/rect_main.py#L58) use [FE](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f) implementations with the corresponding [method configurations](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/algs) and model settings for [GPT2-XL](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/gpt2-xl.yaml#L44-L88) and [Qwen2.5-7B-Instruct](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/qwen2.5-7b.yaml#L39-L74).

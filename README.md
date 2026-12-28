# Sparse Target Optimization (STO)

See the [reproduction guide](REPRODUCING.md) for model paths, data selection, cache preparation, hardware and asset sources.

## Tables 1–3 and 5–9, Figures 2 and 5

- [`configs/experiments.json`](configs/experiments.json) lists the MCF and zsRE runs and sets the model precision to BF16 for GPT2-XL, Qwen2.5-7B-Instruct and GPT-J-6B. Table 5 uses the first 2,000 records of each dataset for both editing and evaluation.
- [`configs/scaling.json`](configs/scaling.json) covers Figure 2 (zsRE, Table 1 settings) and Figure 5 (MCF, STO with early stopping). Table 6 reports the 10,000-edit results from both figures. [`plot_scaling.py`](scripts/plot_scaling.py) reads `outputs/<job-id>/eight-metrics.json` for each run.
- [`configs/sto/`](configs/sto/) holds the solver settings. [`configs/baselines/`](configs/baselines/) holds the [MEMIT](configs/baselines/MEMIT/) and [FE](configs/baselines/FE/) hyperparameters.
- Table 8 lists `layers`, `solver_l1_layer_scales` and base λ₁ (`solver_l1_lambda`) from the STO configurations for Tables 1, 2 and 5. The paper reports λ₁ in units of 10⁻⁴.
- Table 9 varies only base λ₁. Use `gpt2-mcf-sto` (2e-4) and `qwen-zsre-sto` (1e-4) for the two main results. The five additional jobs start with `table9-`, e.g. `python scripts/run.py --job table9-gpt2-mcf-1.5e-4 --execute`.
- [`scripts/`](scripts/) prepares dependencies and data. [`run.py`](scripts/run.py) lists jobs (`--list`), previews commands (`--job ID`) and launches edits (`--job ID --execute`). Examples include `qwen-mcf-prune`, `gptj-zsre-rect` and `figure2-alphaedit-10000`.
- For Tables 3 and 7, the job's `dtype` and `host` set the model precision and [FE solver](configs/baselines/FE/). Use `--host-only` for the corresponding Table 1 or 2 baseline. PRUNE and RECT use μ = 15,000. [`python src/fe_projections.py MODEL`](src/fe_projections.py) prepares AlphaEdit projections for `gpt2`, `qwen` or `gptj` from the FE covariance cache.
- [`src/`](src/) contains STO, the MEMIT runner, [Qwen covariance collection](src/baselines/qwen_stats.py) and FE evaluation.

## Baseline sources

- [WISE-Merge](configs/baselines/FE/gptj_wise.json) in Table 5 uses [FE’s GPT-J hyperparameters](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/gpt-j-6b.yaml#L1-L33).
- [MEMIT](https://github.com/kmeng01/memit) uses the [AlphaEdit authors’ implementation](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/memit/memit_main.py#L24) and their [GPT2-XL configuration](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/hparams/MEMIT/gpt2-xl.json). For Qwen2.5-7B-Instruct , we use [EasyEdit’s Qwen2.5-7B hyperparameters](https://github.com/zjunlp/EasyEdit/blob/5bb37e7ae545c4f3409e6f009fb7f2858954f170/hparams/MEMIT/qwen2.5-7b.yaml#L5-L24).
- [AlphaEdit](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/alphaedit/alphaedit_main.py#L41), [PRUNE](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/prune/prune_main.py#L133) and [RECT](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/rect/rect_main.py#L58) use [FE](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f) implementations with the corresponding [method configurations](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/algs) and model settings for [GPT2-XL](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/gpt2-xl.yaml#L44-L88), [Qwen2.5-7B-Instruct](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/qwen2.5-7b.yaml#L39-L74) and [GPT-J-6B](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/gpt-j-6b.yaml#L44-L80).

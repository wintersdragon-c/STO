# Sparse Target Optimization (STO)

Code for **Capacity Allocation at the Source: Sparse Target Optimization for LLM Knowledge Editing**.

STO promotes sparsity during target construction to improve knowledge editing. This repository provides GPU code and configurations for GPT2-XL, Qwen2.5-7B-Instruct, and GPT-J in Tables 1, 2, and 4. The original experiments ran on Ascend 910B-64G NPUs.

## Files

- `src/`: STO, baseline runners, evaluation, and the FE compatibility patch.
- `configs/`: model and dataset configurations.
- `scripts/`: dependency setup and experiment launcher.

## Run

Each configuration uses one batch of 2,000 edits on MCF or zsRE. For Table 1, the [launcher](scripts/run.py) runs STO in BF16. Its GPT2-XL MEMIT and AlphaEdit jobs run separate FP32 comparisons. The [BF16 baseline entry points](#baseline-implementations-and-hyperparameters) below are upstream Python functions, separate from those launcher jobs.

```bash
python scripts/run.py --list
python scripts/run.py --job gpt2-mcf-sto --gpu 0 --execute
```

## Table 1 · GPT2-XL

We use the first 2,000 records from each FE dataset (`multi_counterfact_20877` and `zsre_mend_eval_19086`), seed 0, one joint edit and the [eight FE metrics](src/fe_metrics.py). All five methods use BF16 model weights and edit the MLP output projections at layers 13–17. The covariance weight μ is `mom2_update_weight` (λ in the closed-form solution).

### STO

| Dataset and full settings | Base λ₁ | μ | Solver batch size |
| --- | ---: | ---: | ---: |
| [MCF](configs/sto/gpt2_mcf.json) | 0.0002 | 5,000 | 16 |
| [zsRE](configs/sto/gpt2_zsre.json) | 0.0003 | 20,000 | 8 |

The layer multipliers for λ₁ are 2.0, 1.6, 1.3, 1.1 and 1.0 in order. The solver uses a limit of 20 iterations per layer, learning rate 0.5 and a loss threshold of 0.05. Its batch size controls target optimization within the joint edit. The [job manifest](configs/experiments.json) passes `--dtype bfloat16` to the [model loader](src/run_sto.py#L104). The `model_dtype` field in the STO JSON files does not control loading.

### Baseline implementations and hyperparameters

We use the [MEMIT](https://github.com/kmeng01/memit) implementation distributed by the AlphaEdit authors. For AlphaEdit, PRUNE and RECT, we use the baseline editors and configurations released by the [FE authors](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f). Each editor computes targets at the last edited layer. These runs use neither forward replay nor the STO penalty.

| Baseline | Editor entry point | Full configuration | Max iterations | Update settings |
| --- | --- | --- | ---: | --- |
| MEMIT | [`apply_memit_to_model`](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/memit/memit_main.py#L24) | [Author JSON](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/hparams/MEMIT/gpt2-xl.json) · [Local JSON](configs/baselines/MEMIT/gpt2.json) | 20 | μ = 20,000 |
| AlphaEdit | [`apply_alphaedit_to_model`](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/alphaedit/alphaedit_main.py#L41) | [FE YAML](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/algs/alphaedit.yaml) | 35 | `nullspace_threshold=0.02`, `L2=10`. The projected solve does not use μ. |
| PRUNE | [`apply_prune_to_model`](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/prune/prune_main.py#L133) | [FE YAML](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/algs/prune.yaml) | 35 | μ = 15,000, `L2=0`, [`reduce_type=log` (natural log)](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/prune/prune_main.py#L59-L72) |
| RECT | [`apply_rect_to_model`](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/rect/rect_main.py#L58) | [FE YAML](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/algs/rect.yaml) | 35 | μ = 15,000, `L2=0`, [`zero_prob=0.4`](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/algs/rect/rect_main.py#L48-L56) removes the smallest 40% of absolute update magnitudes. |

All four baselines use `subject_last`, learning rate 0.5, loss layer 47, weight decay 0.5, KL factor 0.0625, clamp factor 0.75 and a loss threshold of 0.05. Iteration limits include the final loss check.

For the three FE editors, combine the [FE defaults](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/config.yaml), [GPT2-XL settings](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/gpt2-xl.yaml#L44-L88) and the method YAML above. Use the [configuration helper](src/fe_common.py#L63-L77) with `model="gpt2"`, `editor` set to `alphaedit`, `prune` or `rect`, `dtype="bfloat16"`, `dataset` set to `mcf` or `zsre`, `records=2000` and a local `zs_dir`. This sets `llms=gpt2-xl`, `seed=0`, `bs=2000`, `num_edits=2000` and `num_z_samples=2000`. Each method uses `add_old_keys=true`. The three functions take `(model, tok, requests, cfg)` with the original FE records and compute their own targets independently of the helper’s `z_method=firstforward` setting.

All methods use FP32 second moments from 100,000 Wikipedia samples. MEMIT uses the [published statistics](src/baselines/download_stats.py) for `20200501.en`. STO and the three FE editors use [FE statistics](src/fe_stats.py) for `20220301.en`.

## Sources

[Dependency setup](scripts/setup_dependencies.py) pins AlphaEdit and FE and applies an [optional import patch](src/patches/fe_optional_import.patch) to FE. The [FE paper, Section 6.1](https://arxiv.org/pdf/2605.00358#page=7) credits [EasyEdit](https://github.com/zjunlp/EasyEdit) for hyperparameter selection. The linked configuration files specify the exact values used in Table 1. For Tables 2 and 4, the [MEMIT](configs/baselines/MEMIT) and [AlphaEdit](configs/baselines/AlphaEdit) configurations draw on the AlphaEdit release and EasyEdit.

# Reproducing the STO experiments

Run the commands from the repository root in a fresh Python environment on Linux. Use Python 3.10 or 3.11, Git, curl and a CUDA driver compatible with the PyTorch 2.6.0 CUDA 12.4 build. Each job uses one BF16-capable GPU.

## Models and data

Place the model weights, configuration and tokenizer together in each directory you need. The runners load local files only. To use another parent directory, set `STO_MODEL_ROOT` and keep the same three subdirectory names.

| Directory | Model card and license |
| --- | --- |
| `models/gpt2/` | [GPT2-XL](https://huggingface.co/openai-community/gpt2-xl) (MIT) |
| `models/qwen/` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (Apache-2.0) |
| `models/gptj/` | [GPT-J-6B](https://huggingface.co/EleutherAI/gpt-j-6b) (Apache-2.0) |

```bash
python -m pip install -r requirements.txt
python scripts/setup_dependencies.py
python scripts/run.py --list
```

Setup checks out the pinned AlphaEdit, EAMET and FE revisions, applies the FE optional import patch, prepares separate WISE implementations for [GPT2-XL](src/patches/wise_gpt2.patch) and [Qwen](src/patches/wise_qwen.patch) and copies the two [FE data files](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f/data) into `data/`.

### Sample selection

The jobs in `scripts/run.py` edit and evaluate the first N records in file order. These jobs use seed 0 except for [sequential AlphaEdit](#sequential-alphaedit-in-table-3). Each size starts from the original model. The ranges below use zero-based positions and exclude the upper bound.

All methods use one joint edit batch except WISE-Merge and sequential AlphaEdit. WISE-Merge edits one record at a time, using the last 2,000 records of the same file for unrelated prompts. This applies to [GPT2-XL](#wise-merge-on-gpt2-xl) (Tables 1 and 10), GPT-J (`gptj-mcf-wise`, `gptj-zsre-wise`, Table 2) and Qwen (`qwen-mcf-wise`, `qwen-zsre-wise`, Table 5). These jobs need no Wikipedia statistics or projections.

Both [Qwen jobs](configs/baselines/FE/qwen_wise.json) reuse the frozen output of layer 22 within each edit and compute the training loss in WISE. MCF uses plain prompts and masks labels up to the target suffix. zsRE retains FE’s chat template and label mask. Both use the same FE evaluation as the other methods.

| Benchmark | FE input | Tables 1–3, 5, 7, 9 and 10 | Figures 2 and 5 |
| --- | --- | --- | --- |
| [MCF](https://memit.baulab.info/) | `multi_counterfact_20877.json` | `[0, 2000)` | Figure 5, `[0, N)` |
| [zsRE](https://nlp.cs.washington.edu/zeroshot/) | `zsre_mend_eval_19086.json` | `[0, 2000)` | Figure 2, `[0, N)` |

N takes the values 2,000, 4,000, 6,000, 8,000 and 10,000. Table 6 uses the 10,000-edit endpoints. Table 8 summarizes the main STO configurations. The runners write the selected records to the local job directory.

### WISE-Merge on GPT2-XL

Run `python scripts/run.py --job ID --execute` with a job below. The [FE configuration](https://github.com/jugechengzi/FE/blob/4de0dbaa7810ee3416eae5039f52395103db8c0f/configs/llms/gpt2-xl.yaml#L3-L33) edits `mlp.c_fc.weight` in layer 8 (zero-based). Our [aligned variants](configs/baselines/FE/gpt2_wise.json) number non-padding tokens from zero during editing. All jobs save weights every 500 edits, use `act_ratio = 0.8` and evaluate the final model with the same FE scorer.

| Table | Job ID | Positions | Layer | Edits per TIES merge |
| --- | --- | --- | ---: | ---: |
| 1 | `gpt2-zsre-wise` | Aligned | 8 | 1,000 |
| 10 | `gpt2-mcf-wise-fe` | FE | 8 | 1,000 |
| 10 | `gpt2-mcf-wise-aligned` | Aligned | 8 | 1,000 |
| 10 | `gpt2-mcf-wise-layer17` | Aligned | 17 | 1,000 |
| 10 | `gpt2-mcf-wise-layer17-merge2000` | Aligned | 17 | 2,000 |
| 10 | `gpt2-mcf-wise-layer20` | Aligned | 20 | 1,000 |

## Prepare statistics and projections

Use the precomputed second moments for [GPT2-XL MEMIT, OneLayer and EAMET](https://memit.baulab.info/data/stats/gpt2-xl/wikipedia_stats/) and [GPT-J OneLayer and EAMET](https://memit.baulab.info/data/stats/EleutherAI_gpt-j-6B/wikipedia_stats/). For STO, FE, Qwen MEMIT and Qwen OneLayer, prepare the [English Wikipedia snapshot](https://huggingface.co/datasets/legacy-datasets/wikipedia#licensing-information) once and keep the dataset cache in place. Run only the model blocks you need, on a single visible GPU.

```bash
export CUDA_VISIBLE_DEVICES=0
python src/baselines/download_stats.py gpt2
python src/baselines/download_stats.py gptj
python scripts/prepare_wikipedia.py
```

The following commands collect FP32 second moments from 100,000 Wikipedia samples. GPT2-XL and GPT-J use FE with BF16 model weights. The Qwen collector for STO, FE, MEMIT and OneLayer uses FP32 weights and links the statistics into the FE cache. Qwen OneLayer needs only layer 8. Reuse the MEMIT statistics or run `python src/baselines/qwen_stats.py 8` in place of the loop below.

```bash
python src/fe_stats.py gpt2 --layers 13 14 15 16 17 --cache-dir cache/fe
python src/fe_stats.py gptj --layers 3 4 5 6 7 8 --cache-dir cache/fe
for layer in 4 5 6 7 8; do
    python src/baselines/qwen_stats.py "$layer"
done
```

For Table 5, `qwen-mcf-eamet` and `qwen-zsre-eamet` share the [Qwen configuration](configs/baselines/EAMET/qwen.json) and the same second moments. Run the [EAMET collector](https://github.com/ybdai7/EAMET-massive-editing/blob/849b858083cb2e4542919ddb994a49bbd7ecadba/rome/layer_stats.py) once with BF16 model weights and FP32 second moments. It samples 100,000 articles from Wikipedia 20200501.en with seed 1 and a 200-token limit for layers 3 and 4.

```bash
mkdir -p data/wikipedia-20200501.en
curl -fL -C - -o data/wikipedia-20200501.en/wikipedia-train.arrow \
    https://huggingface.co/datasets/SamuelYang/wikipedia_20200501.en/resolve/f8ad15cc0cd358256733bf541c06f7571c894a20/wikipedia-train.arrow
CUDA_VISIBLE_DEVICES=0 python src/baselines/qwen_eamet_stats.py
python scripts/run.py --job qwen-mcf-eamet --gpu 0 --execute
python scripts/run.py --job qwen-zsre-eamet --gpu 0 --execute
```

For single-batch AlphaEdit and AlphaEdit + STO, prepare the projection after collecting the corresponding model's statistics. Replace `gpt2` with `qwen` or `gptj` as needed.

```bash
python src/fe_projections.py gpt2
```

## Run and evaluate

Preview a job without `--execute`. Each execution needs a fresh output directory. The runner writes all eight metrics to `outputs/<job-id>/eight-metrics.json` by default.

```bash
python scripts/run.py --job gpt2-mcf-sto
python scripts/run.py --job gpt2-mcf-sto --gpu 0 --execute
```

OneLayer uses the MEMIT solver on layer 17 for `gpt2-mcf-onelayer` and `gpt2-zsre-onelayer` (Table 1). It updates layer 8 for `gptj-mcf-onelayer` and `gptj-zsre-onelayer` (Table 2) and for `qwen-mcf-onelayer` and `qwen-zsre-onelayer` (Table 5).

For GPT2-XL on MCF, we compared μ = 5,000, 7,500, 10,000 and 15,000 on the same 2,000 edits reported in Table 1. We chose μ = 5,000 because it gave the highest mean across the four efficacy and generalization metrics. All four settings shared the same 2,000 target vectors computed with a limit of 35 loss evaluations per target.

The GPT-J and Qwen OneLayer runs each reused 1,998 targets per dataset from the corresponding unedited model. The runner computes all targets locally. For Qwen, we collected layer 8 statistics with four concurrent forward passes and accumulated the results in sample order. The public collector processes one article at a time with the same 4,096-token limit and accumulation order.

For Table 2, `gptj-mcf-eamet` and `gptj-zsre-eamet` share the [GPT-J configuration](configs/baselines/EAMET/gptj.json) with up to 24 Adam updates per target. A [GPT-J-only hook](src/patches/eamet_gptj.patch) reads `hidden_states` when Transformers passes it by keyword.

For Table 1, `gpt2-mcf-eamet` and `gpt2-zsre-eamet` use the same [GPT2-XL configuration](configs/baselines/EAMET/gpt2.json). Setup applies the [GPT2-XL patch](src/patches/eamet_gpt2.patch) to initialize every residual along the target direction at the key norm and transpose the Conv1D update for two diagnostic norms. The [EAMET optimization loop](https://github.com/ybdai7/EAMET-massive-editing/blob/849b858083cb2e4542919ddb994a49bbd7ecadba/eamet/compute_z.py#L271-L319) stops below a loss of 0.01 or after 19 Adam updates.

STO recomputes the target after each layer update. At zero-based position i among L edited layers, the penalty coefficient is `solver_l1_lambda * solver_l1_layer_scales[i]`. The fraction of the residual written is `layer_update_scales[i] / (L - i)`, with a numerator of 1 when no update scales are set. Table 9 varies only the base penalty coefficient.

For Tables 3 and 7, use the matching baseline job or pass `--host-only` to the combination job. Both select the same baseline output directory. Compute each difference from unrounded metrics, multiplying by 100 for all metrics except KL.

For Figures 2 and 5, run the 15 jobs per figure with the corresponding `figure2-` or `figure5-` prefix, then run `python scripts/plot_scaling.py --figure 2` or `python scripts/plot_scaling.py --figure 5`. The original GPT2-XL MEMIT runs at 2K–8K reused per-request targets from the same dataset's 10K run. The public runner computes those targets independently for each job.

### Figures 3 and 4

Both GPT-J runs used the first 2,000 [MultiCounterFact](https://memit.baulab.info/data/dsets/multi_counterfact.json) records and [fixed context templates](configs/residuals.json). They saved layer 3 residuals before allocation and weight updates. The [STO configuration](configs/residuals/gptj_mcf_sto.json) is identified in the run registry. The [w/o Lasso configuration](configs/residuals/gptj_mcf_no_lasso.json) uniquely matches the archived run name and file sizes. Its original runtime copy was unavailable. It uses the solver's default total loss threshold of 0.05.

Each input directory must contain `params.json` and `rseq_residuals.pt`. The latter stores a `layers` list with `layer`, `case_ids` and `residuals` (2,000 × 4,096 in case order). These files are local inputs from the original MEMIT_RSEQ implementation. The Table 2 runner uses different settings and does not export them. Use Matplotlib 3.10.8 and Times New Roman to match the paper's typography.

```bash
python scripts/plot_residuals.py --no-lasso outputs/no_lasso --sto outputs/sto
```

The script writes four PDFs to `outputs/figures/`. Figure 3a counts magnitudes strictly below each threshold. Figure 3b reports the percentage of in-range magnitudes in each log-spaced bin. For Figure 4, we selected MCF case 1293 and ranked dimensions by decreasing absolute residual without Lasso. For each group of 100 dimensions, we divide the sum of absolute STO residuals by the corresponding sum without Lasso. Figure 4b shows the first 26 of 40 complete groups, stopping before the first increase in this ratio after rank 2,401.

### Sequential AlphaEdit in Table 3

The [runner](src/sequential/run.py) uses a separate [copy of AlphaEdit](src/patches/alphaedit_sequential.patch) with the [original GPT2-XL settings](configs/sequential/gpt2_alphaedit.json). Rerun `python scripts/setup_dependencies.py` after upgrading. The AlphaEdit loaders fetch [MCF](https://memit.baulab.info/data/dsets/multi_counterfact.json) and [zsRE](https://memit.baulab.info/data/dsets/zsre_mend_eval.json) into `data/` if missing. The runner uses the default model dtype and sets no seed. It constructs the projections from the GPT2-XL statistics and carries the edited weights and key history across ten rounds of 200 requests.

```bash
python src/baselines/download_stats.py gpt2
python scripts/run.py --job gpt2-mcf-sequential-alphaedit --execute
python scripts/run.py --job gpt2-mcf-sequential-alphaedit-sto --execute
python scripts/run.py --job gpt2-zsre-sequential-alphaedit --execute
python scripts/run.py --job gpt2-zsre-sequential-alphaedit-sto --execute
```

STO reoptimizes targets at each layer with base λ₁ = 0.0003 and the multipliers in the [MCF](configs/sequential/gpt2_mcf_sto.json) and [zsRE](configs/sequential/gpt2_zsre_sto.json) configurations. All 2,000 requests are scored after the last round. Accuracy measures teacher-forced token matches. On zsRE, editing targets `answers[0]` and success compares it with the end-of-text token. Specificity averages over neighborhood prompts with a batch size of 32 and FP16 storage of pre-edit log probabilities.

## Resource estimates

The GPT2-XL EAMET runs used an NVIDIA A800 with 80 GB of memory. The STO runs below used NVIDIA H20 GPUs with 96 GB of memory. Approximate editing times and peak PyTorch allocations for representative STO runs are shown below. Editing times exclude model loading, statistics collection and evaluation. Peak allocations cover the job through evaluation and exclude memory outside the PyTorch allocator.

| Model | Dataset | Edits | Editing time | Peak allocated |
| --- | --- | ---: | ---: | ---: |
| GPT2-XL | MCF | 2,000 | 16 min | 15.1 GiB |
| GPT2-XL | zsRE | 10,000 | 164 min | 11.2 GiB |
| Qwen2.5-7B-Instruct | zsRE | 2,000 | 124 min | 25.2 GiB |
| GPT-J-6B | zsRE | 2,000 | 82 min | 25.4 GiB |

## Upstream terms

See the [AlphaEdit license](https://github.com/jianghoucheng/AlphaEdit/blob/b84624f44dfe8fc6cd9e41df916c44124a0c46dc/LICENSE), [EAMET license](https://github.com/ybdai7/EAMET-massive-editing/blob/849b858083cb2e4542919ddb994a49bbd7ecadba/LICENSE) and [EasyEdit license](https://github.com/zjunlp/EasyEdit/blob/5bb37e7ae545c4f3409e6f009fb7f2858954f170/LICENSE). The [pinned FE revision](https://github.com/jugechengzi/FE/tree/4de0dbaa7810ee3416eae5039f52395103db8c0f) has no top-level license file. Consult the upstream maintainers for permissions and the linked model and dataset pages for their respective terms.

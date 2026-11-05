# LODO validation protocol

These scripts reproduce the leave-one-domain-out (LODO) model-selection protocol of DomainBed, while avoiding runs that would never be selected. Instead of training every combination of 1 and 2 held-out domains, the sweep only trains the combinations of **2** held-out domains. Each of those runs can then play two roles:

- held-out pair `[a, b]` → `val = a, test = b`
- held-out pair `[a, b]` → `val = b, test = a`

so a single run provides validation and test results for both choices of test domain.

## Pipeline overview

| Step | Script | Input | Output |
|------|--------|-------|--------|
| 0 | `domainbed.scripts.sweep` | – | `sweep_output/**/results.jsonl` |
| 1 | `1-get_best_lodoval` | sweep logs | `best.csv` with the best `hparams_seed` per (dataset, algorithm, model, trial_seed, test_env) |
| 2 | `2-run_best_hparams` | `best.csv` | final runs (local or Slurm) |
| 3 | `3-get_final_results` | final logs | one row per run, at the best step |
| 4 | `4-get_table` | results CSV | LaTeX table |

> **Linear probing.** Select the `ERM` algorithm together with an hparams file that sets `"linear_probe": true`. The file name **must contain `linear_probe`** (e.g. `linear_probe_autocast.json`): later scripts use the name to tag the algorithm as `<algorithm>_LP`.

---

## 0. Run the sweep

Call the sweep with `--holdout_fraction=0.0` and **without** `--single_test_envs`. `sweep.py` has been modified to generate all combinations of 2 test environments (instead of combinations of 1 and 2).

```bash
python -m domainbed.scripts.sweep launch \
    --skip_confirmation \
    --command_launcher "local" \
    --datasets="$Dataset" \
    --model="$Model" \
    --algorithms "$Algorithm" \
    --n_hparams_from="$From" \
    --n_hparams="$To" \
    --output_dir="$OUTPUT_DIR" \
    --data_dir="$DATA_DIR" \
    --n_trials="$N_trials" \
    --steps=0 \
    --seed=2 \
    --es_val=-1 \
    --hparams="$hparams_file" \
    --holdout_fraction=0.0
```

Expected layout of the output: `sweep_output/<Dataset>/<Algorithm>/<model>/<run_hash>/results.jsonl`.

## 1. Get the best hyperparameters

For every (dataset, algorithm, model, trial_seed, test_env), this step picks the `hparams_seed` with the best validation score, using **validation data only**:

1. Within each run, keep the epoch with the best validation metric.
2. Average that value over the available validation domains.
3. Choose the `hparams_seed` with the best average.

```bash
python -m domainbed.scripts.lodoval.1-get_best_lodoval \
    "sweep_output/**/results.jsonl" \
    --metric loss \
    --out Best_Hparams
```

Notes:

- **Quote the glob** so `**` is expanded by Python (recursive) and not by your shell.
- Metrics whose name contains `loss` are minimized; the rest are maximized. Use `--mode min|max` to force the direction.
- `--test-envs` restricts the output to some test domains.
- Results are written to `Best_Hparams/<dataset>/<algorithm><suffix>/<model>/best.csv`, one file per (dataset, algorithm, model).
- The script groups by the `algorithm` stored in each log. If you mix linear-probe and non-linear-probe runs under the same algorithm name, run the script separately for each group and use `--suffix _LP` for the linear-probe one.

## 2. Final runs with the best hyperparameters

Train again with the selected hyperparameters. Two modes are available:

- `single` (default): one run per row, trained on **all domains except `test_env`**. This is the mode you want for the final results.
- `pair` (kept only for reproducibility): re-runs the leave-two-out protocol of the sweep, i.e. it trains again with the held-out pair `[val_env, test_env]` using the selected hyperparameters. It does not produce anything new for the final results (those pairs were already trained in the sweep), so it is not needed in the normal pipeline. Runs are de-duplicated when two rows request the same pair with the same `trial_seed` and `hparams_seed`.

Use `--holdout-fraction > 0` so that an `out` split exists to choose the best epoch in step 3. For linear probing, follow the same indications as in step 0 (the `--hparams` file name must contain `linear_probe`; the suffix `_LP` is inferred from it, or can be set with `--suffix`).

### On Slurm (one `sbatch` per run)

```bash
python -m domainbed.scripts.lodoval.2-run_best_hparams "$csv_path" \
    --mode single \
    --out-base Final_Results \
    --trial-name "$TrialName" \
    --hparams "$hparams_cfg" \
    --skip-existing \
    --slurm \
    --job-prefix ERM_BH \
    --cpus-per-task 8 \
    --mem 8G \
    --time 3-00:00:00 \
    --sbatch-extra="--gpus=a40:1" \
    --holdout-fraction 0.2 \
    --full-test-data
```

### Locally (no Slurm)

Runs are executed sequentially in the current Python interpreter.

```bash
python -m domainbed.scripts.lodoval.2-run_best_hparams "$csv_path" \
    --mode single \
    --data-dir "$DATA_DIR" \
    --out-base Final_Results \
    --trial-name "$TrialName" \
    --hparams "$hparams_cfg" \
    --skip-existing \
    --holdout-fraction 0.2 \
    --full-test-data
```

Notes:

- Add `--dry-run` to print the commands (or the `sbatch` calls) without running anything.
- `--skip-existing` skips runs whose output directory already contains a `.jsonl`.
- `--stop-on-error` stops at the first failure (default: keep going and report failures at the end).
- Filters (`--datasets`, `--algorithms`, `--models`, `--trial-seeds`, `--test-envs`) restrict which rows of the CSV are launched.
- Outputs go to `<out-base>/<trial-name>/<dataset>/<algorithm><suffix>/<model>/TS<trial_seed>_HP<hparams_seed>/TE<envs>/`.

## 3. Get final results

Selects, for each run, the step with the best validation metric (mean of `env{j}_out_{metric}` over the domains `j != test_env`) and reports the test metrics at that step.

```bash
python -m domainbed.scripts.lodoval.3-get_final_results \
    --data_dir Final_Results \
    --select loss \
    --out Final_Results/results.csv
```

`--select` accepts `acc`, `bacc`, `f1`, `f1_pos0`, `f1_pos1`, `auroc` (maximized) or `loss` (minimized). Ties are resolved by keeping the earliest step.

## 4. Get summary table

Averages over test domains within each trial_seed, then aggregates over trial_seeds (mean or median ± standard error) and writes a LaTeX table with the best result per dataset in bold. Requires `\usepackage{booktabs}` and `\usepackage{multirow}`.

```bash
python -m domainbed.scripts.lodoval.4-get_table \
    --csv Final_Results/results.csv \
    --out Final_Results/table.tex
```

Useful options: `--agg mean|median`, `--scale 100` (percentages), `--decimals 1`, `--caption`, `--label`.
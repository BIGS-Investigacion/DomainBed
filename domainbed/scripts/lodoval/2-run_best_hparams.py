#!/usr/bin/env python3
"""
Launch experiments with the optimal hparams_seed for each
(dataset, algorithm, model, trial_seed, test_env), reading the CSV generated
by lodo_select.py (--out).

Modes (--mode):

  pair   (default) Reproduces the leave-two-out protocol: for each row, one
         training run is launched for each val_env in the val_envs_used
         column, with --test_envs "<val_env> <test_env>". If two rows request
         the same pair with the same trial_seed and hparams_seed, it is run
         only once (a single run serves both the val/test roles).

  single One training run per row with --test_envs "<test_env>" (trains on
         all the other domains).

Example (local):
  python run_best_hparams.py best.csv --trial-name Final --suffix _LP \
      --data-dir /home/datasets/ --dry-run

Example (Slurm, one sbatch per run, launched from the login node):
  python run_best_hparams.py best.csv --trial-name Final --slurm \
      --partition gpu --gres gpu:1 --time 12:00:00 --mem 32G --dry-run
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REQUIRED_COLS = ["dataset", "algorithm", "model", "trial_seed",
                 "test_env", "hparams_seed"]


def parse_envs(value):
    """Convert '(1, 2)' (tuple stored in the CSV) into (1, 2)."""
    return tuple(int(v) for v in re.findall(r"-?\d+", str(value)))


def build_jobs(df, mode):
    """Return {key: [test_envs of the rows requesting it]} without duplicates."""
    jobs = {}
    for row in df.to_dict("records"):
        test_env = int(row["test_env"])

        if mode == "pair":
            val_envs = parse_envs(row.get("val_envs_used", ""))
            if not val_envs:
                print(f"[WARN] Row without valid val_envs_used, skipping: {row}")
                continue
            env_sets = [tuple(sorted((v, test_env))) for v in val_envs]
        else:
            env_sets = [(test_env,)]

        for envs in env_sets:
            key = (
                row["dataset"], row["algorithm"], row["model"],
                int(row["trial_seed"]), int(row["hparams_seed"]), envs,
            )
            jobs.setdefault(key, []).append(test_env)
    return jobs


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("csv", help="CSV from lodo_select.py (--out)")
    p.add_argument("--mode", choices=["pair", "single"], default="single")

    # Paths / names (same defaults as the bash script)
    p.add_argument("--data-dir", default="/home/datasets/")
    p.add_argument("--out-base", default="TRAIN_OUTPUTS")
    p.add_argument("--trial-name", default="Prueba_LODOVAL")
    p.add_argument("--suffix", default=None,
                   help="Suffix of the algorithm directory. By default it is "
                        "inferred from --hparams: '_LP' if the file name "
                        "contains 'linear_probe' and '' otherwise. "
                        "Pass it explicitly ('' is also valid) to force it.")
    p.add_argument("--hparams",
                   default="config/fixed_params/linear_probe_autocast.json")
    p.add_argument("--checkpoint-path", default="")

    # Training
    p.add_argument("--module", default="domainbed.scripts.train")
    p.add_argument("--python", default=None,
                   help="Interpreter to use (default: the current one; with "
                        "--slurm 'python', already inside the environment "
                        "activated in the job)")
    p.add_argument("--seed", type=int, default=42,
                   help="Main seed (not in the CSV)")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--es-val", type=int, default=-1)
    p.add_argument("--model", default=None,
                   help="Force the value of --model (if the name in the CSV "
                        "does not match what train expects)")
    p.add_argument("--holdout-fraction", type=float, default=0.0,
               help="Fraction of each domain reserved as the 'out' split")
    p.add_argument("--full-test-data", action="store_true",
               help="The 'in' split of the test domain uses all the data")

    # Filters
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--algorithms", nargs="*", default=None)
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--trial-seeds", type=int, nargs="*", default=None)
    p.add_argument("--test-envs", type=int, nargs="*", default=None)

    # Execution
    p.add_argument("--dry-run", action="store_true",
                   help="Only print the commands")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip runs whose output_dir already contains a .jsonl")
    p.add_argument("--stop-on-error", action="store_true",
                   help="Stop at the first failure (default: continue)")

    # Slurm: one job (sbatch) per run
    p.add_argument("--slurm", action="store_true",
                   help="Instead of running locally, submit one sbatch per run")
    p.add_argument("--job-prefix", default="best_hp",
                   help="Prefix for --job-name")
    p.add_argument("--partition", default=None)
    p.add_argument("--account", default=None)
    p.add_argument("--gres", default=None, help="e.g. gpu:1")
    p.add_argument("--time", default=None, help="e.g. 12:00:00")
    p.add_argument("--mem", default=None, help="e.g. 32G")
    p.add_argument("--cpus-per-task", type=int, default=None)
    p.add_argument("--sbatch-extra", default="",
                   help="Extra arguments for sbatch, in quotes "
                        "(e.g. \"--qos=normal --exclude=nodo01\")")
    p.add_argument("--setup-cmd",
                   default="source /etc/profile; "
                           "source ~/miniconda3/etc/profile.d/conda.sh; "
                           "conda activate DomainBed",
                   help="Commands run in the job before training "
                        "(by default, the ones from your bash script)")
    args = p.parse_args()

    python_bin = args.python or ("python" if args.slurm else sys.executable)

    if args.suffix is None:
        suffix = "_LP" if "linear_probe" in Path(args.hparams).name else ""
        print(f"[INFO] --suffix not given: using '{suffix}' "
              f"(inferred from --hparams={args.hparams})")
    else:
        suffix = args.suffix

    df = pd.read_csv(args.csv)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if args.mode == "pair" and "val_envs_used" not in df.columns:
        missing.append("val_envs_used")
    if missing:
        sys.exit(f"ERROR: columns missing in the CSV: {missing}")

    for col, values in (("dataset", args.datasets),
                        ("algorithm", args.algorithms),
                        ("model", args.models),
                        ("trial_seed", args.trial_seeds),
                        ("test_env", args.test_envs)):
        if values is not None:
            df = df[df[col].isin(values)]
    if df.empty:
        sys.exit("No rows left after applying the filters.")

    jobs = build_jobs(df, args.mode)
    total = len(jobs)
    print(f"Rows in the CSV: {len(df)} | Runs to execute: {total} "
          f"(mode {args.mode})")

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    failures, skipped, submitted = [], 0, 0
    for n, (key, test_envs_from) in enumerate(sorted(jobs.items()), start=1):
        dataset, algorithm, model, trial_seed, hparams_seed, envs = key
        model_arg = args.model or model

        out_dir = (Path(args.out_base) / args.trial_name / dataset
                   / f"{algorithm}{suffix}" / str(model_arg)
                   / f"TS{trial_seed}_HP{hparams_seed}"
                   / ("TE" + "_".join(map(str, envs))))

        cmd = [
            python_bin, "-m", args.module,
            f"--data_dir={args.data_dir}",
            f"--algorithm={algorithm}",
            f"--model={model_arg}",
            f"--dataset={dataset}",
            "--test_envs", *map(str, envs),
            f"--steps={args.steps}",
            f"--seed={args.seed}",
            f"--hparams_seed={hparams_seed}",
            f"--trial_seed={trial_seed}",
            f"--hparams={args.hparams}",
            f"--es_val={args.es_val}",
            f"--holdout_fraction={args.holdout_fraction}",
            f"--output_dir={out_dir}",
            f"--checkpoint_path={args.checkpoint_path}",
        ]

        if args.full_test_data:
            cmd.append("--full_test_data")

        print("\n" + "=" * 60)
        print(f"Run {n} / {total}")
        print(f"  {dataset} | {algorithm} | {model_arg}")
        print(f"  trial_seed={trial_seed}  hparams_seed={hparams_seed}  "
              f"test_envs={list(envs)}")
        print(f"  Output: {out_dir}")
        print("=" * 60)

        if args.skip_existing and out_dir.exists() and any(out_dir.rglob("*.jsonl")):
            print("  [SKIP] a .jsonl already exists in output_dir")
            skipped += 1
            continue

        if args.slurm:
            job_name = (f"{args.job_prefix}_{dataset}_TS{trial_seed}"
                        f"_HP{hparams_seed}_TE{'_'.join(map(str, envs))}")
            wrap = "; ".join([
                args.setup_cmd,
                "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                shlex.join(cmd),
            ])
            sbatch = ["sbatch", f"--job-name={job_name}",
                      f"--output={out_dir}/slurm-%j.out"]
            for flag, value in (("--partition", args.partition),
                                ("--account", args.account),
                                ("--gres", args.gres),
                                ("--time", args.time),
                                ("--mem", args.mem),
                                ("--cpus-per-task", args.cpus_per_task)):
                if value is not None:
                    sbatch.append(f"{flag}={value}")
            sbatch += shlex.split(args.sbatch_extra)
            sbatch += ["--wrap", wrap]

            if args.dry_run:
                print(shlex.join(sbatch))
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(sbatch, capture_output=True, text=True)
            if res.returncode == 0:
                print(f"  {res.stdout.strip()}")
                submitted += 1
            else:
                failures.append((key, res.returncode))
                print(f"ERROR: sbatch failed: {res.stderr.strip()}")
                if args.stop_on_error:
                    break
            continue

        if args.dry_run:
            print(shlex.join(cmd))
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        status = subprocess.run(cmd, env=env).returncode
        print(f"\nRun {n} finished (exit {status}, {time.time() - t0:.0f}s)")

        if status != 0:
            failures.append((key, status))
            print(f"ERROR: run failed with test_envs={list(envs)} "
                  f"(trial_seed={trial_seed}, hparams_seed={hparams_seed})")
            if args.stop_on_error:
                break

    print("\n" + "=" * 60)
    extra = f" | submitted to Slurm: {submitted}" if args.slurm else ""
    print(f"Runs: {total} | skipped: {skipped} | failed: {len(failures)}"
          f"{extra}")
    for key, status in failures:
        print(f"  FAILED (exit {status}): {key}")
    print("=" * 60)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
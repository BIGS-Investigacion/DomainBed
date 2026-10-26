import argparse
import json
import re
from pathlib import Path

import pandas as pd

METRICS = ["acc", "bacc", "f1", "f1_pos0", "f1_pos1", "auroc"]
PER_CLASS_METRICS = ["sensitivity", "specificity"]
MINIMIZE = {"loss"}  # validation metrics that are minimized

def detect_classes(df):
    """Classes present in the env*_in_sensitivity.{c} columns."""
    cls = {int(m.group(1)) for c in df.columns
           if (m := re.fullmatch(r"env\d+_in_sensitivity\.(\d+)", c))}
    return tuple(sorted(cls))

def _class_value(x, cls):
    """Extract the value for class `cls` from a dict or list; NaN if missing."""
    if isinstance(x, dict):
        return x.get(str(cls), x.get(cls, float("nan")))
    if isinstance(x, (list, tuple)):
        return x[cls] if cls < len(x) else float("nan")
    return float("nan")


def add_test_metrics(df, classes=None):
    """Add test_{metric} and test_{metric}_c{class}."""

    classes = classes or detect_classes(df)
    
    for m in METRICS:
        df[f"test_{m}"] = float("nan")
    for m in PER_CLASS_METRICS:
        for c in classes:
            df[f"test_{m}_c{c}"] = float("nan")

    for te, idx in df.groupby("test_env").groups.items():
        for m in METRICS:
            df.loc[idx, f"test_{m}"] = df.loc[idx, f"env{te}_in_{m}"]
        for m in PER_CLASS_METRICS:
            for c in classes:
                df.loc[idx, f"test_{m}_c{c}"] = df.loc[idx, f"env{te}_in_{m}.{c}"]

    test_cols = (
        [f"test_{m}" for m in METRICS]
        + [f"test_{m}_c{c}" for m in PER_CLASS_METRICS for c in classes]
    )
    return df, test_cols


def get_data(data_dir):
    """Read ALL steps of every results.jsonl."""
    data_dir = Path(data_dir)
    rows = []
    for path in data_dir.rglob("results.jsonl"):
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                rec["log_file"] = str(path)
                rec["log_idx"] = i
                rows.append(rec)

    if not rows:
        raise FileNotFoundError(f"No results.jsonl found in {data_dir}")

    df = pd.json_normalize(rows, sep=".")

    # Algorithm tagged as Linear Probe
    is_lp = (df["args.hparams"].fillna("").astype(str)
             .str.contains("linear_probe", case=False))
    df["algorithm"] = df["args.algorithm"].where(
        ~is_lp, df["args.algorithm"] + "_LP")

    # Only one test_env per log is supported
    if (df["args.test_envs"].apply(len) != 1).any():
        raise ValueError("Some logs have more than one test_env.")
    df["test_env"] = df["args.test_envs"].str[0]

    return df


def add_val_metric(df, metric):
    """val_metric = mean of env{j}_out_{metric} over domains j != test_env."""
    df = df.copy()
    df["val_metric"] = float("nan")
    for te, idx in df.groupby("test_env").groups.items():
        cols = [c for c in df.columns
                if (m := re.fullmatch(rf"env(\d+)_out_{metric}", c))
                and int(m.group(1)) != te]
        if not cols:
            raise ValueError(
                f"No env*_out_{metric} columns for test_env={te}")
        df.loc[idx, "val_metric"] = df.loc[idx, cols].mean(axis=1)
    return df


def select_best_step(df, metric):
    """One row per run (log_file): the step with the best validation metric.
    In case of a tie, the first (earliest) step is kept."""
    df = add_val_metric(df, metric)
    df = df.dropna(subset=["val_metric"]).sort_values(["log_file", "step"])
    g = df.groupby("log_file")["val_metric"]
    idx = g.idxmin() if metric in MINIMIZE else g.idxmax()
    return df.loc[idx].reset_index(drop=True)


def print_table(df):
    df, test_cols = add_test_metrics(df)

    keys = ["args.dataset", "test_env", "args.trial_seed", "algorithm"]

    table = (
        df[keys + ["step", "val_metric"] + test_cols]
        .rename(columns={"args.dataset": "dataset",
                         "args.trial_seed": "trial_seed"})
        .sort_values(["dataset", "trial_seed", "test_env", "algorithm"])
        .set_index(["dataset", "trial_seed", "test_env", "algorithm"])
    )

    dups = table.index.duplicated(keep=False)
    if dups.any():
        print(f"WARNING: {dups.sum()} rows with a repeated index "
              f"(multiple runs per group):")
        print(table[dups])

    with pd.option_context("display.max_rows", None,
                           "display.max_columns", None,
                           "display.width", 200,
                           "display.float_format", "{:.4f}".format):
        print(table)

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="FINAL_RESULTS_V/LOGS")
    parser.add_argument("--select", default="loss",
                        choices=METRICS + ["loss"],
                        help="Validation metric used to choose the step "
                             "(loss is minimized, the rest are maximized)")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    df = select_best_step(get_data(args.data_dir), args.select)
    table = print_table(df)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.reset_index().to_csv(args.out, index=False)
        print(f"CSV saved to {args.out}")


if __name__ == "__main__":
    main()
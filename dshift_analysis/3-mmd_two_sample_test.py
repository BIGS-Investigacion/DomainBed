"""
Pairwise MMD permutation tests for characterizing covariate shift between domains.

Procedure
---------
1. For every pair of domains within a dataset, the unbiased MMD^2_u statistic is computed
   with a Gaussian RBF kernel, k(x, y) = exp(-gamma * ||x - y||^2).
2. Bandwidth (median heuristic), computed PER PAIR from all source-target distances:
       sigma   = median(||x - y||),  x in source, y in target   (exact median)
       gamma   = 1 / sigma^2
3. Null distribution: B random permutations of the domain labels (default B = 200).
4. p-value: p = max(r / B, 1 / B), where r is the number of permutations whose
   MMD^2_u is strictly greater than the observed statistic.
5. Holm-Bonferroni correction within each dataset (family = all domain pairs of the dataset).
   The Holm threshold of the test with rank i (p-values sorted in ascending order,
   i = 1..k) is alpha / (k - i + 1).

The test assesses whether two domains differ in distribution; it does not quantify the
magnitude of the difference.

Memory
------
The N x N kernel matrix (N = n_source + n_target) is never stored. It is evaluated in row
blocks, and the terms of the statistic are accumulated for the observed value and for all
B permutations at once. The median distance is also computed exactly without storing the
n_source * n_target distances (histogram pass followed by an exact selection pass).

Input
-----
<features-dir>/<dataset>/*.pt, one file per domain. Each file is a dictionary with the
keys "features" (tensor of shape [n_samples, n_features]) and "labels". Domains are sorted
alphabetically by name; a leading "env_<k>_" prefix in the file name is ignored. The index
shown next to each domain in the output (and used by --src/--tgt) is its position in that order.

Output (written to --out)
-------------------------
mmd_results.csv   one row per domain pair: sizes, gamma, MMD^2_u, r, p-value,
                  Holm threshold, Holm-adjusted p-value, significance flag
mmd_table.tex     LaTeX table: dataset, domain pair, p-value, Holm threshold
<dataset>_mmd_heatmap.png   (only with --plot)

Examples
--------
python mmd_domain_shift.py --features-dir ./features
python mmd_domain_shift.py --datasets BreastHist ColoHist LungHist ProstateHist --plot
python mmd_domain_shift.py --datasets ProstateHist --src 0 --tgt 3
"""

import argparse
import itertools
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# data loading
def load_domains(features_dir, dataset):
    """Return the domains of a dataset as [{'name', 'X'}], sorted alphabetically by name."""
    folder = features_dir / dataset
    files = sorted(folder.glob("*.pt"),
                   key=lambda p: (clean_domain_name(p.stem).casefold(), p.name))
    if not files:
        raise FileNotFoundError(f"No .pt files found in {folder}")
    domains = []
    for f in files:
        d = torch.load(f, map_location="cpu")
        domains.append({"name": f.stem, "X": d["features"].float().numpy()})
    return domains


# statistics
def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values (family-wise error rate control)."""
    p = np.asarray(p_values, dtype=float)
    k = len(p)
    adjusted = np.empty(k)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p, kind="stable")):
        running = max(running, (k - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def holm_thresholds(p_values, alpha):
    """Holm threshold of each test: alpha / (k - rank), with rank 0 for the smallest p-value."""
    p = np.asarray(p_values, dtype=float)
    k = len(p)
    thr = np.empty(k)
    for rank, idx in enumerate(np.argsort(p, kind="stable")):
        thr[idx] = alpha / (k - rank)
    return thr


def median_cross_distance(X, Y, block_elems, n_bins=1_000_000):
    """
    Exact median of ||x - y|| over ALL pairs (x in source, y in target),
    without storing the m * n distances:
      pass 1: histogram of the distances (n_bins bins);
      pass 2: only the values inside the bin(s) holding the median are collected and sorted.
    """
    m, n = len(X), len(Y)
    total = m * n
    sx = (X ** 2).sum(axis=1)
    sy = (Y ** 2).sum(axis=1)
    hi = float(np.sqrt(sx.max()) + np.sqrt(sy.max()))   # upper bound of any distance
    if hi <= 0:
        return 0.0
    inv_width = n_bins / hi
    step = max(1, block_elems // n)

    def blocks():
        for r0 in range(0, m, step):
            d2 = sx[r0:r0 + step, None] + sy[None, :] - 2.0 * (X[r0:r0 + step] @ Y.T)
            np.maximum(d2, 0.0, out=d2)
            d = np.sqrt(d2, out=d2)
            b = np.minimum((d * inv_width).astype(np.int64), n_bins - 1)
            yield d, b

    counts = np.zeros(n_bins, dtype=np.int64)
    for _, b in blocks():
        counts += np.bincount(b.ravel(), minlength=n_bins)

    k_lo, k_hi = (total - 1) // 2, total // 2            # 0-based ranks of the median
    cum = np.cumsum(counts)
    b_lo = int(np.searchsorted(cum, k_lo, side="right"))
    b_hi = int(np.searchsorted(cum, k_hi, side="right"))

    below = 0
    picked = []
    for d, b in blocks():
        below += int(np.count_nonzero(b < b_lo))
        sel = (b >= b_lo) & (b <= b_hi)
        picked.append(d[sel])
    vals = np.sort(np.concatenate(picked))
    return float((vals[k_lo - below] + vals[k_hi - below]) / 2.0)


def mmd_permutation_test(X, Y, B, rng, block_elems=20_000_000):
    """
    MMD^2_u permutation test with a Gaussian RBF kernel whose bandwidth follows the
    median heuristic on the source-target distances.

    The kernel matrix is evaluated in row blocks (never stored in full); the terms of the
    statistic are accumulated for the observed value and the B permutations simultaneously.
    The result is identical to the one obtained with the full matrix.

    Returns: mmd2u, null (array of B values), p_value, r, gamma.
    """
    m, n = len(X), len(Y)
    if m < 2 or n < 2:
        raise ValueError("At least 2 samples per domain are required.")
    N = m + n
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    # Median heuristic: sigma = median of the source-target distances, gamma = 1 / sigma^2
    median_dist = median_cross_distance(X, Y, block_elems)
    sigma2 = median_dist ** 2
    if sigma2 <= 0:
        raise ValueError("sigma^2 = 0: the samples of both domains are identical.")
    gamma = 1.0 / sigma2

    Z = np.vstack([X, Y])
    sq = (Z ** 2).sum(axis=1)

    # Indicators of the "source" group: column 0 = observed split, columns 1..B = permutations
    U = np.zeros((N, B + 1))
    U[:m, 0] = 1.0
    done = 0
    while done < B:
        b = min(50, B - done)
        idx = np.argsort(rng.random((b, N)), axis=1)[:, :m]
        for k in range(b):
            U[idx[k], 1 + done + k] = 1.0
        done += b

    kxx = np.zeros(B + 1)
    kxy = np.zeros(B + 1)
    total = 0.0
    diag = np.empty(N)
    step = max(1, block_elems // N)
    for r0 in range(0, N, step):
        r1 = min(N, r0 + step)
        K = sq[r0:r1, None] + sq[None, :] - 2.0 * (Z[r0:r1] @ Z.T)
        np.maximum(K, 0.0, out=K)
        K *= -gamma
        np.exp(K, out=K)
        rows = np.arange(r1 - r0)
        diag[r0:r1] = K[rows, r0 + rows]
        total += K.sum()
        KU = K @ U
        Ub = U[r0:r1]
        kxx += (Ub * KU).sum(axis=0)
        kxy += ((1.0 - Ub) * KU).sum(axis=0)

    kyy = total - kxx - 2.0 * kxy
    dx = diag @ U
    dy = diag.sum() - dx
    stats = (kxx - dx) / (m * (m - 1.0)) + (kyy - dy) / (n * (n - 1.0)) - 2.0 * kxy / (m * n)

    observed, null = float(stats[0]), stats[1:]
    r = int(np.sum(null > observed))
    p_value = max(r / B, 1.0 / B)
    return observed, null, p_value, r, gamma


# LaTeX table
# Display names of the dataset folders used in the study (override with --dataset-labels)
DEFAULT_LABELS = {"BreastHist": "Breast", "ColoHisto": "Colon",
                  "LungHist": "Lung", "ProstateHist": "Prostate"}


def clean_domain_name(stem):
    """'env_0_BACH' -> 'BACH'."""
    return re.sub(r"^env_\d+_", "", stem)


def latex_escape(text):
    for ch, rep in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                    ("#", r"\#"), ("_", r"\_"), ("$", r"\$")]:
        text = text.replace(ch, rep)
    return text


def build_latex_table(df, B, alpha, labels, bottom_rule="botrule", order="pairs"):
    """order="pairs": rows in alphabetical pair order; order="p": rows by ascending p-value."""
    sizes = df.groupby("dataset", sort=False).size().unique()
    if len(sizes) == 1:
        caption_k = f"Holm thresholds are calculated for {sizes[0]} comparisons per dataset."
    else:
        caption_k = "Holm thresholds are calculated within each dataset."
    caption = ("Results of MMD two-sample tests for each dataset and domain pair. "
               + caption_k)
    min_p = 1.0 / B

    lines = [r"\begin{table}[htbp]", r"\centering",
             rf"\caption{{{caption}}}", r"\label{tab:mmd_results}",
             r"\begin{tabular}{lllrr}", r"\toprule",
             r"\textbf{Dataset} &", r"\textbf{Domain 1} &", r"\textbf{Domain 2} &",
             r"\textbf{p-value} &", r"\textbf{Holm threshold} \\", "", r"\midrule"]

    datasets = list(dict.fromkeys(df["dataset"]))
    for di, ds in enumerate(datasets):
        label = latex_escape(labels.get(ds, ds))
        rows_ds = df[df["dataset"] == ds]
        if order == "p":
            rows_ds = rows_ds.sort_values("p_value", kind="stable")
        for _, row in rows_ds.iterrows():
            p = row["p_value"]
            p_txt = rf"$\leq {min_p:g}$" if p <= min_p + 1e-12 else f"{p:.3f}"
            a = latex_escape(clean_domain_name(row["domain_a"]))
            b = latex_escape(clean_domain_name(row["domain_b"]))
            lines.append(f"{label} & {a} & {b} & {p_txt} & {row['holm_threshold']:.4f} \\\\")
        if di < len(datasets) - 1:
            lines.append(r"\midrule")
    lines += [rf"\{bottom_rule}", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# plots
def save_heatmap(df, names, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(names)
    M = np.full((k, k), np.nan)
    S = np.full((k, k), "", dtype=object)
    pos = {n: i for i, n in enumerate(names)}
    for _, row in df.iterrows():
        i, j = pos[row["domain_a"]], pos[row["domain_b"]]
        M[i, j] = M[j, i] = row["mmd2u"]
        S[i, j] = S[j, i] = "*" if row["significant"] else ""

    fig, ax = plt.subplots(figsize=(1.2 * k + 3, 1.0 * k + 2.5))
    im = ax.imshow(M, cmap="viridis")
    ax.set_xticks(range(k), names, rotation=45, ha="right")
    ax.set_yticks(range(k), names)
    for i in range(k):
        for j in range(k):
            if i != j and not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}{S[i, j]}", ha="center", va="center",
                        color="white", fontsize=9)
    fig.colorbar(im, ax=ax, label=r"$MMD^2_u$")
    ax.set_title(f"{title}\n(* = significant after Holm correction)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# main
def parse_args():
    p = argparse.ArgumentParser(
        description="Pairwise MMD permutation tests between domains, "
                    "with Holm-Bonferroni correction.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--features-dir", default="dshift_analysis/features/Conch",
                   help="Directory containing <dataset>/*.pt")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="Datasets to analyze. Default: all subdirectories.")
    p.add_argument("--src", type=int, default=None,
                   help="Index of the source domain (optional; requires --tgt)")
    p.add_argument("--tgt", type=int, default=None,
                   help="Index of the target domain (optional; requires --src)")
    p.add_argument("--permutations", "-B", type=int, default=200,
                   help="Number of permutations B")
    p.add_argument("--alpha", type=float, default=0.05,
                   help="Significance level for the Holm correction")
    p.add_argument("--max-samples", type=int, default=0,
                   help="Maximum number of samples per domain (0 = use all samples)")
    p.add_argument("--block-elems", type=int, default=20_000_000,
                   help="Number of kernel-matrix elements evaluated per block "
                        "(about 160 MB per 20M elements). Lower it to reduce peak memory.")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--out", default="dshift_analysis/mmd_results", help="Output directory")
    p.add_argument("--plot", action="store_true", help="Save one heatmap per dataset")
    p.add_argument("--dataset-labels", nargs="+", default=[], metavar="FOLDER=LABEL",
                   help="Dataset names used in the LaTeX table. Default: "
                        + ", ".join(f"{k}={v}" for k, v in DEFAULT_LABELS.items()))
    p.add_argument("--table-order", choices=["pairs", "p"], default="pairs",
                   help="Row order of the LaTeX table: alphabetical domain pairs, "
                        "or ascending p-value")
    p.add_argument("--bottom-rule", choices=["botrule", "bottomrule"], default="botrule",
                   help="Closing rule of the LaTeX table (botrule: Springer sn-jnl template)")
    return p.parse_args()


def main():
    args = parse_args()
    if (args.src is None) != (args.tgt is None):
        sys.exit("--src and --tgt must be used together.")

    rng = np.random.default_rng(args.seed)
    features_dir = Path(args.features_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = args.datasets or sorted(d.name for d in features_dir.iterdir() if d.is_dir())
    if not datasets:
        sys.exit(f"No datasets found in {features_dir}")

    B = args.permutations
    print(f"B = {B}  |  minimum resolvable p-value = 1/B = {1.0 / B:.4f}  |  "
          f"alpha (Holm) = {args.alpha}\n")

    all_rows = []
    for ds in datasets:
        domains = load_domains(features_dir, ds)
        if args.max_samples:
            for d in domains:
                if len(d["X"]) > args.max_samples:
                    d["X"] = d["X"][rng.choice(len(d["X"]), args.max_samples, replace=False)]

        print(f"===== {ds} ({len(domains)} domains) =====")
        for i, d in enumerate(domains):
            print(f"  [{i}] {d['name']}  n={len(d['X'])}")

        if args.src is not None:
            if not (0 <= args.src < len(domains) and 0 <= args.tgt < len(domains)):
                sys.exit(f"Domain index out of range for {ds} (valid range: 0..{len(domains) - 1}).")
            pairs = [(args.src, args.tgt)]
            print("  Note: with --src/--tgt the Holm family contains a single test, "
                  "so the correction has no effect.")
        else:
            pairs = list(itertools.combinations(range(len(domains)), 2))

        rows = []
        for i, j in pairs:
            a, b = domains[i], domains[j]
            t0 = time.time()
            try:
                mmd2u, _, p, r, gamma = mmd_permutation_test(
                    a["X"], b["X"], B, rng, args.block_elems)
            except ValueError as e:
                print(f"  [skipped] {a['name']} vs {b['name']}: {e}")
                continue
            rows.append({"dataset": ds, "domain_a": a["name"], "domain_b": b["name"],
                         "n_a": len(a["X"]), "n_b": len(b["X"]), "gamma": gamma,
                         "mmd2u": mmd2u, "r": r, "p_value": p})
            print(f"  {a['name']} vs {b['name']}: MMD2u={mmd2u:.5f}  r={r}  p={p:.4f}  "
                  f"gamma={gamma:.4g}  [{time.time() - t0:.0f} s]", flush=True)

        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["holm_threshold"] = holm_thresholds(df["p_value"].to_numpy(), args.alpha)
        df["p_holm"] = holm_adjust(df["p_value"].to_numpy())
        df["significant"] = df["p_holm"] <= args.alpha
        all_rows.append(df)

        print(f"\n  Summary for {ds} (family of {len(df)} tests):")
        print(df[["domain_a", "domain_b", "mmd2u", "p_value", "p_holm", "significant"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print()

        if args.plot:
            save_heatmap(df, [d["name"] for d in domains], f"{ds}: pairwise MMD²ᵤ",
                         out_dir / f"{ds}_mmd_heatmap.png")

    if not all_rows:
        sys.exit("No test was computed.")
    result = pd.concat(all_rows, ignore_index=True)
    csv_path = out_dir / "mmd_results.csv"
    result.to_csv(csv_path, index=False)

    labels = dict(DEFAULT_LABELS)
    for item in args.dataset_labels:
        if "=" not in item:
            sys.exit(f"--dataset-labels expects FOLDER=LABEL, got: {item}")
        key, value = item.split("=", 1)
        labels[key] = value
    table = build_latex_table(result, B, args.alpha, labels, args.bottom_rule, args.table_order)
    tex_path = out_dir / "mmd_table.tex"
    tex_path.write_text(table, encoding="utf-8")

    print(f"Results: {csv_path}")
    print(f"LaTeX table: {tex_path}")

if __name__ == "__main__":
    main()
#!/usr/bin/env python
"""
UMAP visualization of domain shift in feature space.

For every dataset, the features of all its domains are embedded jointly (one shared 2-D UMAP
embedding) and each point is colored by the domain it belongs to. Figures can be produced for
all datasets at once (one row or a grid of panels) and/or for each dataset separately, in one or
several file formats.

Input
-----
<data_dir>/<dataset>/*.pt, one file per domain. Each file stores a dictionary that can be
passed to ``DomainData`` (keys such as "name", "features", "labels"). Domains keep the
alphabetical order of their file names.

Output (written to --output_dir)
--------------------------------
umap_<layout>.<format>     combined figure for --layout row / grid
umap_<dataset>.<format>    one figure per dataset for --layout separate
embeddings/<dataset>.npz   cached 2-D embeddings (reused while the data and the UMAP
                           parameters do not change; --recompute forces a new fit)

Examples
--------
# All datasets in the features directory, 2-column grid, PDF and PNG
python umap_vis.py --data_dir dshift_analysis/features/Conch/

# A single dataset
python umap_vis.py --datasets BreastHist --layout separate

# Several datasets, one row, vector PDF with rasterized points
python umap_vis.py --datasets BreastHist ColoHist LungHist ProstateHist \\
    --layout row --formats pdf --rasterize

# Custom panel titles and palette
python umap_vis.py --palette tab10 --titles BreastHist=Breast ColoHist=Colon
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import umap
from matplotlib.patches import Patch

from dshift_analysis.tools.utils import DomainData

# Display names of the dataset folders (override with --titles)
DEFAULT_TITLES = {
    "BreastHist": "Breast",
    "ColoHist": "Colon",
    "LungHist": "Lung",
    "ProstateHist": "Prostate",
}
FORMATS = ["pdf", "png", "svg", "jpg", "tiff", "eps"]
LAYOUTS = ["grid", "row", "separate"]


# ----------------------------------------------------------------- helpers
def _to_numpy(x):
    """Torch tensor or array-like -> numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def clean_domain_name(name):
    """'env_0_BACH' -> 'BACH'."""
    return re.sub(r"^env_\d+_", "", name)


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def resolve_title(dataset, titles):
    """Exact match first, then any key contained in the dataset name, then the name itself."""
    if dataset in titles:
        return titles[dataset]
    for key, value in titles.items():
        if key in dataset:
            return value
    return dataset


def domain_files(folder):
    """Sorted list of the .pt files (one per domain) in a dataset folder."""
    entries = [e for e in os.scandir(folder) if e.name.endswith(".pt")]
    if not entries:
        raise FileNotFoundError(f"No .pt files found in {folder}")
    return sorted(entries, key=lambda e: e.name)


def load_dataset(data_dir, dataset):
    """Load all domains of a dataset as a list of DomainData."""
    entries = domain_files(Path(data_dir) / dataset)
    return [DomainData(**torch.load(e.path, map_location="cpu")) for e in entries]


def domain_labels_of(dg_dataset):
    """Integer domain index of every sample, in the order of the concatenated features."""
    return np.repeat(np.arange(len(dg_dataset)), [len(d.features) for d in dg_dataset])


# ----------------------------------------------------------------- UMAP
def get_umap_features(features, n_neighbors=15, min_dist=0.1, metric="cosine",
                      random_state=42):
    """2-D UMAP embedding of a feature matrix."""
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        random_state=random_state,
        metric=metric,
    )
    return reducer.fit_transform(_to_numpy(features))


# ----------------------------------------------------------------- plotting
def draw_umap(ax, X_umap, domain_labels, domain_names, title=None, palette="Set2",
              point_size=10, edgecolor="k", linewidth=0.05, alpha=1.0, rasterized=False):
    """Scatter plot of a 2-D embedding colored by domain, with a per-panel legend."""
    colors = np.asarray(sns.color_palette(palette, n_colors=len(domain_names)))
    ax.scatter(X_umap[:, 0], X_umap[:, 1], c=colors[domain_labels], s=point_size,
               edgecolor=edgecolor, linewidth=linewidth, alpha=alpha, rasterized=rasterized)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    if title:
        ax.set_title(title)
    handles = [Patch(color=colors[j], label=name) for j, name in enumerate(domain_names)]
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)


def save_figure(fig, path, formats=("png",), dpi=300):
    """
    Save a figure. If `path` has a known extension it is used as is; otherwise one file
    per entry in `formats` is written (path + "." + format). Returns the written paths.
    """
    path = Path(path)
    if path.suffix.lower().lstrip(".") in FORMATS:
        targets = [path]
    else:
        targets = [path.with_name(f"{path.name}.{fmt}") for fmt in formats]
    written = []
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
        written.append(target)
    return written


def plot_separate(embedding, title, plot_kwargs, figsize=None):
    """One figure for a single dataset."""
    _, X_umap, labels, names = embedding
    fig, ax = plt.subplots(figsize=figsize or (6, 5))
    draw_umap(ax, X_umap, labels, names, title=title, **plot_kwargs)
    fig.tight_layout()
    return fig


def plot_combined(embeddings, titles, layout, plot_kwargs, figsize=None):
    """One figure with a panel per dataset: a single row, or a grid with 2 columns."""
    n = len(embeddings)
    if layout == "row":
        rows, cols = 1, n
        default_size = (5 * cols, 5)
    else:
        cols = min(2, n)
        rows = math.ceil(n / cols)
        default_size = (6 * cols, 5 * rows)
    fig, axs = plt.subplots(rows, cols, figsize=figsize or default_size, squeeze=False)
    axs = axs.ravel()
    for ax, (dataset, X_umap, labels, names) in zip(axs, embeddings):
        draw_umap(ax, X_umap, labels, names, title=resolve_title(dataset, titles),
                  **plot_kwargs)
    for ax in axs[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------- library API
def get_umap(dg_dataset, vis=True):
    """
    Independent UMAP embedding of each domain (coordinates are NOT comparable across domains).
    Returns a dict {domain name: embedding}.
    """
    X_umaps = {d.name: get_umap_features(d.features) for d in dg_dataset}

    if vis:
        X_all = np.concatenate(list(X_umaps.values()), axis=0)
        labels = np.repeat(np.arange(len(X_umaps)), [len(x) for x in X_umaps.values()])
        fig, ax = plt.subplots(figsize=(6, 5))
        draw_umap(ax, X_all, labels, list(X_umaps), title="UMAP by domain (independent fits)")
        fig.tight_layout()
        plt.show()

    return X_umaps


def get_umap_global(dg_dataset, output_path=None, vis=True, umap_kwargs=None,
                    plot_kwargs=None):
    """
    Shared UMAP embedding of all domains of a dataset. Returns the embedding of the
    concatenated features (domains in order). If `vis` is True and `output_path` is given,
    the figure is saved there.
    """
    X = np.concatenate([_to_numpy(d.features) for d in dg_dataset], axis=0)
    X_umap = get_umap_features(X, **(umap_kwargs or {}))

    if vis:
        names = [clean_domain_name(d.name) for d in dg_dataset]
        fig, ax = plt.subplots(figsize=(6, 5))
        draw_umap(ax, X_umap, domain_labels_of(dg_dataset), names,
                  title="Global UMAP (shared embedding)", **(plot_kwargs or {}))
        fig.tight_layout()
        if output_path is not None:
            for p in save_figure(fig, output_path):
                print(f"Saved UMAP to {p}")
        plt.close(fig)

    return X_umap


# ----------------------------------------------------------------- embeddings with cache
def embed_dataset(data_dir, dataset, cache_dir, umap_params, recompute=False):
    """
    Shared UMAP embedding of a dataset: (X_umap, domain_labels, domain_names).
    The embedding is cached; the cache is reused only if the UMAP parameters and the
    feature files (name, size, modification time) are unchanged.
    """
    files = domain_files(Path(data_dir) / dataset)
    signature = json.dumps(
        {"umap": umap_params,
         "files": [[e.name, e.stat().st_size, e.stat().st_mtime_ns] for e in files]},
        sort_keys=True)
    cache_path = Path(cache_dir) / f"{dataset}.npz"

    if cache_path.exists() and not recompute:
        with np.load(cache_path, allow_pickle=False) as c:
            if str(c["signature"]) == signature:
                print(f"[{dataset}] using cached embedding ({cache_path})")
                return c["X_umap"], c["domain_labels"], [str(n) for n in c["domain_names"]]

    dg_dataset = load_dataset(data_dir, dataset)
    X = np.concatenate([_to_numpy(d.features) for d in dg_dataset], axis=0)
    print(f"[{dataset}] fitting UMAP on {X.shape[0]} samples x {X.shape[1]} features "
          f"({len(dg_dataset)} domains)")
    X_umap = get_umap_features(X, **umap_params)
    labels = domain_labels_of(dg_dataset)
    names = [clean_domain_name(d.name) for d in dg_dataset]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X_umap=X_umap, domain_labels=labels,
             domain_names=np.array(names), signature=np.array(signature))
    return X_umap, labels, names


# ----------------------------------------------------------------- command line
def parse_args():
    p = argparse.ArgumentParser(
        description="Shared UMAP embeddings of the domains of each dataset, colored by domain.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_dir", default="dshift_analysis/features/Conch/", type=str,
                   help="Directory containing <dataset>/*.pt")
    p.add_argument("--datasets", "--dataset", nargs="+", default=None,
                   help="Datasets to plot. Default: all subdirectories of --data_dir.")
    p.add_argument("--output_dir", default="dshift_analysis/umap_vis", type=str,
                   help="Directory for the figures")
    p.add_argument("--layout", nargs="+", choices=LAYOUTS, default=["grid"],
                   help="grid: one figure, 2 columns; row: one figure, 1 row; "
                        "separate: one figure per dataset. Several can be combined.")
    p.add_argument("--formats", nargs="+", choices=FORMATS, default=["pdf", "png"],
                   help="Output file formats")
    p.add_argument("--dpi", type=int, default=300, help="Resolution of raster formats")
    p.add_argument("--figsize", nargs=2, type=float, default=None, metavar=("W", "H"),
                   help="Figure size in inches. Default: 6x5 per panel (5x5 for --layout row).")
    p.add_argument("--titles", nargs="+", default=[], metavar="FOLDER=TITLE",
                   help="Panel titles. Default: "
                        + ", ".join(f"{k}={v}" for k, v in DEFAULT_TITLES.items()))
    p.add_argument("--palette", default="Set2",
                   help="Seaborn/matplotlib palette name for the domains")
    p.add_argument("--point_size", type=float, default=10, help="Marker size")
    p.add_argument("--edgecolor", default="k", help="Marker edge color")
    p.add_argument("--linewidth", type=float, default=0.05, help="Marker edge width")
    p.add_argument("--alpha", type=float, default=1.0, help="Marker opacity")
    p.add_argument("--rasterize", action="store_true",
                   help="Rasterize the scatter points (smaller vector files)")
    p.add_argument("--style", default="default",
                   help="Matplotlib style, e.g. default, seaborn-v0_8-paper")
    p.add_argument("--n_neighbors", type=int, default=15, help="UMAP n_neighbors")
    p.add_argument("--min_dist", type=float, default=0.1, help="UMAP min_dist")
    p.add_argument("--metric", default="cosine", help="UMAP distance metric")
    p.add_argument("--seed", type=int, default=42, help="UMAP random_state")
    p.add_argument("--cache_dir", default=None,
                   help="Directory for cached embeddings. Default: <output_dir>/embeddings")
    p.add_argument("--recompute", action="store_true",
                   help="Ignore cached embeddings and fit UMAP again")
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "embeddings"

    titles = dict(DEFAULT_TITLES)
    for item in args.titles:
        if "=" not in item:
            sys.exit(f"--titles expects FOLDER=TITLE, got: {item}")
        key, value = item.split("=", 1)
        titles[key] = value

    if not data_dir.is_dir():
        sys.exit(f"Data directory not found: {data_dir}")
    datasets = args.datasets or sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    if not datasets:
        sys.exit(f"No datasets found in {data_dir}")
    missing = [d for d in datasets if not (data_dir / d).is_dir()]
    if missing:
        sys.exit(f"Dataset folder(s) not found in {data_dir}: {', '.join(missing)}")

    umap_params = {"n_neighbors": args.n_neighbors, "min_dist": args.min_dist,
                   "metric": args.metric, "random_state": args.seed}
    embeddings = []
    for dataset in datasets:
        X_umap, labels, names = embed_dataset(data_dir, dataset, cache_dir, umap_params,
                                              args.recompute)
        embeddings.append((dataset, X_umap, labels, names))

    plot_kwargs = {"palette": args.palette, "point_size": args.point_size,
                   "edgecolor": args.edgecolor, "linewidth": args.linewidth,
                   "alpha": args.alpha, "rasterized": args.rasterize}
    figsize = tuple(args.figsize) if args.figsize else None

    with plt.style.context(args.style):
        for layout in dict.fromkeys(args.layout):
            if layout == "separate":
                for embedding in embeddings:
                    title = resolve_title(embedding[0], titles)
                    fig = plot_separate(embedding, title, plot_kwargs, figsize)
                    for path in save_figure(fig, output_dir / f"umap_{slugify(title)}",
                                            args.formats, args.dpi):
                        print(f"Saved {path}")
                    plt.close(fig)
            else:
                fig = plot_combined(embeddings, titles, layout, plot_kwargs, figsize)
                for path in save_figure(fig, output_dir / f"umap_{layout}",
                                        args.formats, args.dpi):
                    print(f"Saved {path}")
                plt.close(fig)


if __name__ == "__main__":
    main()
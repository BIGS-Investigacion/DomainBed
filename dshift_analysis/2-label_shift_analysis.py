import numpy as np
import torch
from dshift_analysis.tools.utils import DomainData
import os
from scipy.spatial.distance import jensenshannon
import argparse

def label_distribution(y, n_classes=None):
    if n_classes is None:
        n_classes = y.max() + 1
    counts = np.bincount(y, minlength=n_classes)
    return counts / counts.sum()

def total_variation(p, q):
    return 0.5 * np.abs(p - q).sum()

def hellinger_distance(p, q):
    return np.sqrt(0.5 * ((np.sqrt(p) - np.sqrt(q)) ** 2).sum())

def label_shift_1vsrest(datasets):
    results = {}

    all_labels = np.concatenate([d.labels.numpy() for d in datasets])
    n_classes = all_labels.max() + 1

    for src in datasets:
        y_src = src.labels.numpy()
        y_rest = np.concatenate([
            d.labels.numpy()
            for d in datasets
            if d.domain != src.domain
        ])

        p = label_distribution(y_src, n_classes)
        q = label_distribution(y_rest, n_classes)

        js = jensenshannon(p, q, base=2.0) ** 2
        tv = total_variation(p, q)
        hell = hellinger_distance(p, q)

        results[src.name] = {
            "JS": js,
            "TV": tv,
            "Hellinger": hell,
        }

        print(
            f"{src.name:15s} | "
            f"JS={js:.4f} | "
            f"TV={tv:.4f} | "
            f"Hellinger={hell:.4f}"
        )

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_dir', default="dshift_analysis/features/Conch/", type=str)
    parser.add_argument('--dataset', default="BreastHist", type=str)
    args = parser.parse_args()

    data_dir = os.path.join(args.data_dir, args.dataset)
    entries = [e for e in os.scandir(data_dir) if e.name.endswith('.pt')]
    entries = sorted(entries, key=lambda e: e.name)
    all_loaded = [torch.load(e.path) for e in entries]
    datasets = [DomainData(**d) for d in all_loaded]

    results = label_shift_1vsrest(datasets)
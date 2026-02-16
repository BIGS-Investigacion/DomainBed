import numpy as np
import umap
import torch
import os
import argparse

import seaborn as sns
import matplotlib.pyplot as plt

from dshift_analysis.tools.utils import DomainData

plt.style.use("seaborn-v0_8-paper")
cmap = plt.get_cmap("Set2")

def get_umap_features(features):

    X = features.clone()

    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        random_state=42,
        metric='cosine'
    )

    X_umap = reducer.fit_transform(X)

    return X_umap

def get_umap(dg_dataset, vis=True):

    X_umaps = {}
    for domain in dg_dataset:
        X_umaps[domain.name] = get_umap_features(domain.features)
    
    if vis:
        plt.figure(figsize=(8, 6))

        for domain_name, X_umap in X_umaps.items():
            plt.scatter(
                X_umap[:, 0],
                X_umap[:, 1],
                s=10,
                alpha=0.7,
                label=domain_name
            )

        plt.xlabel("UMAP-1")
        plt.ylabel("UMAP-2")
        plt.title("UMAP visualization by domain")
        plt.legend()
        plt.tight_layout()
        plt.show()

    return X_umaps

def get_umap_global(dg_dataset, output_path=None, vis=True):
    X = torch.cat([d.features for d in dg_dataset], dim=0)
    X_umap = get_umap_features(X)

    if isinstance(X_umap, torch.Tensor):
        X_umap = X_umap.cpu().numpy()

    splits = np.cumsum([len(d.features) for d in dg_dataset])

    if vis:
        plt.figure(figsize=(8, 6))
        start = 0
        colors = cmap(np.linspace(0, 1, len(dg_dataset)))
        for i, (d, end) in enumerate(zip(dg_dataset, splits)):
            plt.scatter(
                X_umap[start:end, 0],
                X_umap[start:end, 1],
                s=10,
                alpha=0.7,
                label=d.name,
                color=colors[i]
            )
            start = end

        plt.legend()
        plt.title("Global UMAP (shared embedding)")
    
        if output_path is not None:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300)
            print(f"Saved UMAP to {output_path}")

        plt.close()

    return X_umap

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_dir', default="dshift_analysis/features/Conch/", type=str)
    parser.add_argument('--dataset', default="BreastHist", type=str)
    parser.add_argument('--output_dir', default="dshift_analysis/umap_vis", type=str)
    args = parser.parse_args()

    data_dir = os.path.join(args.data_dir, args.dataset)
    output_dir = os.path.join(args.output_dir, args.dataset)
    entries = [e for e in os.scandir(data_dir) if e.name.endswith('.pt')]
    entries = sorted(entries, key=lambda e: e.name)
    all_loaded = [torch.load(e.path) for e in entries]
    dataset = [DomainData(**d) for d in all_loaded]

    get_umap_global(dataset, output_dir)
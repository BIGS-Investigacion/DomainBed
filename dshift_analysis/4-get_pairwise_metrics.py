import torch
import os
import json
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import silhouette_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from scipy.linalg import sqrtm
from scipy.stats import wasserstein_distance


from dshift_analysis.tools.utils import DomainData


def export_dict(dict):
    exp_dict = dict.copy()

    for k,v in exp_dict.items():
        if isinstance(v, np.ndarray):
            exp_dict[k] = v.tolist()

    return exp_dict

def l2_normalize(x, eps=1e-8):
    return x / (x.norm(dim=-1, keepdim=True) + eps)

def sample_balanced(feats, labels, n_samples, replace=False):
    classes = torch.unique(labels)
    per = max(1, n_samples // len(classes))
    parts = []
    for c in classes:
        idx = (labels == c).nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            continue
        if replace:
            sel = idx[torch.randint(0, len(idx), (per,))]
        else:
            perm = torch.randperm(len(idx))
            sel = idx[perm[:min(per, len(idx))]]
        parts.append(feats[sel])
    out = torch.cat(parts, dim=0)
    if out.shape[0] < n_samples:
        add_idx = torch.randint(0, out.shape[0], (n_samples - out.shape[0],))
        out = torch.cat([out, out[add_idx]], dim=0)
    return out[:n_samples]

# ---------- wasserstein distance ----------
def wasserstein_sym(X, Y):
    assert X.shape[1] == Y.shape[1]
    return float(np.mean([
        wasserstein_distance(X[:, k], Y[:, k])
        for k in range(X.shape[1])
    ]))

# ---------- MMD (RBF kernel, unbiased estimator) ----------
def rbf_kernel(X, Y, sigma):
    XX = (X**2).sum(dim=1, keepdim=True)
    YY = (Y**2).sum(dim=1, keepdim=True)
    D2 = XX - 2*X@Y.t() + YY.t()
    K = torch.exp(-D2 / (2 * sigma**2))
    return K

def median_heuristic(X, Y):
    Z = torch.cat([X, Y], dim=0)
    with torch.no_grad():
        n = min(500, Z.shape[0])
        idx = torch.randperm(Z.shape[0])[:n]
        S = Z[idx]
        D2 = ((S.unsqueeze(1) - S.unsqueeze(0))**2).sum(dim=2)
        med = torch.median(D2[D2>0])
    sigma = torch.sqrt(med + 1e-8)
    return float(sigma)

def mmd_rbf(X, Y, sigma=None):
    if sigma is None:
        sigma = median_heuristic(X, Y)
    Kxx = rbf_kernel(X, X, sigma)
    Kyy = rbf_kernel(Y, Y, sigma)
    Kxy = rbf_kernel(X, Y, sigma)
    n = X.shape[0]
    m = Y.shape[0]
    sum_xx = (Kxx.sum() - torch.trace(Kxx)) / (n*(n-1))
    sum_yy = (Kyy.sum() - torch.trace(Kyy)) / (m*(m-1))
    sum_xy = Kxy.sum() / (n*m)
    return float(sum_xx + sum_yy - 2*sum_xy)

# ---------- Fréchet distance (FID-like) ----------
def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean

# ---------- CORAL (covariance difference norm) ----------
def coral_distance(X, Y):
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    cov_x = (Xc.T @ Xc) / (Xc.shape[0]-1)
    cov_y = (Yc.T @ Yc) / (Yc.shape[0]-1)
    diff = cov_x - cov_y
    return float(np.linalg.norm(diff, ord='fro'))

# ---------- main: pairwise metrics entre todos los dominios ----------
def compute_pairwise_domain_metrics(dataset, n_samples=500, normalize_for_cosine=True, repeats=5, balanced=False):

    K = len(dataset)
    names = [d.name for d in dataset]
    D = dataset[0].features.shape[1]

    mmd_mat = np.zeros((K,K))
    fid_mat = np.zeros((K,K))
    coral_mat = np.zeros((K,K))
    wasserstein_mat = np.zeros((K, K))
    tvd_mat = np.zeros((K, K))
    intra_spread = {}
    silhouette_per_domain = {}

    # pairwise computations (averaging over repeats for stochastic sampling)
    for i in range(K):
        for j in range(K):
            if i == j:
                mmd_mat[i,j] = 0.0
                fid_mat[i,j] = 0.0
                coral_mat[i,j] = 0.0
                wasserstein_mat[i, j] = 0.0
                tvd_mat[i, j] = 0.0
                continue
            vals_mmd = []
            vals_fid = []
            vals_coral = []
            vals_wass = []
            for r in range(repeats):
                Ai = dataset[i]
                Aj = dataset[j]
                # sample
                if balanced:
                    Xi = sample_balanced(Ai.features, Ai.labels, n_samples, replace=False)
                    Xj = sample_balanced(Aj.features, Aj.labels, n_samples, replace=False)
                else:
                    idx_i = torch.randperm(Ai.features.shape[0])[:min(n_samples, Ai.features.shape[0])]
                    idx_j = torch.randperm(Aj.features.shape[0])[:min(n_samples, Aj.features.shape[0])]
                    Xi = Ai.features[idx_i]
                    Xj = Aj.features[idx_j]

                # MMD
                vals_mmd.append(mmd_rbf(Xi, Xj))

                # FID: need means and covariance (numpy)
                Xi_np = Xi.cpu().numpy()
                Xj_np = Xj.cpu().numpy()
                mu_i = Xi_np.mean(axis=0)
                mu_j = Xj_np.mean(axis=0)
                cov_i = np.cov(Xi_np, rowvar=False)
                cov_j = np.cov(Xj_np, rowvar=False)
                vals_fid.append(frechet_distance(mu_i, cov_i, mu_j, cov_j))

                # CORAL
                vals_coral.append(coral_distance(Xi_np, Xj_np))

                # Wasserstein
                vals_wass.append(wasserstein_sym(Xi_np, Xj_np))

                # TVD
                if r < 1:
                    labels_i = dataset[i].labels.cpu().numpy()
                    labels_j = dataset[j].labels.cpu().numpy()
                    classes = np.unique(np.concatenate([labels_i, labels_j]))
                    hist_i, _ = np.histogram(labels_i, bins=np.append(classes, classes[-1]+1))
                    hist_j, _ = np.histogram(labels_j, bins=np.append(classes, classes[-1]+1))
                    p = hist_i / hist_i.sum()
                    q = hist_j / hist_j.sum()

                    tvd = 0.5 * np.sum(np.abs(p - q))

            mmd_mat[i,j] = float(np.mean(vals_mmd))
            fid_mat[i,j] = float(np.mean(vals_fid))
            coral_mat[i,j] = float(np.mean(vals_coral))
            wasserstein_mat[i, j] = float(np.mean(vals_wass))
            tvd_mat[i,j] = tvd

    # classifier separability (global multi-class)
    all_feats = np.vstack([d.features.cpu().numpy() for d in dataset])
    all_domains = np.concatenate([np.full((d.features.shape[0],), idx) for idx,d in enumerate(dataset)])

    return {
        "names": names,
        "mmd": mmd_mat,
        "fid": fid_mat,
        "coral": coral_mat,
        "wasserstein": wasserstein_mat,
        "tvd": tvd_mat,
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_dir', default="dshift_analysis/features/Conch/", type=str)
    parser.add_argument('--dataset', default="BreastHist", type=str)
    parser.add_argument('--output_dir', default="dshift_analysis/pairwise_metrics", type=str)
    args = parser.parse_args()

    data_dir = os.path.join(args.data_dir, args.dataset)
    output_file = os.path.join(args.output_dir, args.dataset + '.json')
    entries = [e for e in os.scandir(data_dir) if e.name.endswith('.pt')]
    entries = sorted(entries, key=lambda e: e.name)
    all_loaded = [torch.load(e.path) for e in entries]
    dataset = [DomainData(**d) for d in all_loaded]

    pairwise_dict = compute_pairwise_domain_metrics(dataset,
                                    n_samples=1000,
                                    normalize_for_cosine=False,
                                    repeats=5,
                                    balanced=False)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(export_dict(pairwise_dict), f)
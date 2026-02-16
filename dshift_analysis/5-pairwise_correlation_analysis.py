import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.utils import resample
import json
import os
import argparse

def concatenate_by_datasets(data_dir):

    all_datasets = [i for i in os.scandir(data_dir) if i.is_file() and i.name.endswith('.json')] 
    datasets = {}

    for d in all_datasets:
        with open(d, 'r') as f:
            datasets[d.name.split('.')[0]] = json.load(f)

    # turn lists into arrays
    new_datasets = {k:{} for k in datasets.keys()}
    for d_name, metrics in datasets.items():
        for m_name, val in metrics.items():
            if isinstance(val, list):
                new_datasets[d_name][m_name] = np.array(val)

    return new_datasets

def aggregate_pairwise_to_lodo(pairwise_mat, out_idx, method="mean", weighted=False):
    # pairwise_mat: numpy (K,K), domain_sizes: list length K
    K = pairwise_mat.shape[0]
    train_idx = [i for i in range(K) if i != out_idx]
    vals = pairwise_mat[out_idx, train_idx]
    if method == "mean":
        return vals.mean()
    elif method == "median":
        return np.median(vals)
    elif method == "min":
        return vals.min()
    elif method == "max":
        return vals.max()
    elif method == "concat":
        # if you computed metric vs concatenated earlier, return precomputed single number per out_idx
        raise NotImplementedError
    else:
        raise ValueError("unknown method")

def pw2lodo(datasets):

    for d_name, metrics in datasets.items():
        for m_name, val in metrics.items():
            if len(val.squeeze().shape) > 1:
                lodo_metric = []
                for i in range(val.shape[0]):
                    lodo_metric.append(aggregate_pairwise_to_lodo(val, i))
                datasets[d_name][m_name] = np.array(lodo_metric)

def build_lodo_dataframe(metrics_dict, df_imprv):
    rows = []

    for dataset, data in metrics_dict.items():
        domains = data["names"]

        for i, domain in enumerate(domains):
            row = {
                "Dataset": dataset,
                "Domain": domain,
                "mmd": data["mmd"][i],
                "fid": data["fid"][i],
                "coral": data["coral"][i],
                "wass": data["wasserstein"][i],
                "tvd": data["tvd"][i]
            }
            rows.append(row)

    df_metrics = pd.DataFrame(rows)

    # merge con improvement
    df = df_metrics.merge(
        df_imprv,
        on=["Dataset", "Domain"],
        how="inner"
    )

    return df

def normalize_within_dataset(df, cols, method="rank"):
    df = df.copy()

    for col in cols:
        if method == "zscore":
            df[f"{col}_norm"] = df.groupby("Dataset")[col].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            )
        elif method == "rank":
            df[f"{col}_norm"] = df.groupby("Dataset")[col].rank()
        elif method == "minmax":
            df[f"{col}_norm"] = df.groupby("Dataset")[col].transform(
                lambda x: (x - x.min()) / (x.max() - x.min())
            )
        else:
            raise ValueError("method must be 'zscore' or 'rank'")

    return df

def spearman_analysis(df, metric_norm_col, target_col="Imprv"):
    rho, p = spearmanr(df[metric_norm_col], df[target_col])
    return rho, p

def bootstrap_spearman(df, xcol, ycol="Imprv", n_boot=5000, seed=0):
    rng = np.random.RandomState(seed)
    rhos = []

    for _ in range(n_boot):
        sample = df.sample(len(df), replace=True, random_state=rng)
        rho, _ = spearmanr(sample[xcol], sample[ycol])
        rhos.append(rho)

    rhos = np.array(rhos)
    return {
        "mean": rhos.mean(),
        "ci_low": np.percentile(rhos, 2.5),
        "ci_high": np.percentile(rhos, 97.5),
    }

def stratified_permutation_spearman(
    df,
    xcol,
    ycol="Imprv",
    dataset_col="Dataset",
    n_perm=5000,
    seed=0,
    two_sided=True,
):
    rng = np.random.RandomState(seed)

    rho_obs, _ = spearmanr(df[xcol], df[ycol])

    perm_rhos = []

    datasets = df[dataset_col].unique()

    for _ in range(n_perm):
        df_perm = df.copy()

        for d in datasets:
            idx = df_perm[dataset_col] == d
            df_perm.loc[idx, ycol] = rng.permutation(df_perm.loc[idx, ycol].values)

        rho, _ = spearmanr(df_perm[xcol], df_perm[ycol])
        perm_rhos.append(rho)

    perm_rhos = np.array(perm_rhos)

    if two_sided:
        p_value = (np.sum(np.abs(perm_rhos) >= abs(rho_obs)) + 1) / (n_perm + 1)
    else:
        p_value = (np.sum(perm_rhos >= rho_obs) + 1) / (n_perm + 1)

    return {
        "rho": rho_obs,
        "p_perm": p_value,
        "null_mean": perm_rhos.mean(),
        "null_std": perm_rhos.std(),
    }

def stratified_permutation_test(metric, improvement, dataset_ids, n_perm=10000):
    rho_obs, _ = spearmanr(metric, improvement)

    rhos = []
    for _ in range(n_perm):
        imp_perm = improvement.copy()
        for d in np.unique(dataset_ids):
            idx = np.where(dataset_ids == d)[0]
            imp_perm[idx] = np.random.permutation(imp_perm[idx])
        rho, _ = spearmanr(metric, imp_perm)
        rhos.append(rho)

    rhos = np.array(rhos)
    p_value = (np.sum(np.abs(rhos) >= abs(rho_obs)) + 1) / (n_perm + 1)
    return rho_obs, p_value, rhos


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--data_dir', default="dshift_analysis/pairwise_metrics", type=str)
    parser.add_argument('--domainbed_data', default="dshift_analysis/csv/LoRALP.csv")
    args = parser.parse_args()

    metrics_dict = concatenate_by_datasets(args.data_dir)
    pw2lodo(metrics_dict)
    df_imprv = pd.read_csv(args.domainbed_data)
    df = build_lodo_dataframe(metrics_dict, df_imprv)

    metric_cols = ["mmd", "fid", "wass", "tvd"]
    df = normalize_within_dataset(df, metric_cols, method="minmax")
    no_norm = []

    print("---------- Spearman Correlation ----------")
    for m in metric_cols:
        rho, p = spearman_analysis(df, f"{m}_norm") if m not in no_norm else spearman_analysis(df, f"{m}")
        print(f"{m:>16s} | Spearman ρ = {rho:.3f} | p = {p:.4f}")

    print("---------- Bootstrap Spearman ----------")

    for m in metric_cols:
        stats = bootstrap_spearman(df, f"{m}_norm") if m not in no_norm else bootstrap_spearman(df, f"{m}")
        print(
            f"{m:>16s} | "
            f"ρ = {stats['mean']:.3f} "
            f"[{stats['ci_low']:.3f}, {stats['ci_high']:.3f}]"
        )

    print("---------- Stratified Permutation Spearman ----------")

    for m in metric_cols:
        m_ = m if m in no_norm else f"{m}_norm"
        perm = stratified_permutation_spearman(
            df,
            xcol=m_,
            ycol="Imprv",
            dataset_col="Dataset",
            n_perm=500,
            two_sided=True,
        )
        print(
            f"{m:>16s} | "
            f"ρ = {perm['rho']:.3f} | "
            f"p-val: {perm['p_perm']:.3f}"
        )
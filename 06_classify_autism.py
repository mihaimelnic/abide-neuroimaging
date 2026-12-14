"""Autism vs typical development classification from FreeSurfer morphometry and rs-fMRI connectomes.

Compares random 10-fold cross-validation with leave-one-site-out cross-validation, which tests
whether a model generalises to a scanner/site it has never seen.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_validate, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
RESULTS = HERE / "results"
MIN_SITE_SIZE = 20


def site_standardize(X: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Z-score every feature within each site. Uses no labels, so it cannot leak diagnosis information."""
    X = X.copy()
    for s in np.unique(sites):
        m = sites == s
        X[m] = (X[m] - X[m].mean(axis=0)) / (X[m].std(axis=0) + 1e-8)
    return X


def load_datasets(atlas: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    fs = pd.read_csv(RESULTS / "freesurfer_features.csv")
    fs_cols = [c for c in fs.columns if c.startswith(("thick_", "area_", "vol_", "aseg_", "lh_", "rh_"))]
    fs = fs[fs.anat_qc_pass].dropna(subset=fs_cols)
    out = {}

    conn_file = RESULTS / f"connectomes_{atlas}.npz"
    if conn_file.exists():
        npz = np.load(conn_file)
        conn = pd.DataFrame(npz["edges"], index=npz["SUB_ID"])
        subj = pd.read_csv(RESULTS / f"connectomes_{atlas}_subjects.csv").set_index("SUB_ID")
        both = fs.set_index("SUB_ID").join(conn, how="inner")
        out["rs-fMRI connectome"] = (conn.to_numpy(), subj.DX_GROUP.loc[conn.index].to_numpy(),
                                     subj.SITE_ID.loc[conn.index].to_numpy())
        out["FreeSurfer + connectome"] = (both[fs_cols + list(conn.columns)].to_numpy(dtype=float),
                                          both.DX_GROUP.to_numpy(), both.SITE_ID.to_numpy())
    out = {"FreeSurfer morphometry": (fs[fs_cols].to_numpy(dtype=float), fs.DX_GROUP.to_numpy(),
                                      fs.SITE_ID.to_numpy()), **out}

    filtered = {}
    for name, (X, y, sites) in out.items():
        counts = pd.Series(sites).value_counts()
        keep = np.isin(sites, counts[counts >= MIN_SITE_SIZE].index)
        X, y, sites = X[keep], (y[keep] == 1).astype(int), sites[keep]
        filtered[name] = (site_standardize(X, sites), y, sites)
        print(f"{name:26s} n={len(y):4d}  autism={y.sum():4d}  features={X.shape[1]:6d}  sites={len(np.unique(sites))}")
    return filtered


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="rois_cc200")
    ap.add_argument("--n-permutations", type=int, default=100)
    args = ap.parse_args()

    models = {
        "chance (majority class)": DummyClassifier(strategy="most_frequent"),
        "logistic regression (L2)": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced")),
    }
    cv_schemes = {"10-fold stratified": StratifiedKFold(10, shuffle=True, random_state=0),
                  "leave-one-site-out": LeaveOneGroupOut()}

    rows = []
    datasets = load_datasets(args.atlas)
    for data_name, (X, y, sites) in datasets.items():
        for cv_name, cv in cv_schemes.items():
            for model_name, model in models.items():
                groups = sites if isinstance(cv, LeaveOneGroupOut) else None
                res = cross_validate(model, X, y, groups=groups, cv=cv, n_jobs=-1,
                                     scoring=["balanced_accuracy", "roc_auc"])
                rows.append({"features": data_name, "cv": cv_name, "model": model_name,
                             "balanced_accuracy": res["test_balanced_accuracy"].mean(),
                             "balanced_accuracy_sd": res["test_balanced_accuracy"].std(),
                             "roc_auc": np.nanmean(res["test_roc_auc"])})
                print(f"{data_name:26s} | {cv_name:20s} | {model_name:26s} | "
                      f"bal.acc {rows[-1]['balanced_accuracy']:.3f} +/- {rows[-1]['balanced_accuracy_sd']:.3f} | "
                      f"AUC {rows[-1]['roc_auc']:.3f}")

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS / "classification_results.csv", index=False)

    if args.n_permutations:
        perm_rows = []
        for data_name, (X, y, sites) in datasets.items():
            score, _, p = permutation_test_score(models["logistic regression (L2)"], X, y, groups=sites,
                                                 cv=LeaveOneGroupOut(), scoring="balanced_accuracy",
                                                 n_permutations=args.n_permutations, n_jobs=-1, random_state=0)
            perm_rows.append({"features": data_name, "balanced_accuracy": score, "p_value": p})
            print(f"Permutation test ({data_name}, leave-one-site-out): bal.acc={score:.3f}, p={p:.4f}")
        pd.DataFrame(perm_rows).to_csv(RESULTS / "permutation_tests.csv", index=False)

    plot = results[results.model != "chance (majority class)"]
    g = sns.catplot(data=plot, x="features", y="balanced_accuracy", hue="cv", kind="bar", height=4.5, aspect=1.6)
    g.ax.axhline(0.5, color="k", ls="--", lw=1, label="chance")
    g.ax.set(ylim=(0.4, 0.8), xlabel="", ylabel="balanced accuracy", title="Autism vs TD classification (ABIDE I)")
    g.savefig(RESULTS / "classification_results.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
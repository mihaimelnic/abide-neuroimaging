"""Resting-state fMRI functional connectomes from the ABIDE Preprocessed (C-PAC) release.

Downloads regional time series (CC200 atlas, band-pass filtered, no global signal regression),
removes high-motion subjects and computes one Fisher-z correlation connectome per subject.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nilearn import datasets
from nilearn.connectome import ConnectivityMeasure

HERE = Path(__file__).parent
DATA, RESULTS = HERE / "data", HERE / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="rois_cc200", choices=["rois_cc200", "rois_aal", "rois_ho", "rois_cc400"])
    ap.add_argument("--max-fd", type=float, default=0.2, help="exclude subjects with mean framewise displacement above this (mm)")
    ap.add_argument("--n-subjects", type=int, default=None, help="limit download for a quick test")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    abide = datasets.fetch_abide_pcp(data_dir=str(DATA / "nilearn"), pipeline="cpac", band_pass_filtering=True,
                                     global_signal_regression=False, derivatives=[args.atlas],
                                     quality_checked=True, n_subjects=args.n_subjects, verbose=1)
    pheno = pd.DataFrame(abide.phenotypic)
    series = abide[args.atlas]

    # Some subjects have ROIs with no signal (outside the field of view); drop them.
    keep = (pheno.func_mean_fd <= args.max_fd).to_numpy() & np.array([np.all(ts.std(axis=0) > 0) for ts in series])
    series = [ts for ts, k in zip(series, keep) if k]
    pheno = pheno[keep].reset_index(drop=True)
    print(f"{len(series)} subjects after motion (mean FD <= {args.max_fd} mm) and signal checks")

    conn = ConnectivityMeasure(kind="correlation", vectorize=True, discard_diagonal=True)
    edges = np.arctanh(np.clip(conn.fit_transform(series), -0.999999, 0.999999))

    np.savez_compressed(RESULTS / f"connectomes_{args.atlas}.npz", edges=edges.astype(np.float32),
                        SUB_ID=pheno.SUB_ID.to_numpy())
    pheno[["SUB_ID", "FILE_ID", "SITE_ID", "DX_GROUP", "AGE_AT_SCAN", "SEX", "func_mean_fd"]].to_csv(
        RESULTS / f"connectomes_{args.atlas}_subjects.csv", index=False)

    n_rois = series[0].shape[1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    mats = []
    for label, dx in [("Autism", 1), ("Typical development", 2)]:
        mean_edges = edges[(pheno.DX_GROUP == dx).to_numpy()].mean(axis=0)
        mat = np.zeros((n_rois, n_rois))
        mat[np.tril_indices(n_rois, -1)] = mean_edges
        mats.append(mat + mat.T)
    for ax, mat, title, lim in [(axes[0], mats[0], "Autism (mean z)", 1), (axes[1], mats[1], "TD (mean z)", 1),
                                (axes[2], mats[0] - mats[1], "Autism - TD", 0.15)]:
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Group-average functional connectomes ({args.atlas}, {n_rois} ROIs)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"group_connectomes_{args.atlas}.png", dpi=150)
    print(f"Saved results/connectomes_{args.atlas}.npz ({edges.shape[1]} edges per subject)")


if __name__ == "__main__":
    main()

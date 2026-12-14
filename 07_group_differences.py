"""Region-wise group differences in cortical thickness and subcortical volume (autism vs TD).

For each region: feature ~ diagnosis + age + age^2 + sex + site (+ intracranial volume for volumes),
with Benjamini-Hochberg FDR correction across regions. If FreeSurfer is installed, the thickness
effect sizes are also projected onto the fsaverage inflated surface.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def region_tests(df: pd.DataFrame, cols: list[str], extra_covariate: str = "") -> pd.DataFrame:
    rows = []
    n_asd, n_td = (df.autism == 1).sum(), (df.autism == 0).sum()
    for col in cols:
        d = df.rename(columns={col: "y"})
        formula = "y ~ autism + age + I(age**2) + C(sex) + C(site)" + (f" + {extra_covariate}" if extra_covariate else "")
        fit = smf.ols(formula, data=d).fit()
        t = fit.tvalues["autism"]
        rows.append({"region": col, "beta": fit.params["autism"], "t": t, "p": fit.pvalues["autism"],
                     "cohens_d": t * np.sqrt(1 / n_asd + 1 / n_td)})
    res = pd.DataFrame(rows)
    res["p_fdr"] = multipletests(res.p, method="fdr_bh")[1]
    return res.sort_values("p")


def plot_effects(res: pd.DataFrame, title: str, path: Path, top: int = 20) -> None:
    sub = res.head(top).iloc[::-1]
    colors = ["tab:red" if q < 0.05 else "tab:gray" for q in sub.p_fdr]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(sub) + 1.2))
    ax.barh(sub.region, sub.cohens_d, color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="Cohen's d (autism - TD); red = FDR q < 0.05", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_on_fsaverage(res: pd.DataFrame) -> None:
    fs_home = os.environ.get("FREESURFER_HOME")
    if not fs_home:
        print("FREESURFER_HOME not set - skipping surface plot.")
        return
    import nibabel as nib
    from nilearn import plotting

    fsavg = Path(fs_home) / "subjects" / "fsaverage"
    d = res.set_index("region").cohens_d
    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "3d"}, figsize=(10, 4))
    for ax, hemi in zip(axes, ("lh", "rh")):
        labels, _, names = nib.freesurfer.read_annot(fsavg / "label" / f"{hemi}.aparc.annot")
        lut = np.array([d.get(f"thick_{hemi}_{n.decode()}", 0.0) for n in names])
        texture = np.where(labels >= 0, lut[labels], 0.0)
        plotting.plot_surf_stat_map(str(fsavg / "surf" / f"{hemi}.inflated"), texture, hemi="left" if hemi == "lh" else "right",
                                    bg_map=str(fsavg / "surf" / f"{hemi}.sulc"), cmap="RdBu_r", vmax=0.3,
                                    axes=ax, colorbar=hemi == "rh", title=hemi)
    fig.suptitle("Cortical thickness effect size (Cohen's d, autism - TD)")
    fig.savefig(RESULTS / "thickness_effects_fsaverage.png", dpi=150)
    plt.close(fig)


def main() -> None:
    fs = pd.read_csv(RESULTS / "freesurfer_features.csv")
    fs = fs[fs.anat_qc_pass].copy()
    fs = fs.assign(autism=(fs.DX_GROUP == 1).astype(int), age=fs.AGE_AT_SCAN, sex=fs.SEX, site=fs.SITE_ID,
                   icv=fs.aseg_ICV / 1e6)
    print(f"n = {len(fs)} (autism {fs.autism.sum()}, TD {(1 - fs.autism).sum()})")

    thick = [c for c in fs.columns if c.startswith("thick_")]
    vols = [c for c in fs.columns if c.startswith("vol_")]
    res_thick = region_tests(fs, thick)
    res_vol = region_tests(fs, vols, extra_covariate="icv")
    res_thick.to_csv(RESULTS / "group_differences_thickness.csv", index=False)
    res_vol.to_csv(RESULTS / "group_differences_subcortical.csv", index=False)
    print("Top thickness effects:\n", res_thick.head(10).round(4).to_string(index=False))
    print("\nSubcortical volume effects:\n", res_vol.round(4).to_string(index=False))

    plot_effects(res_thick, "Cortical thickness: autism vs TD", RESULTS / "group_differences_thickness.png")
    plot_effects(res_vol, "Subcortical volume: autism vs TD", RESULTS / "group_differences_subcortical.png")
    plot_on_fsaverage(res_thick)


if __name__ == "__main__":
    main()
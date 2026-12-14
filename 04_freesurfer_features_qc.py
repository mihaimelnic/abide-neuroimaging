"""Build the FreeSurfer feature table and run quality control / reproducibility checks.

1. Parses the ABIDE FreeSurfer 5.1 stats into results/freesurfer_features.csv.
2. If you ran 02_run_recon_all.sh: renders QC slices of your segmentations and compares
   your FreeSurfer 7 measures with the ABIDE FreeSurfer 5.1 measures of the same subjects.
3. If you ran 03_fsl_bet_fast.sh: compares FSL FAST grey matter volume with FreeSurfer.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fsparse import parse_subject

HERE = Path(__file__).parent
DATA, RESULTS = HERE / "data", HERE / "results"
PHENO_COLS = ["SUB_ID", "FILE_ID", "SITE_ID", "DX_GROUP", "AGE_AT_SCAN", "SEX", "FIQ",
              "func_mean_fd", "anat_qc_pass"]


def build_abide_table() -> pd.DataFrame:
    pheno = pd.read_csv(DATA / "phenotypes.csv")
    pheno = pheno[pheno.FILE_ID != "no_filename"].copy()
    pheno["anat_qc_pass"] = ~(pheno[["qc_rater_1", "qc_anat_rater_2", "qc_anat_rater_3"]] == "fail").any(axis=1)
    rows = []
    for fid in pheno.FILE_ID:
        stats = DATA / "freesurfer_abide" / fid / "stats"
        try:
            rows.append({"FILE_ID": fid, **parse_subject(stats)})
        except (FileNotFoundError, ValueError, IndexError) as e:
            print(f"  skipping {fid}: {e}")
    feats = pd.DataFrame(rows)
    table = pheno[PHENO_COLS].merge(feats, on="FILE_ID")
    table.to_csv(RESULTS / "freesurfer_features.csv", index=False)
    print(f"freesurfer_features.csv: {len(table)} subjects x {feats.shape[1] - 1} features "
          f"({table.anat_qc_pass.sum()} pass QC)")
    return table


def qc_images(own_dir: Path) -> None:
    from nilearn import plotting
    import nibabel as nib

    out = RESULTS / "qc"
    out.mkdir(exist_ok=True)
    subjects = [p for p in own_dir.iterdir()
                if p.name != "fsaverage" and (p / "mri" / "aparc+aseg.mgz").exists()]
    for subj in sorted(subjects):
        t1 = nib.load(subj / "mri" / "T1.mgz")
        seg = nib.load(subj / "mri" / "aparc+aseg.mgz")
        display = plotting.plot_roi(seg, bg_img=t1, display_mode="ortho", cmap="nipy_spectral",
                                    alpha=0.35, title=f"{subj.name} aparc+aseg")
        display.savefig(out / f"{subj.name}_aparc_aseg.png")
        display.close()
    print(f"QC images written to {out}")


def compare_own_vs_abide(own_dir: Path, abide: pd.DataFrame) -> None:
    rows = []
    for subj in sorted(own_dir.iterdir()):
        if subj.name in set(abide.FILE_ID) and (subj / "scripts" / "recon-all.done").exists():
            rows.append({"FILE_ID": subj.name, **parse_subject(subj / "stats")})
    if not rows:
        return
    own = pd.DataFrame(rows).set_index("FILE_ID")
    ref = abide.set_index("FILE_ID").loc[own.index]
    thick = [c for c in own.columns if c.startswith("thick_") and c in ref.columns]
    vols = [c for c in own.columns if c.startswith("vol_") and c in ref.columns]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    summary = []
    for ax, cols, label in [(axes[0], thick, "regional cortical thickness (mm)"),
                            (axes[1], vols, "subcortical volume (mm$^3$)")]:
        x, y = ref[cols].to_numpy().ravel(), own[cols].to_numpy().ravel()
        r = np.corrcoef(x, y)[0, 1]
        ax.scatter(x, y, s=6, alpha=0.5)
        lim = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlabel="ABIDE FreeSurfer 5.1", ylabel="own FreeSurfer 7", title=f"{label}\nr = {r:.3f}")
        summary.append({"measure": label, "pearson_r": r, "mean_diff_own_minus_abide": float(np.mean(y - x))})
    fig.tight_layout()
    fig.savefig(RESULTS / "reproducibility_fs7_vs_fs51.png", dpi=150)
    pd.DataFrame(summary).to_csv(RESULTS / "reproducibility_fs7_vs_fs51.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))

    fsl_csv = DATA / "fsl" / "fsl_volumes.csv"
    if fsl_csv.exists():
        fsl = pd.read_csv(fsl_csv).set_index("subject").join(own[["aseg_TotalGrayVol", "aseg_CorticalWhiteMatterVol"]])
        fsl.to_csv(RESULTS / "fsl_vs_freesurfer_volumes.csv")
        print("\nFSL FAST vs FreeSurfer volumes (mm^3):\n", fsl.round(0).to_string())


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    abide = build_abide_table()
    own_dir = DATA / "freesurfer_own"
    if own_dir.exists() and any(own_dir.iterdir()):
        qc_images(own_dir)
        compare_own_vs_abide(own_dir, abide)
    else:
        print("No own recon-all outputs found (run 02_run_recon_all.sh) - skipping QC/reproducibility.")


if __name__ == "__main__":
    main()

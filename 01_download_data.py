from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

S3 = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative"
PHENO_URL = f"{S3}/Phenotypic_V1_0b_preprocessed1.csv"
FS_FILES = ("aseg.stats", "lh.aparc.stats", "rh.aparc.stats")
DATA = Path(__file__).parent / "data"


def fetch(url: str, dest: Path, attempts: int = 6) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200:
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                return True
            if r.status_code in (403, 404):
                return False
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    print(f"  giving up on {url}")
    return False


def load_phenotypes() -> pd.DataFrame:
    dest = DATA / "phenotypes.csv"
    fetch(PHENO_URL, dest)
    pheno = pd.read_csv(dest)
    pheno = pheno[pheno.FILE_ID != "no_filename"].copy()
    pheno["site_dir"] = pheno.FILE_ID.str.rsplit("_", n=1).str[0]
    # Exclude scans that any rater flagged as an anatomical QC failure.
    anat_fail = (pheno[["qc_rater_1", "qc_anat_rater_2", "qc_anat_rater_3"]] == "fail").any(axis=1)
    pheno["anat_qc_pass"] = ~anat_fail
    return pheno


def download_fs_stats(pheno: pd.DataFrame, workers: int) -> None:
    jobs = [(f"{S3}/Outputs/freesurfer/5.1/{fid}/stats/{f}", DATA / "freesurfer_abide" / fid / "stats" / f)
            for fid in pheno.FILE_ID for f in FS_FILES]
    with ThreadPoolExecutor(workers) as pool:
        ok = list(pool.map(lambda j: fetch(*j), jobs))
    print(f"FreeSurfer stats: {sum(ok)}/{len(jobs)} files downloaded")


def download_raw_t1(pheno: pd.DataFrame, n: int, site: str) -> None:
    subset = pheno[pheno.anat_qc_pass & (pheno.site_dir == site)]
    # Balance diagnosis groups (1 = autism, 2 = typical development).
    picked = pd.concat([g.head((n + 1) // 2) for _, g in subset.groupby("DX_GROUP")]).head(n)
    for _, s in picked.iterrows():
        sub = f"sub-{int(s.SUB_ID):07d}"
        url = f"{S3}/RawDataBIDS/{s.site_dir}/{sub}/anat/{sub}_T1w.nii.gz"
        dest = DATA / "raw_t1" / f"{s.FILE_ID}_T1w.nii.gz"
        print(("ok   " if fetch(url, dest) else "FAIL ") + str(dest.name))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-raw-t1", type=int, default=0, help="number of raw T1w scans to download")
    ap.add_argument("--site", default="Pitt", help="ABIDE site to take raw T1w scans from")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    pheno = load_phenotypes()
    print(f"{len(pheno)} subjects with FreeSurfer outputs, {pheno.anat_qc_pass.sum()} pass anatomical QC")
    download_fs_stats(pheno, args.workers)
    if args.n_raw_t1:
        download_raw_t1(pheno, args.n_raw_t1, args.site)


if __name__ == "__main__":
    main()
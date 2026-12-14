#!/usr/bin/env bash
# FSL skull stripping (BET) and tissue segmentation (FAST) on the raw T1w scans,
# producing an independent estimate of grey/white matter volume to compare against FreeSurfer.
# Requires FSL ($FSLDIR set). Usage: bash 03_fsl_bet_fast.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/data/fsl"
mkdir -p "$OUT"
: "${FSLDIR:?FSLDIR is not set - install FSL first}"

echo "subject,csf_mm3,gm_mm3,wm_mm3" > "$OUT/fsl_volumes.csv"
for t1 in "$HERE"/data/raw_t1/*_T1w.nii.gz; do
  subj="$(basename "$t1" _T1w.nii.gz)"
  d="$OUT/$subj"; mkdir -p "$d"
  echo "[fsl] $subj"
  fslreorient2std "$t1" "$d/T1_std"
  robustfov -i "$d/T1_std" -r "$d/T1_fov" > /dev/null
  bet "$d/T1_fov" "$d/T1_brain" -R -f 0.4
  fast -t 1 -n 3 -o "$d/fast" "$d/T1_brain"
  # pve_0 = CSF, pve_1 = GM, pve_2 = WM. Tissue volume = (volume of non-zero voxels) * (mean partial volume).
  vols=()
  for k in 0 1 2; do
    vols+=("$(fslstats "$d/fast_pve_$k" -V -M | awk '{printf "%.1f", $2 * $3}')")
  done
  echo "$subj,${vols[0]},${vols[1]},${vols[2]}" >> "$OUT/fsl_volumes.csv"
  slicer "$d/T1_brain" "$d/fast_seg" -a "$d/qc_bet_fast.png"
done
echo "Wrote $OUT/fsl_volumes.csv"

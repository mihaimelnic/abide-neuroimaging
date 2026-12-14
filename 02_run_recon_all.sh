set -euo pipefail

N_PARALLEL=${1:-1}
THREADS=${2:-4}
HERE="$(cd "$(dirname "$0")" && pwd)"
export SUBJECTS_DIR="$HERE/data/freesurfer_own"
mkdir -p "$SUBJECTS_DIR" "$HERE/logs"

: "${FREESURFER_HOME:?FREESURFER_HOME is not set - source \$FREESURFER_HOME/SetUpFreeSurfer.sh first}"
[[ -f "$FREESURFER_HOME/license.txt" || -n "${FS_LICENSE:-}" ]] \
  || { echo "No FreeSurfer license found (get one free at https://surfer.nmr.mgh.harvard.edu/registration.html)"; exit 1; }

run_one() {
  local t1="$1" subj
  subj="$(basename "$t1" _T1w.nii.gz)"
  if [[ -f "$SUBJECTS_DIR/$subj/scripts/recon-all.done" ]]; then
    echo "[skip] $subj already done"; return
  fi
  # recon-all -i refuses to overwrite an existing subject, so clear out a previous failed/aborted run.
  if [[ -d "$SUBJECTS_DIR/$subj" ]]; then
    echo "[clean] removing incomplete previous run of $subj"
    rm -rf "${SUBJECTS_DIR:?}/$subj"
  fi
  echo "[start] $subj $(date +%H:%M)"
  recon-all -s "$subj" -i "$t1" -all -openmp "$THREADS" > "$HERE/logs/recon_$subj.log" 2>&1 \
    && echo "[done]  $subj $(date +%H:%M)" \
    || echo "[FAIL]  $subj - see logs/recon_$subj.log"
}
export -f run_one
export HERE THREADS

ls "$HERE"/data/raw_t1/*_T1w.nii.gz | xargs -P "$N_PARALLEL" -I{} bash -c 'run_one "$@"' _ {}
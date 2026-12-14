# Brain structure and functional connectivity in autism (ABIDE I)

**Author:** Mihăiță Nicușor Melnic — MSc Artificial Intelligence, Vrije Universiteit Amsterdam

A neuroimaging project built on the open [ABIDE I](http://fcon_1000.projects.nitrc.org/indi/abide/) dataset
(1,035 participants, autistic and typically developing, from 20 international sites). It combines:

- **FreeSurfer 8.2** cortical reconstructions with manual quality control in Freeview,
- a **reproducibility check** of reconstructions against the FreeSurfer 5.1 outputs released by ABIDE,
- **FSL** skull stripping and tissue segmentation (BET, FAST) as an independent comparison,
- **resting-state fMRI functional connectomes** (200 regions, CC200 atlas),
- **machine learning** (autism vs. typical development) evaluated on scanners the model has never seen,
- **region-wise group comparisons** of cortical thickness and subcortical volumes.

It follows up on an earlier course project (CNN skin-cancer classification), moving from 2D images to 3D brain MRI,
and from plain accuracy to site-aware validation on a multi-site clinical dataset.

## Key findings

- FreeSurfer 8.2 reconstructions reproduce the regional thickness pattern of the ABIDE FreeSurfer 5.1 release
  (r = 0.92) but give **systematically thinner cortex (−0.18 mm)**, an offset as large as typical autism effects.
- FSL and FreeSurfer agree on grey matter volume (±4%) but differ on white matter (10–15%), because the two tools
  use **different anatomical definitions**.
- **Functional connectivity predicts diagnosis on unseen scanners** (balanced accuracy 0.70, AUC 0.75); anatomy
  carries a weaker but significant signal (0.56). Both are above chance in permutation tests (p < 0.01).
- Group differences are **small and distributed** (|d| < 0.3); only enlarged lateral ventricles survive FDR correction.

## Pipeline

| Step | Script | Tools | What it does |
|---|---|---|---|
| 1 | `01_download_data.py` | Python | Phenotypes, ABIDE FreeSurfer stats for all subjects, raw T1w scans |
| 2 | `02_run_recon_all.sh` | FreeSurfer | Full cortical reconstruction (`recon-all`) |
| 3 | `03_fsl_bet_fast.sh` | FSL | Skull stripping (BET), tissue segmentation (FAST), QC images |
| 4 | `04_freesurfer_features_qc.py` | nibabel, nilearn | Feature table, QC overlays, own FreeSurfer vs ABIDE, FSL vs FreeSurfer |
| 5 | `05_rsfmri_connectomes.py` | nilearn | Motion filtering and functional connectomes from preprocessed rs-fMRI |
| 6 | `06_classify_autism.py` | scikit-learn | Autism vs TD classification: 10-fold vs leave-one-site-out CV, permutation tests |
| 7 | `07_group_differences.py` | statsmodels, nilearn | Region-wise effects with covariates and FDR, projected on fsaverage |

`fsparse.py` is a helper module that parses FreeSurfer `aseg.stats` / `aparc.stats` files (FreeSurfer 5.x–8.x).

## Results

### 1. FreeSurfer reconstructions and quality control

Four T1-weighted scans from the Pitt site (2 autistic, 2 typically developing participants) were reconstructed
with FreeSurfer 8.2.0 (`recon-all -all`, ~1.2–1.5 h per subject on Apple Silicon). Every reconstruction was
inspected in Freeview (white surface in yellow, pial surface in red), with attention to the temporal lobes and
orbitofrontal cortex, where skull-stripping and segmentation errors are most common.

| Subject | Group | Visual QC |
|---|---|---|
| Pitt_0050003 | autism | OK |
| Pitt_0050004 | autism | OK |
| Pitt_0050030 | TD | OK |
| Pitt_0050031 | TD | Lower grey/white contrast and more noise; surfaces acceptable |

<p align="center">
  <img src="results/freeview_qc_Pitt_0050003.png" width="48%" alt="Freeview QC: white (yellow) and pial (red) surfaces">
  <img src="results/freeview_thickness_3d_Pitt_0050003.png" width="48%" alt="Cortical thickness on the left pial surface">
</p>
<p align="center"><em>Left: white (yellow) and pial (red) surfaces on the T1 scan. Right: cortical thickness on the left hemisphere (Pitt_0050003).</em></p>

<p align="center">
  <img src="results/Pitt_0050003_aparc_aseg.png" width="80%" alt="aparc+aseg segmentation">
</p>
<p align="center"><em>Desikan-Killiany cortical parcellation and subcortical segmentation (aparc+aseg).</em></p>

### 2. Reproducibility: FreeSurfer 8.2 (own) vs FreeSurfer 5.1 (ABIDE release)

| Subject | r (68 regional thickness values) | Mean thickness difference (own − ABIDE) |
|---|---|---|
| Pitt_0050003 | 0.896 | −0.195 mm |
| Pitt_0050004 | 0.927 | −0.221 mm |
| Pitt_0050030 | 0.937 | −0.050 mm |
| Pitt_0050031 | 0.943 | −0.248 mm |
| **All (thickness)** | **0.917** | **−0.178 mm** |
| **All (subcortical volumes)** | **0.949** | **+58 mm³** |

The regional pattern is well reproduced, but FreeSurfer 8 gives systematically thinner cortex than 5.1.
The offset varies between subjects (−0.05 to −0.25 mm) and is about as large as the group effects
reported in autism (Cohen's d ≈ 0.1–0.3). Pipeline-version effects therefore cannot be corrected with a
simple constant: all data in a study should be processed with the same software version. The scan flagged
during QC showed the largest offset, although its regional pattern was preserved. With four subjects this is
an observation, not a conclusion.

<p align="center">
  <img src="results/reproducibility_fs7_vs_fs51.png" width="80%" alt="Own FreeSurfer 8.2 vs ABIDE FreeSurfer 5.1">
</p>

### 3. FSL BET/FAST vs FreeSurfer

Tissue volumes (mm³) from FSL FAST (on BET-skull-stripped T1) compared with FreeSurfer 8.2:

| Subject | GM (FSL) | GM (FreeSurfer) | WM (FSL) | WM (FreeSurfer, cerebral) |
|---|---|---|---|---|
| Pitt_0050003 | 721,592 | 691,189 | 598,098 | 518,156 |
| Pitt_0050004 | 749,391 | 754,558 | 571,479 | 518,063 |
| Pitt_0050030 | 709,993 | 733,703 | 563,906 | 513,428 |
| Pitt_0050031 | 782,110 | 769,361 | 555,100 | 485,694 |

Grey matter agrees within ±4%. White matter is 10–15% larger in FSL, because FAST classifies all white matter
in the image (including cerebellum and brainstem), whereas FreeSurfer reports cerebral white matter only.
Before comparing tools, it matters that they measure the same anatomical definition.

<p align="center">
  <img src="results/fsl_qc_Pitt_0050003.png" width="80%" alt="FSL BET and FAST segmentation">
</p>

### 4. Autism vs TD classification

Logistic regression (L2), features z-scored within site; balanced accuracy averaged across folds;
permutation tests with 100 label shuffles (lowest possible p = 0.0099).

| Features | n | 10-fold | Leave-one-site-out | AUC (leave-site-out) | Permutation p |
|---|---|---|---|---|---|
| FreeSurfer morphometry (163) | 878 | 0.559 | 0.563 | 0.589 | 0.0099 |
| rs-fMRI connectome (19,900 edges) | 738 | 0.672 | 0.700 | 0.746 | 0.0099 |
| Combined | 735 | 0.673 | 0.695 | 0.744 | 0.0099 |

Functional connectivity carries much more diagnostic information than anatomy (0.70 vs 0.56 balanced accuracy on
unseen sites), and adding anatomy to the connectome does not improve performance. Leave-one-site-out performance
is not lower than random 10-fold CV, which suggests that the site-wise standardisation removes most scanner
effects; the variability across held-out sites (± 0.07–0.09) shows that performance still depends on the site.
These results are in line with previous ABIDE studies (e.g. Abraham et al., 2017).

<p align="center">
  <img src="results/classification_results.png" width="80%" alt="Classification results">
</p>
<p align="center">
  <img src="results/group_connectomes_rois_cc200.png" width="100%" alt="Group-average functional connectomes">
</p>
<p align="center"><em>Group-average functional connectomes (Fisher z) for autism and TD, and their difference.</em></p>

### 5. Group differences

Group differences were small (|d| < 0.3). Enlarged lateral ventricles in autism survived FDR correction
(left d = 0.28, q < 0.001; right d = 0.23, q = 0.006); cortical thickness differences (mainly occipital and
frontal, d ≈ 0.2) did not. This matches large-scale studies (ENIGMA-ASD, van Rooij et al., 2018), which report
subtle, distributed differences rather than a single "autism brain marker".

<p align="center">
  <img src="results/thickness_effects_fsaverage.png" width="80%" alt="Cortical thickness effect sizes on fsaverage">
</p>
<p align="center">
  <img src="results/group_differences_thickness.png" width="48%" alt="Cortical thickness effects">
  <img src="results/group_differences_subcortical.png" width="48%" alt="Subcortical volume effects">
</p>

## Methodological choices

- **Leave-one-site-out cross-validation.** ABIDE pools 20 scanners. Random k-fold puts every site in both
  training and test sets, so a model can partly learn scanner signatures; held-out sites give an honest
  estimate of generalisation.
- **Site-wise standardisation** of features as simple harmonisation. It uses no diagnostic labels, so no leakage.
  ComBat is the natural next step.
- **Balanced accuracy and ROC AUC** instead of accuracy, because the groups are unequal in size.
- **Permutation tests** (100 label shuffles) to test performance against chance.
- **Quality control:** ABIDE scans failed by any of the three ABIDE raters are excluded; rs-fMRI scans with mean
  framewise displacement > 0.2 mm are excluded; own reconstructions are visually inspected.
- **Covariates** for group comparisons: age, age², sex, site, and intracranial volume for volumes;
  Benjamini–Hochberg FDR across regions.

## How to run

### Requirements
- Python 3.10+: `pip install -r requirements.txt`
- [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall) 7.x or 8.x with a (free) license
- [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/install/index)

### macOS setup (FreeSurfer 8.2.0, Apple Silicon)
```bash
# install the FreeSurfer .pkg, then:
sudo cp ~/Downloads/license.txt /Applications/freesurfer/8.2.0/
echo 'export FREESURFER_HOME=/Applications/freesurfer/8.2.0' >> ~/.zshrc
echo 'source $FREESURFER_HOME/SetUpFreeSurfer.sh' >> ~/.zshrc
source ~/.zshrc && recon-all -version

# FSL
curl -Ls https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/releases/getfsl.sh | sh -s
```

### Run
```bash
python 01_download_data.py --n-raw-t1 4
caffeinate -i bash 02_run_recon_all.sh 1 4   # one subject at a time (SynthStrip needs a lot of RAM)
bash 03_fsl_bet_fast.sh
python 04_freesurfer_features_qc.py
python 05_rsfmri_connectomes.py
python 06_classify_autism.py                 # ~15 min with 100 permutations
python 07_group_differences.py
```

Data are downloaded to `data/` and outputs written to `results/`. Neither is tracked in git.
ABIDE data are subject to the [ABIDE data usage terms](http://fcon_1000.projects.nitrc.org/indi/abide/).

## Next steps
- Diffusion MRI: FSL `eddy` + `dtifit` and MRtrix3 tractography on an open DWI dataset to build structural
  connectomes and relate them to the functional ones.
- Normative modelling of individual deviations, focusing on neurodiversity rather than group means.
- Tangent-space connectivity and graph measures (modularity, rich club).
- ComBat harmonisation; reprocessing all subjects with a single FreeSurfer version.

## References
- Di Martino et al. (2014). The autism brain imaging data exchange. *Molecular Psychiatry*, 19, 659–667.
- Craddock et al. (2013). The Neuro Bureau Preprocessing Initiative. *Frontiers in Neuroinformatics*.
- Abraham et al. (2017). Deriving reproducible biomarkers from multi-site resting-state data. *NeuroImage*, 147, 736–745.
- van Rooij et al. (2018). Cortical and subcortical brain morphometry differences between patients with autism
  spectrum disorder and healthy individuals across the lifespan. *American Journal of Psychiatry*, 175, 359–369.
- Fischl (2012). FreeSurfer. *NeuroImage*, 62, 774–781.
- Hoopes et al. (2022). SynthStrip: skull-stripping for any brain image. *NeuroImage*, 260, 119474.

## License
[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0/). Free for research
and personal use; commercial use is not permitted. See `LICENSE`.

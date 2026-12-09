# Same Image, Different Grade: What Duplicate Copies Reveal About Label Reliability in Public Diabetic Retinopathy Benchmarks

Code and result tables for the paper of the same title. Public DR datasets contain copies of the same photograph,
and copies often carry different grades. The study finds the copies in APTOS 2019 and DDR, measures how often
their grades disagree, and asks what this means for the ceiling of the reported scores and for random versus
copy-grouped train/test splits.

## Contents
| Path | What it is |
|---|---|
| `phase0/p5_copies_aptos.py` | Finds copy candidates in APTOS from image features and writes `p5_aptos_pairs.csv` and `p5_aptos_summary.json`. Needs the APTOS images. |
| `phase0/p5_verify_copies.py` | Second, independent copy detector used to verify the pairs (`p5_verify_pairs.csv`, `p5_verify_summary.json`). Needs the APTOS images. |
| `notebooks/Split.ipynb` | Kaggle notebook (GPU): finds copies in DDR, then trains three seeds with a random split and with a copy-grouped split on APTOS and DDR (split seed 2028). |
| `notebooks/Split_sp2029.ipynb` ... `sp2032.ipynb` | The same notebook with split seeds 2029-2032 (the four extra splits in `p5_multisplit.py`). |
| `notebooks/CrossDataset.ipynb` | Kaggle notebook: copies shared between datasets (`p5_cross_download/`). |
| `p5_split_download/`, `p5_split_sp20*_download/` | Outputs of the split notebook: per-run scores (`*.npz`), splits, copy pairs and summaries. |
| `p5_results.py` | Main numbers: disagreement rates, transition matrix, split comparison. Writes `results/p5_results.json`. |
| `p5_results_extra.py` | Grade-transition estimates and confidence intervals (`results/p5_extra.json`, `results/transition_T.npy`). |
| `p5_results_v2.py`, `p5_results_v3.py`, `p5_results_v4.py` | Re-grading simulation, ceiling sensitivity, DDR contrast and the detector comparison (`results/p5_v2.json`, `p5_v3.json`, `p5_v4.json`). |
| `p5_multisplit.py` | Random vs grouped split over the five split seeds (`results/p5_multisplit.*`). |
| `p5_recall_check.py` | Recall of the gated copy detector (`results/p5_recall.json`). Needs the APTOS feature file written by `p5_copies_aptos.py` (109 MB, not included). |
| `make_figures_p5.py` | Draws `figures/fig_pairs.pdf` and `fig_ceiling.pdf`. The copy-pair figure needs the APTOS images. |
| `results/` | All result tables. |

## Data (not included)
Download from Kaggle:
- APTOS 2019 Blindness Detection (competition data: `train.csv` and `train_images/`)
- DDR, APTOS, IDRiD and Messidor-2 at 256 x 256: `jin0507/ddr-aptos-2019-idrid-and-messidor-2-256-x-256` (notebooks)
- EyePACS, resized: `tanlikesmath/diabetic-retinopathy-resized` (cross-dataset notebook only)

The notebooks find their inputs under `/kaggle/input/` by file name. The local scripts read the APTOS competition
files from the folder given by the environment variable `DR_DATA` (default `./data`):
```
<DR_DATA>/APTOS2019/extracted/train.csv
<DR_DATA>/APTOS2019/extracted/train_images/
```
`p5_results.py`, `p5_results_extra.py`, `p5_results_v2.py` and `p5_results_v4.py` read `train.csv` for the APTOS grade mix.

## Reproduce
1. Optional: run the copy-detection scripts on the APTOS images and the notebooks on Kaggle. Their outputs from our
   runs are included.
2. `pip install -r requirements.txt`
3. With `train.csv` in place:
   ```
   python p5_results.py
   python p5_results_extra.py
   python p5_results_v2.py
   python p5_results_v3.py
   python p5_results_v4.py
   python p5_multisplit.py
   python make_figures_p5.py
   ```
   Run them in this order: `p5_results_v2.py` reads `results/transition_T.npy` from `p5_results_extra.py`, and the
   figure script reads the outputs of the others.

All random draws use fixed seeds, so the scripts regenerate the saved tables exactly.

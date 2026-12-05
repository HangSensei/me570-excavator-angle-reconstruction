# Online Joint-Angle Reconstruction in Autonomous Excavators

Code for my ME570 final report (Suhang Xu). It reproduces every figure and table in the report.

## Run

With Python 3.12, run in this folder:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python scripts/reproduce_report.py outputs
```

This checks the data, tunes the estimators on the validation trajectories, trains the five MLPs, scores the held-out test set, and runs the diagnostic checks. The `outputs` folder must not exist yet. With the versions in `requirements.lock`, the numbers match the report; other systems may differ slightly in floating-point results.

| Report item | Output file |
|---|---|
| Figure 1 | `outputs/test/rmse_by_condition.png` |
| Figure 2 | `outputs/test/rmse_by_age.png` |
| Figure 3 | `outputs/test/intervals_by_age.png` |
| Figure 4 | `outputs/pod_online/pod_spectrum.png` |
| Table 1 | `outputs/test/summary.csv` |
| Table 2 | `outputs/map_residuals/summary.csv` |
| Table 3 | `outputs/joint_observations/summary.csv` |
| Table 4 | `outputs/pod_online/online_offline_summary.csv` |

## Data

`data/raw/netease_75/` holds the ten trajectories of subset 75 of the NetEase Fuxi [Excavator-motion](https://huggingface.co/datasets/fuxi-robot/excavator-motion) dataset (revision 7eb0cd4, license [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)). Only the joint angles and normalized time were extracted, with their values unchanged. `data/metadata/` holds the train/validation/test split, the training segments, and the file hashes checked before every run.

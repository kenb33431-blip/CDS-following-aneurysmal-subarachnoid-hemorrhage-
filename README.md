# Machine Learning Prediction Model for 90-Day Clinically Significant Depressive Symptoms (90-Day CDS) After aSAH

This repository provides the reproducible Python analysis scripts and environment dependencies for developing, internally validating, externally validating, and explaining the 6-variable Random Forest prediction model for 90-day clinically significant depressive symptoms (HAMD-17 ≥ 8) in patients with aneurysmal subarachnoid hemorrhage (aSAH).

## 1. Repository Contents

| File | Description |
| :--- | :--- |
| `Figure_2.py` | Leak-free 70:30 stratified hold-out split (n = 128), 5-fold CV hyperparameter tuning, 1,000-bootstrap 95% CIs, internal hold-out ROC curves (Figure 1), and performance table (Table 3). |
| `Figure_3.py` | 10×5 repeated stratified cross-validation ROC curves (Center 1, N = 426) and paired DeLong / paired bootstrap comparison (RF vs. LR). |
| `Figure_4_and_Figure_S1.py` | Unified single-source-of-truth script for the locked 6-variable Random Forest external validation ROC curve (Center 2, N = 165), internal/external calibration curves, and Decision Curve Analysis (DCA). |
| `Figure_5.py` | Exact Random Forest TreeSHAP feature attribution on the predicted probability scale (`model_output="raw"`, `tree_path_dependent`) generating global bar and beeswarm plots. |
| `Figure_6.py` | Publication-ready static risk-screening calculator mockup with locked Youden cutoff (0.328) and individualized exact TreeSHAP waterfall/bar attribution for a synthetic high-risk profile. |
| `requirements.txt` | Required Python packages for reproducing the analysis environment. |

## 2. Environment Setup

Install the required Python packages (Python 3.9+ recommended):

```bash
pip install -r requirements.txt

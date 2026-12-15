# Breast Cancer Classification (Benign vs Malignant) - AI Course Project

Classifies tumours as **Benign** or **Malignant** from 10 cell-nucleus measurements using classic machine learning.
Four models are compared (Naive Bayes, Decision Tree, k-NN, Logistic Regression); the best by 5-fold cross-validation is saved.

**Dataset:** Breast Cancer Wisconsin (Diagnostic), UCI, loaded via `sklearn.datasets.load_breast_cancer` (569 records; 10 "mean" features used).

## Setup and Run (Windows / Linux / macOS)
Requires Python 3.10+ and Git.
```bash
git clone https://github.com/<username>/<repo-name>.git
cd <repo-name>
python -m pip install -r requirements.txt
python train.py                 # trains, evaluates, saves model.joblib + plots + metrics.json
python predict.py               # command-line demo with 2 inputs
python -m streamlit run app.py  # web UI demo
```
The trained model (`model.joblib`) is already included, so `predict.py` and `app.py` also work without running `train.py`.

## Files
| File | Purpose |
|---|---|
| `train.py` | data loading, split, training, evaluation, plots |
| `predict.py` | CLI prediction demo |
| `app.py` | Streamlit interface |
| `metrics.json`, `results_table.csv` | real results of the last run |
| `confusion_matrix.png`, `model_comparison.png`, `class_distribution.png` | figures |

Educational project only - not for medical use.
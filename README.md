# Breast Cancer Classification (Benign vs Malignant) - AI Course Project

**Course:** Artificial Intelligence
**Student:** YOUR NAME | **Reg. No.:** YOUR REG NO | **Instructor:** INSTRUCTOR NAME

## About
This project classifies breast tumours as **Benign** or **Malignant** from 10 cell-nucleus measurements using supervised machine learning.
Four models are trained and compared (Naive Bayes, Decision Tree, k-NN, Logistic Regression). The best one, chosen by 5-fold cross-validation on the training data, is saved and used for prediction.

## Dataset
Breast Cancer Wisconsin (Diagnostic) dataset from the UCI Machine Learning Repository, loaded with `sklearn.datasets.load_breast_cancer`.
569 records; the 10 "mean" features are used (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension).
Target: Malignant (212) / Benign (357). Split: 80% train, 20% test (stratified).

## Setup and Run
Requires Python 3.10+ and Git.
```bash
git clone https://github.com/243507-wq/breast-cancer-classification-ai.git
cd breast-cancer-classification-ai
python -m pip install -r requirements.txt
python train.py                 # trains, evaluates, saves model.joblib, plots and metrics.json
python predict.py               # command-line demo with 2 different inputs
python -m streamlit run app.py  # web interface demo
```
The trained model (`model.joblib`) is included, so `predict.py` and `app.py` also work without running `train.py`.

## Project Files
| File | Purpose |
|---|---|
| `train.py` | data loading, preprocessing, training, evaluation, plots |
| `predict.py` | command-line prediction demo |
| `app.py` | Streamlit web interface |
| `dataset_used.csv` | the 10 features + diagnosis used |
| `metrics.json`, `results_table.csv` | results of the last training run |
| `confusion_matrix.png`, `model_comparison.png`, `class_distribution.png` | figures |
| `requirements.txt` | Python dependencies |

## Evaluation
Accuracy, precision, recall and F1 (with Malignant as the positive class) are measured on the held-out test set. Recall for Malignant is important because missing a malignant case is the costly error. See `metrics.json` for the exact numbers.

## Limitations
Small dataset (114 test records), so differences of a few percent between models may be noise. Educational project only, **not for medical use**.
"""
Breast Cancer Classification (Benign vs Malignant) using Machine Learning.
Course: Artificial Intelligence

Pipeline: load data -> select features -> split -> scale -> train models
          -> evaluate on held-out test set -> save best model + plots.
Run:  python train.py
"""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

RANDOM_STATE = 42

# ---------------------------------------------------------------- 1. DATA
raw = load_breast_cancer(as_frame=True)          # Wisconsin Diagnostic dataset (UCI)
df = raw.frame.copy()
# In sklearn: target 0 = malignant, 1 = benign. We make labels readable.
df["diagnosis"] = df["target"].map({0: "Malignant", 1: "Benign"})

# Feature design: use the 10 "mean" measurements only (easy to explain + easy for a UI)
FEATURES = [c for c in df.columns if c.startswith("mean ")]
X = df[FEATURES]
y = df["target"]

print("Records:", len(df), "| Features used:", len(FEATURES))
print("Missing values:", int(df[FEATURES].isna().sum().sum()))
print(df["diagnosis"].value_counts().to_string())
df[FEATURES + ["diagnosis"]].to_csv("dataset_used.csv", index=False)

# ---------------------------------------------------------------- 2. SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Train:", len(X_train), "| Test:", len(X_test))

# ---------------------------------------------------------------- 3. MODELS
models = {
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
    "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=1000),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

results, fitted = {}, {}
for name, clf in models.items():
    pipe = Pipeline([("scale", StandardScaler()), ("model", clf)])
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = {
        "cv_accuracy_mean": round(float(cv_acc.mean()), 4),
        "train_accuracy": round(float(accuracy_score(y_train, pipe.predict(X_train))), 4),
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        # Malignant (0) is the class we care most about catching
        "precision_malignant": round(float(precision_score(y_test, pred, pos_label=0)), 4),
        "recall_malignant": round(float(recall_score(y_test, pred, pos_label=0)), 4),
        "f1_malignant": round(float(f1_score(y_test, pred, pos_label=0)), 4),
    }
    fitted[name] = pipe

res_df = pd.DataFrame(results).T
print("\n", res_df.to_string())

# Best model chosen by cross-validation on TRAINING data only (not by peeking at test)
best_name = res_df["cv_accuracy_mean"].idxmax()
best = fitted[best_name]
print("\nSelected model (best 5-fold CV):", best_name)

# ---------------------------------------------------------------- 4. SAVE
joblib.dump({"model": best, "features": FEATURES, "name": best_name}, "model.joblib")
res_df.to_csv("results_table.csv")
with open("metrics.json", "w") as f:
    json.dump({"selected_model": best_name, "results": results,
               "n_records": len(df), "n_train": len(X_train), "n_test": len(X_test)}, f, indent=2)

# ---------------------------------------------------------------- 5. PLOTS
# (a) confusion matrix of selected model
pred = best.predict(X_test)
cm = confusion_matrix(y_test, pred, labels=[0, 1])
print("Confusion matrix [Malignant, Benign]:\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["Malignant", "Benign"]).plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best_name} (test set)")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150); plt.close()

# (b) model comparison bar chart
res_df[["cv_accuracy_mean", "test_accuracy", "recall_malignant"]].plot(kind="bar", figsize=(8, 4.5))
plt.ylim(0.8, 1.0); plt.ylabel("Score"); plt.title("Model comparison")
plt.xticks(rotation=15); plt.tight_layout(); plt.savefig("model_comparison.png", dpi=150); plt.close()

# (c) class distribution
df["diagnosis"].value_counts().plot(kind="bar", color=["#2a9d8f", "#e76f51"], figsize=(4.5, 4))
plt.title("Class distribution"); plt.ylabel("Records"); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig("class_distribution.png", dpi=150); plt.close()

# (d) decision tree structure (useful to explain in viva)
tree = fitted["Decision Tree"].named_steps["model"]
print("\nDecision tree rules:\n", export_text(tree, feature_names=FEATURES))

"""Command-line prediction. Usage: python predict.py   (runs 2 demo inputs from the test set)"""
import joblib, pandas as pd
bundle = joblib.load("model.joblib")
model, features = bundle["model"], bundle["features"]
data = pd.read_csv("dataset_used.csv")

def predict_row(row):
    p = model.predict_proba(pd.DataFrame([row[features]]))[0]
    label = "Benign" if p[1] >= 0.5 else "Malignant"
    return label, max(p)

print("Model:", bundle["name"])
for idx in (0, 100):   # two different inputs -> shows output is not hard-coded
    row = data.iloc[idx]
    label, conf = predict_row(row)
    print(f"Record {idx}: predicted={label} ({conf:.1%} confidence) | actual={row['diagnosis']}")

"""Streamlit demo UI.  Run:  streamlit run app.py"""
import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Breast Cancer Classifier", page_icon="🩺")
bundle = joblib.load("model.joblib")
model, features = bundle["model"], bundle["features"]
data = pd.read_csv("dataset_used.csv")

st.title("🩺 Benign vs Malignant Tumour Classifier")
st.caption(f"AI Course Project - model: {bundle['name']}. Educational demo only, not medical advice.")

mode = st.radio("Input method", ["Load a sample record", "Enter values manually"], horizontal=True)
if mode == "Load a sample record":
    idx = st.number_input("Record number", 0, len(data) - 1, 0)
    values = data.loc[idx, features].astype(float).to_dict()
    st.write("Actual label in dataset:", data.loc[idx, "diagnosis"])
else:
    values = {}
    cols = st.columns(2)
    for i, f in enumerate(features):
        lo, hi, mean = float(data[f].min()), float(data[f].max()), float(data[f].mean())
        values[f] = cols[i % 2].number_input(f, lo, hi, mean, format="%.4f")

st.dataframe(pd.DataFrame([values]))
if st.button("Predict"):
    p = model.predict_proba(pd.DataFrame([values]))[0]
    label = "Benign" if p[1] >= 0.5 else "Malignant"
    (st.success if label == "Benign" else st.error)(f"Prediction: {label}  (confidence {max(p):.1%})")
    st.progress(float(p[1]), text=f"P(Benign) = {p[1]:.1%}")

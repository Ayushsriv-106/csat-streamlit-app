# app.py — ultra-minimal CSAT predictor (single form)
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -------- load model & encoders (same folder) --------
import joblib
MODEL_PATH = "csat_rf_compact.joblib"  
ENC_PATH   = "csat_label_encoders.pkl"

model = joblib.load(MODEL_PATH)
encoders = pickle.load(open(ENC_PATH, "rb"))

FEATURE_COLS = [
    "channel_name","category","sub_category","agent_shift",
    "tenure_bucket","response_minutes","order_to_issue_minutes","survey_delay_days"
]
CAT_COLS = ["channel_name","category","sub_category","agent_shift","tenure_bucket"]
NUM_COLS = ["response_minutes","order_to_issue_minutes","survey_delay_days"]

# robust label encoding (handles unseen labels safely)
def safe_transform(le, val: str):
    val_s = str(val or "").strip()
    classes = le.classes_.astype(str)
    lower_map = {c.lower(): c for c in classes}
    if val_s.lower() in lower_map:
        return le.transform([lower_map[val_s.lower()]])[0]
    for c in classes:
        if val_s.lower() in c.lower() or c.lower() in val_s.lower():
            return le.transform([c])[0]
    # fallback to most frequent class seen during training (index 0)
    return le.transform([classes[0]])[0]

def prepare_one(payload: dict):
    row = {c: payload.get(c, None) for c in FEATURE_COLS}
    df = pd.DataFrame([row])
    # encode
    for c in CAT_COLS:
        le = encoders[c]
        df.loc[0, c] = safe_transform(le, df.loc[0, c])
    # numeric
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df[FEATURE_COLS]

# -------- UI --------
st.set_page_config(page_title="CSAT Predictor", page_icon="🎯", layout="centered")
st.title("🎯 CSAT Predictor (Minimal)")
st.caption("Predicts whether a ticket will have High CSAT (≥4).")

with st.form("csat_form"):
    col1, col2 = st.columns(2)
    with col1:
        channel = st.selectbox("Channel", ["Inbound","Outcall","Email"])
        category = st.selectbox("Category", ["Order Related","Product Queries","Returns","Cancellation","Offers & Cashback","App/website","Others"])
        subcat = st.text_input("Sub-Category", value="Refund Status")
        shift = st.selectbox("Agent Shift", ["Morning","Evening","Night","Split"])
        tenure = st.selectbox("Tenure Bucket", ["0-30","31-60","61-90",">90","On Job Training"])
    with col2:
        resp = st.number_input("Response Time (minutes)", min_value=0.0, step=1.0, value=45.0)
        ord2iss = st.number_input("Order → Issue (minutes)", min_value=0.0, step=10.0, value=1440.0)
        sdelay = st.number_input("Survey Delay (days)", min_value=-2.0, step=0.1, value=1.0)

    threshold = st.slider("Decision threshold (predict High if P ≥)", 0.10, 0.90, 0.50, 0.01)
    submitted = st.form_submit_button("🔮 Predict")

if submitted:
    payload = {
        "channel_name": channel,
        "category": category,
        "sub_category": subcat,
        "agent_shift": shift,
        "tenure_bucket": tenure,
        "response_minutes": resp,
        "order_to_issue_minutes": ord2iss,
        "survey_delay_days": sdelay
    }
    X = prepare_one(payload)
    prob_high = float(model.predict_proba(X)[:,1][0])
    pred_high = int(prob_high >= threshold)
    label = "High (≥4)" if pred_high==1 else "Low (<4)"
    st.success(f"Prediction: **{label}**  |  Prob(High) = **{prob_high:.3f}**  |  Threshold = {threshold:.2f}")
    st.caption("Tip: lower the threshold to flag more at-risk (Low) tickets for proactive outreach.")

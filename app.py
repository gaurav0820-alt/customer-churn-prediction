"""Streamlit demo: score a single customer's churn risk.
Run:  streamlit run app.py   (train first with: python src/train.py)
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.train import clean

bundle = joblib.load(Path(__file__).parent / "models" / "churn_model.joblib")
model, threshold = bundle["pipeline"], bundle["threshold"]

st.set_page_config(page_title="Churn Risk Scorer", page_icon="📉")
st.title("📉 Customer Churn Risk Scorer")
st.caption("Enter a customer's details to estimate how likely they are to cancel.")

yn = ["No", "Yes"]
c1, c2 = st.columns(2)
with c1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly charges", 18.0, 120.0, 70.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
with c2:
    senior = st.selectbox("Senior citizen", yn)
    partner = st.selectbox("Partner", yn)
    security = st.selectbox("Online security", yn + ["No internet service"])
    support = st.selectbox("Tech support", yn + ["No internet service"])
    paperless = st.selectbox("Paperless billing", yn, index=1)

row = pd.DataFrame([{
    "customerID": "demo", "gender": "Female", "SeniorCitizen": int(senior == "Yes"),
    "Partner": partner, "Dependents": "No", "tenure": tenure, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": internet, "OnlineSecurity": security,
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": support,
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": contract,
    "PaperlessBilling": paperless, "PaymentMethod": payment, "MonthlyCharges": monthly,
    "TotalCharges": str(monthly * tenure), "Churn": "No",
}])
X = clean(row).drop(columns="Churn")
p = float(model.predict_proba(X)[0, 1])

st.metric("Churn probability", f"{p:.0%}")
if p >= threshold:
    st.error("High risk: offer a retention discount or contract upgrade.")
else:
    st.success("Low risk: no action needed.")

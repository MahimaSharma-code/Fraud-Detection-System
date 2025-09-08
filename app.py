import streamlit as st
import pandas as pd, numpy as np, joblib
from io import StringIO
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fraud Detection Demo", layout="centered")

st.markdown("# Fraud Detection System")
st.markdown("A demo app to explore transactions, run a simple model and predict fraud risk.")

# Sidebar
st.sidebar.header("Options")
uploaded = st.sidebar.file_uploader("Upload transactions CSV (optional)", type=["csv"])
show_sample = st.sidebar.checkbox("Show sample data (from included dataset)", value=True)
run_train = st.sidebar.button("Re-train model (locally)")

model = None
try:
    model = joblib.load("model.pkl")
except Exception as e:
    st.sidebar.warning("No pretrained model found. Run train.py to create model.pkl")

if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    df = None
    if show_sample:
        try:
            df = pd.read_csv("data/sample_transactions.csv")
        except Exception:
            st.warning("Sample data not found. Run data/generate_data.py to create sample data.")

if df is not None:
    st.subheader("Data preview")
    st.dataframe(df.head(100))

    st.subheader("Basic EDA")
    col1, col2 = st.columns(2)
    with col1:
        st.text("Amount distribution")
        fig1, ax1 = plt.subplots()
        ax1.hist(df["amount"], bins=30)
        st.pyplot(fig1)
    with col2:
        st.text("Time delta distribution")
        fig2, ax2 = plt.subplots()
        ax2.hist(df["time_delta"], bins=30)
        st.pyplot(fig2)

    st.subheader("Predict fraud probability for rows")
    features = ["amount","time_delta","merchant_category","customer_age","device_score"]
    if model is None:
        st.warning("No model loaded. Predictions disabled.")
    else:
        predict_df = df[features].copy()
        if "is_fraud" in df.columns:
            st.write("Ground-truth fraud rate:", df["is_fraud"].mean())
        probs = model.predict_proba(predict_df)[:,1]
        df_pred = df.copy()
        df_pred["fraud_probability"] = probs
        st.dataframe(df_pred.sort_values("fraud_probability", ascending=False).head(50))
        st.markdown("### Threshold-based labeling")
        thresh = st.slider("Fraud threshold", 0.0, 1.0, 0.5)
        df_pred["pred_label"] = (df_pred["fraud_probability"] >= thresh).astype(int)
        st.write("Predicted fraud count:", int(df_pred["pred_label"].sum()))

        # single-row prediction
        st.markdown("### Predict for single input")
        with st.form("single"):
            a = st.number_input("Amount", value=round(float(df[features[0]].mean()),2))
            t = st.number_input("Time delta (mins)", value=int(df[features[1]].mean()))
            m = st.number_input("Merchant category (int)", value=int(df[features[2]].median()))
            age = st.number_input("Customer age", value=int(df[features[3]].median()))
            d = st.number_input("Device score", value=float(df[features[4]].median()))
            submitted = st.form_submit_button("Predict")
            if submitted and model is not None:
                row = np.array([[a,t,m,age,d]])
                p = model.predict_proba(row)[:,1][0]
                st.write("Fraud probability:", round(float(p),4))
else:
    st.info("Upload or enable sample data in the sidebar.")

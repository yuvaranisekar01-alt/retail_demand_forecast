"""
Retail Demand Forecasting — Interactive Dashboard
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from features import build_features
from evaluation import mae, rmse, mape

st.set_page_config(page_title="Retail Demand Forecast", layout="wide")

# ---------------------------------------------------------------------
# Load data and model (cached so it only runs once per session)
# ---------------------------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("data/train.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = build_features(df)
    df = df.dropna(subset=["lag_30", "rolling_mean_30"])
    return df

@st.cache_resource
def load_model():
    return joblib.load("models/xgboost_demand_model.pkl")

df = load_data()
model = load_model()

feature_cols = [
    "store", "item",
    "day_of_week", "month", "year", "day_of_year", "week_of_year", "is_weekend",
    "lag_1", "lag_7", "lag_14", "lag_30",
    "rolling_mean_7", "rolling_std_7", "rolling_mean_30",
]

split_date = df["date"].max() - pd.Timedelta(days=90)

# ---------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------

st.sidebar.title("Forecast Explorer")
store = st.sidebar.selectbox("Store", sorted(df["store"].unique()))
item = st.sidebar.selectbox("Item", sorted(df["item"].unique()))

st.title("Retail Demand Forecasting Dashboard")
st.caption("Global XGBoost model trained on lag, rolling, and calendar features across 500 store-item series.")

# ---------------------------------------------------------------------
# Filter to selected series
# ---------------------------------------------------------------------

series = df[(df["store"] == store) & (df["item"] == item)].sort_values("date").copy()
train_series = series[series["date"] <= split_date]
test_series = series[series["date"] > split_date].copy()

X_test_series = test_series[feature_cols].copy()
X_test_series["store"] = X_test_series["store"].astype("category")
X_test_series["item"] = X_test_series["item"].astype("category")

test_series["pred"] = model.predict(X_test_series)

# ---------------------------------------------------------------------
# Top metrics row
# ---------------------------------------------------------------------

col1, col2, col3 = st.columns(3)
col1.metric("MAE", f"{mae(test_series['sales'], test_series['pred']):.2f}")
col2.metric("RMSE", f"{rmse(test_series['sales'], test_series['pred']):.2f}")
col3.metric("MAPE", f"{mape(test_series['sales'], test_series['pred']):.1f}%")

# ---------------------------------------------------------------------
# Full history chart
# ---------------------------------------------------------------------

st.subheader(f"Full sales history — Store {store}, Item {item}")
fig1, ax1 = plt.subplots(figsize=(12, 4))
ax1.plot(series["date"], series["sales"], color="#2a78d6", linewidth=1)
ax1.set_ylabel("Units sold")
ax1.set_xlabel("Date")
st.pyplot(fig1)

# ---------------------------------------------------------------------
# Actual vs predicted on holdout
# ---------------------------------------------------------------------

st.subheader("Actual vs. predicted (last 90 days)")
fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.plot(test_series["date"], test_series["sales"], label="Actual", marker="o", markersize=3)
ax2.plot(test_series["date"], test_series["pred"], label="Predicted", marker="x", markersize=3)
ax2.legend()
ax2.set_ylabel("Units sold")
ax2.set_xlabel("Date")
st.pyplot(fig2)

# ---------------------------------------------------------------------
# Overall model results table for context
# ---------------------------------------------------------------------

st.subheader("Overall model comparison (all 500 series, same 90-day holdout)")
results = pd.DataFrame({
    "Model": ["Naive (yesterday)", "Seasonal naive (last week)", "Moving average (7-day)", "XGBoost (global model)"],
    "MAE": [10.65, 9.07, 8.64, 5.93],
    "RMSE": [14.47, 12.05, 11.37, 7.69],
    "MAPE (%)": [22.88, 19.90, 18.47, 12.85],
})
st.dataframe(results, use_container_width=True)



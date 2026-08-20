Retail Demand Forecasting

Forecasting daily unit sales across 10 stores and 50 items using classical statistical modeling (Prophet) and gradient boosting (XGBoost), benchmarked against naive baselines.

Problem Statement

Retailers need to forecast demand at the store-item level to plan inventory, avoid stockouts, and reduce overstock costs. This project builds and evaluates forecasting models on 5 years of daily sales data (2013–2017) across 10 stores and 50 items (500 individual store-item series), and compares a single-series statistical approach (Prophet) against a scalable global machine learning model (XGBoost).

Dataset
Source: Kaggle — Store Item Demand Forecasting Challenge
Size: ~913,000 rows, 5 years of daily data (2013-01-01 to 2017-12-31)
Granularity: date, store (1–10), item (1–50), sales (units sold)
Target variable: sales


Approach
Exploratory Data Analysis — identified trend, weekly seasonality, and yearly seasonality in the data
Stationarity testing — Augmented Dickey-Fuller test on both an individual series and the aggregate
Feature engineering — lag features, rolling statistics, and calendar features, all leakage-safe (features only ever use past information)
Baseline models — naive, seasonal naive, and moving average forecasts
Prophet — single-series deep dive to validate trend/seasonality decomposition
XGBoost — global model trained across all 500 series simultaneously using store/item as categorical features
Error analysis — investigated where and why the model over/under-performs

Key Findings:

EDA:

Sales show a clear upward trend across 2013–2017, alongside strong yearly seasonality (peaking around July, with a secondary rise in November–December) and weekly seasonality (higher sales on weekends).
Individual store-item series are noisier than the aggregate; ADF tests classified both as stationary, but the aggregate trend is comparatively stronger and closer to the significance threshold — a reminder that aggregation can mask or amplify different series properties.

Modeling — full comparison (90-day holdout, all 500 series):

Model	MAE	RMSE	MAPE
Naive (yesterday)	10.65	14.47	22.88%
Seasonal naive (last week)	9.07	12.05	19.90%
Moving average (7-day)	8.64	11.37	18.47%
XGBoost (global model)	5.93	7.69	12.85%


XGBoost improves on the strongest baseline (moving average) by ~31% MAE. On a single validated series (Store 1, Item 1), Prophet also clearly outperformed the same baselines (MAE 3.76 vs. 5.16 for seasonal naive), confirming that both modeling approaches add genuine value over simple heuristics — XGBoost was chosen as the production-style model for its ability to scale across all 500 series in one training run, which mirrors how demand forecasting is typically done in industry.

Feature importance: rolling_mean_7 and lag_7 dominate, consistent with the weekly seasonality found independently in EDA and in Prophet's seasonal decomposition. store and item show near-zero importance — not a bug, but because lag/rolling features are computed per store-item group and already encode each series's individual level and behavior.

Error analysis: Absolute error scales roughly linearly with sales volume (a known property of forecasting error, not a model weakness) — the "worst" series by MAE is simply a high-volume series where the model still tracks direction well; MAPE is the fairer metric for comparing accuracy across series of different scales. The model also tends to underpredict sharp one-off spikes, a natural consequence of relying heavily on rolling averages.

Tools Used

Python, pandas, numpy, matplotlib, seaborn, statsmodels, Prophet, XGBoost, scikit-learn

Interactive Dashboard


A Streamlit dashboard lets you explore forecasts for any store-item combination:
​```bash
streamlit run app.py
​```
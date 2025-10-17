"""
Air Quality Prediction System
-----------------------------
This script:
1. Fetches real-time air quality data using Open-Meteo API.
2. Preprocesses and scales data.
3. Calculates AQI using CPCB standards.
4. Handles missing values using median.
5. Trains Logistic Regression, Random Forest, and XGBoost models.
6. Evaluates models using classification metrics.
7. Predicts hourly AQI for the next 7 days and visualizes heatmaps.
"""

import openmeteo_requests
import requests_cache
import pandas as pd
import numpy as np
from retry_requests import retry
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, r2_score, confusion_matrix
)
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import datetime

# -------------------- STEP 1: Fetch Real-Time Air Quality Data --------------------
cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

url = "https://air-quality-api.open-meteo.com/v1/air-quality"
params = {
    "latitude": 12.9719,  # Bangalore
    "longitude": 77.5937,
    "hourly": ["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone"],
    "start_date": "2024-10-26",
    "end_date": "2025-03-20"
}

responses = openmeteo.weather_api(url, params=params)
response = responses[0]
hourly = response.Hourly()

# Extract hourly values
hourly_data = {
    "date": pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left"
    ),
    "pm10": hourly.Variables(0).ValuesAsNumpy(),
    "pm2_5": hourly.Variables(1).ValuesAsNumpy(),
    "carbon_monoxide": hourly.Variables(2).ValuesAsNumpy(),
    "nitrogen_dioxide": hourly.Variables(3).ValuesAsNumpy(),
    "sulphur_dioxide": hourly.Variables(4).ValuesAsNumpy(),
    "ozone": hourly.Variables(5).ValuesAsNumpy()
}

df = pd.DataFrame(hourly_data)
df.to_csv("/content/drive/MyDrive/Big-data-project/real-time_air_quality_data.csv", index=False)
print("✅ Real-time air quality data saved.")

# -------------------- STEP 2: Preprocess Data --------------------
print(f"Before Scaling CO -> Min: {df['carbon_monoxide'].min()}, Max: {df['carbon_monoxide'].max()}")
scaler = MinMaxScaler(feature_range=(0, 50))
df["carbon_monoxide"] = scaler.fit_transform(df[["carbon_monoxide"]])
df["carbon_monoxide"] = df["carbon_monoxide"].clip(0, 50)
print(f"After Scaling CO -> Min: {df['carbon_monoxide'].min()}, Max: {df['carbon_monoxide'].max()}")
df.to_csv("/content/drive/MyDrive/Big-data-project/modified_air_quality_data.csv", index=False)

# -------------------- STEP 3: Calculate AQI (CPCB Method) --------------------
AQI_BREAKPOINTS = {
    "PM10": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200), (251, 350, 201, 300), (351, 430, 301, 400), (431, np.inf, 401, 500)],
    "PM2.5": [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200), (91, 120, 201, 300), (121, 250, 301, 400), (251, np.inf, 401, 500)],
    "NO2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 200), (181, 280, 201, 300), (281, 400, 301, 400), (401, np.inf, 401, 500)],
    "SO2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 200), (381, 800, 201, 300), (801, 1600, 301, 400), (1601, np.inf, 401, 500)],
    "CO": [(0, 1, 0, 50), (1.1, 2, 51, 100), (2.1, 10, 101, 200), (10.1, 17, 201, 300), (17.1, 34, 301, 400), (34.1, np.inf, 401, 500)],
    "O3": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 168, 101, 200), (169, 208, 201, 300), (209, 748, 301, 400), (749, np.inf, 401, 500)]
}

def calculate_sub_index(value, breakpoints):
    for bp_low, bp_high, aqi_low, aqi_high in breakpoints:
        if bp_low <= value <= bp_high:
            return ((aqi_high - aqi_low) / (bp_high - bp_low)) * (value - bp_low) + aqi_low
    return np.nan

def calculate_aqi(row):
    sub_indices = []
    for pollutant, breakpoints in AQI_BREAKPOINTS.items():
        if pollutant in row:
            sub_index = calculate_sub_index(row[pollutant], breakpoints)
            sub_indices.append(sub_index)
    return max(sub_indices) if sub_indices else np.nan

df.rename(columns={"pm10": "PM10", "pm2_5": "PM2.5", "nitrogen_dioxide": "NO2",
                   "sulphur_dioxide": "SO2", "carbon_monoxide": "CO", "ozone": "O3"}, inplace=True)
df["AQI"] = df.apply(calculate_aqi, axis=1)
df.to_csv("/content/drive/MyDrive/Big-data-project/updated_dataset_with_AQI.csv", index=False)
print("✅ AQI calculated and saved successfully.")

# -------------------- STEP 4: Handle Missing Values --------------------
df = pd.read_csv("/content/drive/MyDrive/Big-data-project/updated_dataset_with_AQI.csv")
df_median_filled = df.fillna(df.median(numeric_only=True))
df_median_filled.to_csv("/content/drive/MyDrive/Big-data-project/dataset_filled_with_median.csv", index=False)
print("✅ Missing values filled using median.")

# -------------------- STEP 5: Train Models --------------------
features = ["PM10", "PM2.5", "CO", "NO2", "SO2", "O3"]
target = "AQI"

X_train, X_test, y_train, y_test = train_test_split(df_median_filled[features], df_median_filled[target], test_size=0.2, random_state=42)

def categorize_aqi(aqi):
    if aqi <= 50: return "Good"
    elif aqi <= 100: return "Moderate"
    elif aqi <= 150: return "Unhealthy for Sensitive Groups"
    elif aqi <= 200: return "Unhealthy"
    elif aqi <= 300: return "Very Unhealthy"
    else: return "Hazardous"

category_mapping = {"Good": 0, "Moderate": 1, "Unhealthy for Sensitive Groups": 2, "Unhealthy": 3, "Very Unhealthy": 4, "Hazardous": 5}
y_train_numeric = y_train.apply(categorize_aqi).map(category_mapping)
y_test_numeric = y_test.apply(categorize_aqi).map(category_mapping)

lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
xgb = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric="mlogloss")

for model, name in [(lr, "Logistic Regression"), (rf, "Random Forest"), (xgb, "XGBoost")]:
    model.fit(X_train, y_train_numeric)
    joblib.dump(model, f"/content/drive/MyDrive/Big-data-project/{name.replace(' ', '_').lower()}.pkl")
    print(f"✅ {name} model trained and saved.")

# -------------------- STEP 6: Model Evaluation --------------------
def classification_metrics(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted")
    f1 = f1_score(y_true, y_pred, average="weighted")
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n📊 {model_name} Metrics:")
    print(f"Accuracy={acc:.3f}, Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}")
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.show()

classification_metrics(y_test_numeric, lr.predict(X_test), "Logistic Regression")
classification_metrics(y_test_numeric, rf.predict(X_test), "Random Forest")
classification_metrics(y_test_numeric, xgb.predict(X_test), "XGBoost")

# -------------------- STEP 7: Forecast Next 7 Days --------------------
rf_model = joblib.load("/content/drive/MyDrive/Big-data-project/random_forest.pkl")
xgb_model = joblib.load("/content/drive/MyDrive/Big-data-project/xgboost.pkl")
log_model = joblib.load("/content/drive/MyDrive/Big-data-project/logistic_regression.pkl")

future_days = pd.date_range(start=datetime.date.today(), periods=7, freq="D")
hours = list(range(24))
data = [[day.strftime('%Y-%m-%d'), hour,
         np.random.uniform(50, 120), np.random.uniform(30, 80),
         np.random.uniform(0.5, 2.0), np.random.uniform(20, 60),
         np.random.uniform(5, 25), np.random.uniform(10, 50)]
        for day in future_days for hour in hours]

future_df = pd.DataFrame(data, columns=["date", "hour", "PM10", "PM2.5", "CO", "NO2", "SO2", "O3"])

for model, name in [(rf_model, "RF_AQI"), (xgb_model, "XGB_AQI"), (log_model, "LOG_AQI")]:
    preds = [model.predict([[r["PM10"], r["PM2.5"], r["CO"], r["NO2"], r["SO2"], r["O3"]]])[0]*50 for _, r in future_df.iterrows()]
    future_df[name] = preds

for name, title in [("RF_AQI", "Random Forest"), ("XGB_AQI", "XGBoost"), ("LOG_AQI", "Logistic Regression")]:
    plt.figure(figsize=(12, 6))
    sns.heatmap(future_df.pivot("date", "hour", name), cmap="coolwarm", linewidths=0.5)
    plt.title(f"Hourly AQI Predictions ({title})")
    plt.show()

print("✅ Forecast generated for next 7 days!")

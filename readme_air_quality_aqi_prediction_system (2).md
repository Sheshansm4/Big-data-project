# 🌍 Air Quality Prediction System using Open-Meteo API & Machine Learning

## 📘 Overview

This project predicts **Air Quality Index (AQI)** levels for Bengaluru using real-time pollutant data from the **Open-Meteo Air Quality API** and applies **CPCB (Central Pollution Control Board, India)** standards for AQI computation. It then uses **Machine Learning models (Random Forest, XGBoost, Logistic Regression)** to predict and visualize AQI trends.

---

## 🧭 Workflow Summary

1. **Fetch Data** from Open-Meteo Air Quality API
2. **Preprocess Data** – Normalize pollutants, clean missing values, and apply Min-Max scaling.
3. **Calculate AQI** using CPCB’s defined formula for PM10, PM2.5, NO₂, SO₂, CO, and O₃.
4. **Train Models** – Logistic Regression, Random Forest, and XGBoost.
5. **Evaluate Models** using precision, recall, F1, accuracy, and confusion matrices.
6. **Predict Future AQI Trends** (next 7 days, hourly) using trained models.
7. **Visualize** AQI predictions as heatmaps.

---

## ⚙️ Step-by-Step Explanation

### 1️⃣ Data Collection (Open-Meteo API)

- The script fetches hourly air quality data for Bengaluru (Lat: 12.9719, Lon: 77.5937).
- Pollutants: PM10, PM2.5, CO, NO₂, SO₂, and O₃.
- Time range: **2024-10-26 to 2025-03-20**.
- Data is stored in CSV: `/content/drive/MyDrive/Big-data-project/real-time_air_quality_data.csv`.

**Key Libraries:**

```python
import openmeteo_requests, requests_cache, pandas as pd
```

**Purpose:** Ensures cached API calls and retries to avoid request failures.

---

### 2️⃣ Data Normalization (Min-Max Scaling)

- The **carbon\_monoxide (CO)** range is scaled between 0–50 using `MinMaxScaler`.
- This keeps pollutant concentration ranges comparable before AQI computation.

**Output File:** `/content/drive/MyDrive/Big-data-project/modified_air_quality_data.csv`

---

### 3️⃣ AQI Calculation (CPCB Formula)

Each pollutant’s sub-index is calculated using the formula:

\(I_p = \frac{(I_{HI} - I_{LO})}{(BP_{HI} - BP_{LO})} (C_p - BP_{LO}) + I_{LO}\)

where:

- \(C_p\): pollutant concentration
- \(BP_{HI}\), \(BP_{LO}\): upper & lower breakpoints
- \(I_{HI}\), \(I_{LO}\): upper & lower AQI values

**AQI is the maximum of all sub-indices.**

**Output File:** `/content/drive/MyDrive/Big-data-project/updated_dataset_with_AQI.csv`

---

### 4️⃣ Missing Value Handling

- Missing values are replaced with the **median** of each column.
- Ensures consistent model input without distortion by outliers.

**Output File:** `/content/drive/MyDrive/Big-data-project/dataset_filled_with_median.csv`

---

### 5️⃣ Machine Learning Model Training

**Features:** `PM10, PM2.5, CO, NO2, SO2, O3`\
**Target:** `AQI`

**Models Used:**

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

Each model is trained to classify AQI into categories:

- Good, Moderate, Unhealthy for Sensitive Groups, Unhealthy, Very Unhealthy, Hazardous

**Models Saved To:**

```
/content/drive/MyDrive/Big-data-project/lr_model.pkl
/content/drive/MyDrive/Big-data-project/rf_model.pkl
/content/drive/MyDrive/Big-data-project/xgb_model.pkl
```

---

### 6️⃣ Model Evaluation

Metrics computed:

- **Accuracy, Precision, Recall, F1-score**
- **Confusion Matrices** (visualized using seaborn heatmaps)

Regression metrics:

- **Mean Absolute Error (MAE)**
- **R² Score**

Visualizations include scatter plots comparing **Actual vs. Predicted AQI**.

---

### 7️⃣ Future AQI Forecasting (Next 7 Days)

- Random hourly pollutant data is generated for 7 days.
- Each trained model predicts hourly AQI.
- Results are reshaped into heatmaps (Date × Hour).

**Visual Outputs:**

- Hourly AQI Predictions (Random Forest)
- Hourly AQI Predictions (XGBoost)
- Hourly AQI Predictions (Logistic Regression)

These visualizations help monitor daily AQI trends and hourly pollution intensity.

---

## 📊 Visualizations

- **Confusion Matrix:** Model accuracy visualization.
- **Scatter Plot:** Actual vs Predicted AQI.
- **Heatmaps:** Hourly AQI patterns for each ML model.

---

## 🧠 Key Insights

- Random Forest and XGBoost outperform Logistic Regression in accuracy.
- AQI trends can be tracked hourly for prediction-based alerting.
- Real-time AQI forecasting enables early warnings for pollution spikes.

---

## 🛠️ Tech Stack

| Category          | Tools/Frameworks                                                  |
| ----------------- | ----------------------------------------------------------------- |
| **Programming**   | Python 3.x                                                        |
| **Data Source**   | Open-Meteo Air Quality API                                        |
| **Libraries**     | pandas, numpy, scikit-learn, seaborn, matplotlib, joblib, xgboost |
| **Visualization** | Seaborn, Matplotlib                                               |
| **Model Storage** | Google Drive (joblib pickle files)                                |

---

## 📂 File Structure

```
Big-data-project/
│
├── real-time_air_quality_data.csv
├── modified_air_quality_data.csv
├── updated_dataset_with_AQI.csv
├── dataset_filled_with_median.csv
│
├── lr_model.pkl
├── rf_model.pkl
├── xgb_model.pkl
│
└── main_air_quality_pipeline.py (combined script)
```

---

## 🚀 How to Run

1. Clone or download the repository.
2. Open in **Google Colab** or **VS Code (with Python environment)**.
3. Update file paths to your Google Drive if needed.
4. Run the script sequentially.
5. View outputs: saved models, CSVs, and visualizations.

---

## 📈 Future Enhancements

- Integrate **real-time dashboards** using Grafana or Streamlit.
- Add **Deep Learning (LSTM)** models for temporal forecasting.
- Use **IoT sensor data** for city-wise AQI monitoring.
- Extend predictions to multiple cities dynamically.

---

## 🧾 References

- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [CPCB AQI Guidelines (India)](https://cpcb.nic.in/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)

---

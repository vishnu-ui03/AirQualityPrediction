# AQI Prediction Project Manual

This manual explains how to recreate, train, and run the AQI Prediction project whenever you need to build it again.

## 1. Project Folder Structure

Create this folder structure:

```text
AQI Prediction/
├── app/
│   └── app.py
├── data/
│   ├── generate_dataset.py
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
├── reports/
│   └── figures/
├── scripts/
│   ├── generate_notebook.py
│   └── train_model.py
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   └── prediction.py
├── requirements.txt
└── PROJECT_MANUAL.md
```

## 2. Install Python

Install Python 3.11 or newer.

Check Python:

```powershell
python --version
```

## 3. Create a Virtual Environment

From inside the project folder:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again.

## 4. Install Requirements

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The required packages are:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
lightgbm
streamlit
joblib
scipy
nbformat
```

## 5. Generate the Dataset

Run:

```powershell
python data\generate_dataset.py
```

This creates:

```text
data/raw/air_quality.csv
```

Expected output:

- About 52,000 rows
- 19 columns
- Pollutants, weather features, AQI, and AQI bucket

## 6. Train the Model

Run:

```powershell
python scripts\train_model.py
```

This creates:

```text
models/best_model.pkl
models/scaler.pkl
models/feature_names.pkl
data/processed/air_quality_model_ready.csv
reports/model_metrics.json
```

The Streamlit app needs these three model files:

```text
models/best_model.pkl
models/scaler.pkl
models/feature_names.pkl
```

Without them, the app will open but predictions will not work.

## 7. Generate the Notebook

Run:

```powershell
python scripts\generate_notebook.py
```

This creates:

```text
notebooks/AirQualityPrediction.ipynb
```

If Windows shows a Unicode printing error, run:

```powershell
$env:PYTHONUTF8='1'
python scripts\generate_notebook.py
```

## 8. Run the Streamlit App

Run:

```powershell
streamlit run app\app.py
```

Or:

```powershell
python -m streamlit run app\app.py
```

Open the app in your browser:

```text
http://localhost:8501
```

## 9. Full Rebuild Command Order

Use this order whenever you want to recreate everything:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python data\generate_dataset.py
python scripts\train_model.py
$env:PYTHONUTF8='1'
python scripts\generate_notebook.py
python -m streamlit run app\app.py
```

## 10. Important Files and Their Purpose

`data/generate_dataset.py`
: Creates the synthetic AQI dataset.

`src/preprocessing.py`
: Handles cleaning, missing values, feature engineering, scaling helpers, and preprocessing utilities.

`src/training.py`
: Contains reusable model training and saving functions.

`src/evaluation.py`
: Contains model evaluation metrics and plotting utilities.

`src/prediction.py`
: Contains AQI prediction, AQI category classification, color mapping, and batch prediction helpers.

`scripts/train_model.py`
: Main script for training the dashboard model and saving app-ready artifacts.

`scripts/generate_notebook.py`
: Creates the portfolio notebook.

`app/app.py`
: Streamlit dashboard for single predictions, batch CSV predictions, and visualizations.

## 11. Model Input Features

The dashboard model uses these 15 input features:

```text
PM2.5
PM10
NO
NO2
NOx
NH3
CO
SO2
O3
Benzene
Toluene
Xylene
Temperature
Humidity
Wind_Speed
```

Any CSV uploaded for batch prediction should contain these same columns.

## 12. Troubleshooting

### Problem: `ModuleNotFoundError`

Install requirements again:

```powershell
python -m pip install -r requirements.txt
```

Make sure the virtual environment is activated.

### Problem: App says model is not loaded

Run:

```powershell
python scripts\train_model.py
```

Then restart Streamlit.

### Problem: `streamlit` is not recognized

Use:

```powershell
python -m streamlit run app\app.py
```

### Problem: Notebook script gives Unicode error

Use:

```powershell
$env:PYTHONUTF8='1'
python scripts\generate_notebook.py
```

## 13. Quick Verification

After training, check that these files exist:

```text
models/best_model.pkl
models/scaler.pkl
models/feature_names.pkl
reports/model_metrics.json
```

Then run:

```powershell
python -m streamlit run app\app.py
```

If the dashboard opens and allows AQI prediction, the project is ready.

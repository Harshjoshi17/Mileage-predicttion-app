# Car Mileage Predictor (Streamlit)

## Overview
Streamlit app that predicts car mileage using a trained Random Forest model and suggests top cars based on your input specs.

## Project Structure
```
mileage_app-main/
  data/
    car_data.csv
  model/
    model.pkl
    scaler.pkl
  mileage_app.py
  train_model.py
  README.md
```

## Prerequisites
- Python 3.9+
- pip

## Setup
1) Create and activate a virtual environment (recommended):
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# cmd
.\.venv\Scripts\activate.bat
```

2) Install dependencies:
```bash
pip install --upgrade pip
pip install streamlit scikit-learn pandas numpy
```

## Run the App
From the project root (`mileage_app-main`):
```bash
streamlit run mileage_app.py
```
It will open in your browser (default: `http://localhost:8501`).

## Train/Re-train the Model (optional)
`train_model.py` loads `data/car_data.csv`, trains a Random Forest, and saves artifacts to `model/`.
```bash
python train_model.py
```

## Notes
- The app expects files at:
  - Dataset: `data/car_data.csv`
  - Artifacts: `model/model.pkl`, `model/scaler.pkl`
- If you have the files in the root, move them into the folders above.

## Troubleshooting
- Port already in use: run with a different port
  ```bash
  streamlit run mileage_app.py --server.port 8502
  ```
- Missing packages: ensure `pip install streamlit scikit-learn pandas numpy` completed successfully.
- Paths: make sure the `data/` and `model/` folders exist and contain the required files.
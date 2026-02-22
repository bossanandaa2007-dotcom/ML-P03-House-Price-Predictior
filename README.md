# ML-P03 House Price Predictor

This project predicts house price from:
- `area`
- `bedrooms`
- `bathrooms`

It learns from previous data in `data/house_prices.csv`.

## Core Flow

`src/predict.py` now does the full flow:
1. Checks model file.
2. If model is missing or CSV is newer, it trains automatically from `data/house_prices.csv`.
3. Asks you for `area`, `bedrooms`, `bathrooms`.
4. Predicts price.
5. Saves result to `outputs/predictions.csv`.

You do not need to run training manually each time.

## Project Structure

```text
ML-P03 House Price Predictior/
+-- data/
|   +-- house_prices.csv
+-- models/
|   +-- house_price_model.joblib
+-- outputs/
|   +-- metrics.txt
|   +-- predictions.csv
+-- src/
|   +-- train.py
|   +-- predict.py
+-- requirements.txt
+-- README.md
```

## Packages

From `requirements.txt`:
- `numpy`
- `pandas`
- `scikit-learn`
- `joblib`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset Format

File: `data/house_prices.csv`

Required columns:
- `area`
- `bedrooms`
- `bathrooms`
- `price`

Example:

```csv
area,bedrooms,bathrooms,price
1200,3,2,450000
1500,3,2,520000
1800,4,3,650000
```

## Run

```powershell
python src\predict.py
```

It will ask:
- Enter area
- Enter bedrooms
- Enter bathrooms

Then it prints predicted amount and writes `outputs/predictions.csv`.

## Optional Manual Training

If you want to train only:

```powershell
python src\train.py
```

## Code Summary

### `src/train.py`
- Reads CSV data.
- Validates required columns.
- Trains `StandardScaler + LinearRegression`.
- Saves model to `models/house_price_model.joblib`.
- Saves metrics to `outputs/metrics.txt`.

### `src/predict.py`
- Auto-trains if model is missing/outdated compared to CSV.
- Takes interactive user input for features.
- Predicts and saves output to `outputs/predictions.csv`.

## Author

Prepared by **Codex (GPT-5)**.

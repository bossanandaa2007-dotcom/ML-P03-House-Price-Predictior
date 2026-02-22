import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression


DATA_PATH = os.path.join("data", "house_prices.csv")
MODEL_PATH = os.path.join("models", "house_price_model.joblib")
METRICS_PATH = os.path.join("outputs", "metrics.txt")


def train_and_save_model():
    if not os.path.exists(DATA_PATH) or os.path.getsize(DATA_PATH) == 0:
        raise ValueError(
            f"{DATA_PATH} is missing or empty. Add training rows with columns "
            "'area,bedrooms,bathrooms,price'."
        )

    df = pd.read_csv(DATA_PATH)

    target_col = "price"
    feature_cols = ["area", "bedrooms", "bathrooms"]
    required_cols = feature_cols + [target_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {DATA_PATH}: {missing}")
    if len(df) < 2:
        raise ValueError("Need at least 2 rows in CSV to train the model.")

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LinearRegression())
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        f.write("House Price Predictor (Linear Regression)\n")
        f.write(f"Features: {feature_cols}\n\n")
        f.write(f"MAE  = {mae:.4f}\n")
        f.write(f"MSE  = {mse:.4f}\n")
        f.write(f"RMSE = {rmse:.4f}\n")
        f.write(f"R2   = {r2:.4f}\n")

    return model


def main():
    train_and_save_model()
    print("Training complete!")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    main()

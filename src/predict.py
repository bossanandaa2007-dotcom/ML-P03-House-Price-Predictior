import os
import joblib
import pandas as pd
from train import train_and_save_model, DATA_PATH

MODEL_PATH = os.path.join("models", "house_price_model.joblib")
OUTPUT_PRED_PATH = os.path.join("outputs", "predictions.csv")


def prompt_float(label):
    while True:
        raw = input(f"Enter {label}: ").strip()
        try:
            return float(raw)
        except ValueError:
            print(f"Invalid {label}. Please enter a numeric value.")


def prompt_int(label):
    while True:
        raw = input(f"Enter {label}: ").strip()
        try:
            return int(raw)
        except ValueError:
            print(f"Invalid {label}. Please enter an integer value.")


def main():
    needs_training = (
        (not os.path.exists(MODEL_PATH)) or
        (
            os.path.exists(DATA_PATH) and
            os.path.getmtime(DATA_PATH) > os.path.getmtime(MODEL_PATH)
        )
    )

    if needs_training:
        print("Training model from CSV data...")
        train_and_save_model()

    area = prompt_float("area")
    bedrooms = prompt_int("bedrooms")
    bathrooms = prompt_int("bathrooms")

    new_data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms]
    })

    model = joblib.load(MODEL_PATH)
    preds = model.predict(new_data)

    new_data["predicted_price"] = preds
    os.makedirs("outputs", exist_ok=True)
    new_data.to_csv(OUTPUT_PRED_PATH, index=False)

    print("Prediction complete!")
    print(
        f"Predicted house price for area={area}, bedrooms={bedrooms}, bathrooms={bathrooms}: "
        f"{preds[0]:.2f}"
    )
    print(f"Saved predictions to: {OUTPUT_PRED_PATH}")


if __name__ == "__main__":
    main()

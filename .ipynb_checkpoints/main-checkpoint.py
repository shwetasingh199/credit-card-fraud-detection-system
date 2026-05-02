from src.data_loader import load_data
from src.split_data import time_aware_split
from src.preprocess import preprocess
from src.model import train_model
from src.threshold import find_best_threshold
from src.evaluate import evaluate

import joblib
import os

print("🚀 FRAUD DETECTION PIPELINE STARTED")

def main():

    # =========================
    # 1. LOAD DATA
    # =========================
    path = "data/raw/creditcard.csv"
    df = load_data(path)

    print("✔ Data Loaded:", df.shape)

    df = load_data(path)

    # 🔥 SAFETY FIX
    if "Time" in df.columns:
        df = df.drop("Time", axis=1)

    print("✔ Data Loaded:", df.shape)

    # =========================
    # 2. TRAIN TEST SPLIT (TIME-AWARE)
    # =========================
    X_train, X_test, y_train, y_test = time_aware_split(df)

    print("✔ Data Split Done")

    # =========================
    # 3. PREPROCESSING
    # =========================
    X_train, X_test, scaler = preprocess(X_train, X_test)

    print("✔ Preprocessing Done")

    df = df.sample(frac=0.3, random_state=42)  # use 30% data only

    # =========================
    # 4. TRAIN MODEL
    # =========================
    model = train_model(X_train, y_train)

    print("✔ Model Training Completed")

    # =========================
    # 5. THRESHOLD TUNING
    # =========================
    best_threshold = find_best_threshold(model, X_test, y_test)

    print("✔ Best Threshold Found:", best_threshold)

    # =========================
    # 6. EVALUATION
    # =========================
    evaluate(model, X_test, y_test)

    # =========================
    # 7. SAVE MODEL + SCALER
    # =========================
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/fraud_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("✔ Model Saved Successfully")

    # Save threshold for Streamlit use
    joblib.dump(best_threshold, "models/threshold.pkl")

    print("🚀 PIPELINE COMPLETED SUCCESSFULLY")

# =========================
if __name__ == "__main__":
    main()
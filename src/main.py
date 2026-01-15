import numpy as np
from data_loader import load_data
from preprocess import preprocess_data
from classical_model import train_classical_model
from quantum_model import quantum_accuracy

DATA_PATH = "../dataset/soil_climate_data.csv"


def manual_input():
    print("\n===== ENTER FARM & CLIMATE DETAILS =====")

    print("\nSoil Type:")
    print("0 → Black | 1 → Red | 2 → Sandy | 3 → Clay")
    soil_type = int(input("Enter soil type code: "))

    farm_size = float(input("Farm size (acres): "))

    print("\nIrrigation Available:")
    print("0 → No | 1 → Yes")
    irrigation = int(input("Enter irrigation availability: "))

    soil_ph = float(input("Soil pH (5.5 – 8.5): "))
    temperature = float(input("Temperature (°C): "))
    rainfall = float(input("Rainfall (mm): "))
    humidity = float(input("Humidity (%): "))

    return [
        soil_type,
        farm_size,
        irrigation,
        soil_ph,
        temperature,
        rainfall,
        humidity
    ]


def main():
    print("\n=== QML-Enhanced Agri Planning System ===")

    # Load dataset
    df = load_data(DATA_PATH)

    # Preprocess & train
    X_train, X_test, y_train, y_test, scaler, features, crop_map = preprocess_data(df)

    model, classical_acc = train_classical_model(
        X_train, X_test, y_train, y_test
    )

    quantum_acc = quantum_accuracy(X_test, y_test)

    # 👇 THIS WAS MISSING EARLIER
    user_values = manual_input()

    user_scaled = scaler.transform([user_values])
    prediction = model.predict(user_scaled)[0]

    print("\n========== RESULT ==========")
    print("🌾 Predicted Crop Type:", crop_map[prediction])

    print("\n========== MODEL ACCURACY ==========")
    print(f"✔ Classical ML Accuracy : {classical_acc * 100:.2f}%")
    print(f"✔ Quantum ML Accuracy   : {quantum_acc * 100:.2f}%")
    print("===================================")


# 👇 THIS IS CRITICAL
if __name__ == "__main__":
    main()

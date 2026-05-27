"""
predict.py — Predict house prices for new inputs
=================================================
Usage:
    python predict.py                      # use built-in example houses
    python predict.py --csv new_houses.csv # predict from a CSV file
"""

import argparse
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

MODEL_PATH  = "saved_model/house_price_model.keras"
SCALER_PATH = "saved_model/scaler.pkl"

# California Housing feature order
FEATURE_NAMES = [
    "MedInc",       # median income in block (in $10,000s)
    "HouseAge",     # median house age (years)
    "AveRooms",     # avg rooms per household
    "AveBedrms",    # avg bedrooms per household
    "Population",   # block population
    "AveOccup",     # avg occupants per household
    "Latitude",
    "Longitude",
]


def load_artifacts():
    model  = keras.models.load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def predict(model, scaler, X_raw: np.ndarray) -> np.ndarray:
    """Scale raw features → model → price in $100k units."""
    X_scaled = scaler.transform(X_raw)
    return model.predict(X_scaled, verbose=0).flatten()


def print_results(houses: list[dict], prices: np.ndarray):
    print("\n" + "=" * 60)
    print(f"  {'House':<6} {'Key details':<35} {'Predicted price'}")
    print("=" * 60)
    for i, (house, price) in enumerate(zip(houses, prices)):
        detail = f"Inc={house['MedInc']:.1f}  Age={house['HouseAge']}yr  Lat={house['Latitude']}"
        print(f"  {i+1:<6} {detail:<35} ${price * 100:.1f}k")
    print("=" * 60)


def plot_bar(houses: list[dict], prices: np.ndarray):
    labels = [
        f"House {i+1}\n(Inc={h['MedInc']:.1f}, Age={h['HouseAge']}yr)"
        for i, h in enumerate(houses)
    ]
    colors = ["#2ecc71" if p < 2 else "#e67e22" if p < 4 else "#e74c3c" for p in prices]

    fig, ax = plt.subplots(figsize=(max(8, len(prices) * 1.5), 5))
    bars = ax.bar(labels, prices * 100, color=colors, edgecolor="white", linewidth=0.5)

    # Value labels on bars
    for bar, price in zip(bars, prices):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"${price * 100:.0f}k",
            ha="center", va="bottom", fontsize=11, fontweight="bold"
        )

    ax.set_ylabel("Predicted Price (USD)")
    ax.set_title("House Price Predictions")
    ax.set_ylim(0, max(prices * 100) * 1.2)
    ax.grid(True, axis="y", alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    plt.tight_layout()
    plt.savefig("predicted_prices.png", dpi=150)
    print("\nBar chart saved → predicted_prices.png")
    plt.show()


# ─── Built-in example houses ─────────────────────────────────────────────────
EXAMPLE_HOUSES = [
    # Feature order: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Lat, Lon
    {
        "label": "Modest SF suburb",
        "MedInc": 3.5, "HouseAge": 25, "AveRooms": 5.0, "AveBedrms": 1.1,
        "Population": 800, "AveOccup": 3.0, "Latitude": 37.6, "Longitude": -122.1,
    },
    {
        "label": "Luxury coastal",
        "MedInc": 9.0, "HouseAge": 10, "AveRooms": 7.5, "AveBedrms": 1.0,
        "Population": 400, "AveOccup": 2.5, "Latitude": 34.0, "Longitude": -118.5,
    },
    {
        "label": "Inland affordable",
        "MedInc": 2.0, "HouseAge": 40, "AveRooms": 4.5, "AveBedrms": 1.3,
        "Population": 1500, "AveOccup": 4.0, "Latitude": 36.5, "Longitude": -119.5,
    },
    {
        "label": "Mid-range family",
        "MedInc": 5.5, "HouseAge": 20, "AveRooms": 6.0, "AveBedrms": 1.05,
        "Population": 600, "AveOccup": 2.8, "Latitude": 37.3, "Longitude": -121.9,
    },
]


def houses_to_array(houses: list[dict]) -> np.ndarray:
    return np.array([[h[f] for f in FEATURE_NAMES] for h in houses], dtype="float32")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="House Price Predictor — Inference")
    parser.add_argument("--csv", type=str, default=None,
                        help="CSV file with columns matching FEATURE_NAMES")
    args = parser.parse_args()

    print("Loading model and scaler...")
    model, scaler = load_artifacts()

    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
        missing = [c for c in FEATURE_NAMES if c not in df.columns]
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")
        X_raw  = df[FEATURE_NAMES].values.astype("float32")
        houses = df[FEATURE_NAMES].to_dict("records")
        prices = predict(model, scaler, X_raw)
        print_results(houses, prices)
        plot_bar(houses, prices)
    else:
        print("\nUsing built-in example houses...\n")
        X_raw  = houses_to_array(EXAMPLE_HOUSES)
        prices = predict(model, scaler, X_raw)

        for house, price in zip(EXAMPLE_HOUSES, prices):
            print(f"  {house['label']:<22} → ${price * 100:.1f}k")

        plot_bar(EXAMPLE_HOUSES, prices)

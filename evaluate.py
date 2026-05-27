"""
evaluate.py — Detailed evaluation, error analysis & visualisations
===================================================================
Run:  python evaluate.py
"""

import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

MODEL_PATH  = "saved_model/house_price_model.keras"
SCALER_PATH = "saved_model/scaler.pkl"
SEED        = 42

FEATURE_NAMES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


def load_test_data():
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split

    housing = fetch_california_housing()
    X, y = housing.data, housing.target

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.15, random_state=SEED)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    X_test_scaled = scaler.transform(X_test)
    return X_test_scaled, y_test, X_test   # scaled, raw target, raw features


def compute_metrics(y_true, y_pred):
    residuals = y_pred - y_true
    mae  = np.mean(np.abs(residuals))
    mse  = np.mean(residuals ** 2)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs(residuals / y_true)) * 100
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    within_10 = np.mean(np.abs(residuals / y_true) < 0.10) * 100
    within_20 = np.mean(np.abs(residuals / y_true) < 0.20) * 100

    metrics = {
        "MAE (×$100k)":     mae,
        "MAE ($)":          mae * 100_000,
        "RMSE (×$100k)":    rmse,
        "RMSE ($)":         rmse * 100_000,
        "MAPE (%)":         mape,
        "R² Score":         r2,
        "Within 10%":       within_10,
        "Within 20%":       within_20,
    }
    return metrics, residuals


def print_metrics(metrics):
    print("\n" + "=" * 50)
    print("  EVALUATION METRICS")
    print("=" * 50)
    for key, val in metrics.items():
        if "%" in key or "Score" in key or "Within" in key:
            print(f"  {key:<22}: {val:.2f}{'%' if 'Within' in key else ''}")
        elif "$)" in key:
            print(f"  {key:<22}: ${val:,.0f}")
        else:
            print(f"  {key:<22}: {val:.4f}")
    print("=" * 50)


def error_by_price_bucket(y_true, y_pred):
    """Break down MAE per price range bucket."""
    buckets = [
        (0,   1.5, "< $150k"),
        (1.5, 2.5, "$150k–$250k"),
        (2.5, 3.5, "$250k–$350k"),
        (3.5, 5.0, "$350k–$500k"),
        (5.0, 999, "> $500k"),
    ]
    print("\n  Error breakdown by price range:")
    print(f"  {'Range':<18} {'Count':>7} {'MAE ($)':>12} {'Within 20%':>12}")
    print("  " + "-" * 55)
    for lo, hi, label in buckets:
        mask = (y_true >= lo) & (y_true < hi)
        if mask.sum() == 0:
            continue
        mae_bucket = np.mean(np.abs(y_pred[mask] - y_true[mask])) * 100_000
        w20 = np.mean(np.abs((y_pred[mask] - y_true[mask]) / y_true[mask]) < 0.20) * 100
        print(f"  {label:<18} {mask.sum():>7} {mae_bucket:>11,.0f} {w20:>11.1f}%")


def full_dashboard(y_true, y_pred, residuals, X_raw):
    """4-panel evaluation dashboard."""
    fig = plt.figure(figsize=(16, 11))
    gs  = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.30)

    # Panel 1 — Actual vs Predicted
    ax1 = fig.add_subplot(gs[0, 0])
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax1.scatter(y_true, y_pred, alpha=0.25, s=8, color="#3498db", rasterized=True)
    ax1.plot([mn, mx], [mn, mx], "r--", linewidth=1.5)
    ax1.fill_between([mn, mx], [mn*0.8, mx*0.8], [mn*1.2, mx*1.2],
                     alpha=0.08, color="orange", label="±20% band")
    ax1.set_xlabel("Actual price ($100k)")
    ax1.set_ylabel("Predicted price ($100k)")
    ax1.set_title("Actual vs Predicted")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.25)

    # Panel 2 — Residuals histogram
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(residuals, bins=80, color="#2ecc71", edgecolor="white", linewidth=0.3)
    ax2.axvline(0,             color="red",    linestyle="--", linewidth=1.5, label="Zero")
    ax2.axvline(residuals.mean(), color="navy", linestyle="-", linewidth=1.2,
                label=f"Mean={residuals.mean():.3f}")
    ax2.set_xlabel("Residual ($100k)")
    ax2.set_ylabel("Count")
    ax2.set_title("Residuals Distribution")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.25)

    # Panel 3 — Residuals vs Predicted (heteroscedasticity check)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(y_pred, residuals, alpha=0.2, s=8, color="#9b59b6", rasterized=True)
    ax3.axhline(0, color="red", linestyle="--", linewidth=1.3)
    ax3.set_xlabel("Predicted price ($100k)")
    ax3.set_ylabel("Residual")
    ax3.set_title("Residuals vs Fitted")
    ax3.grid(True, alpha=0.25)

    # Panel 4 — Error % by actual price
    ax4 = fig.add_subplot(gs[1, 1])
    pct_err = np.abs(residuals / y_true) * 100
    ax4.scatter(y_true, pct_err, alpha=0.2, s=8, color="#e67e22", rasterized=True)
    ax4.axhline(10, color="green",  linestyle="--", linewidth=1.2, label="10% line")
    ax4.axhline(20, color="orange", linestyle="--", linewidth=1.2, label="20% line")
    ax4.set_ylim(0, 80)
    ax4.set_xlabel("Actual price ($100k)")
    ax4.set_ylabel("Absolute % error")
    ax4.set_title("Error % vs Actual Price")
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.25)

    plt.suptitle("House Price Predictor — Evaluation Dashboard", fontsize=14, y=1.01)
    plt.savefig("evaluation_dashboard.png", dpi=150, bbox_inches="tight")
    print("\nEvaluation dashboard saved → evaluation_dashboard.png")
    plt.show()


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading model and test data...")
    model                     = keras.models.load_model(MODEL_PATH)
    X_test_scaled, y_test, X_raw = load_test_data()

    y_pred    = model.predict(X_test_scaled, verbose=0).flatten()
    metrics, residuals = compute_metrics(y_test, y_pred)

    print_metrics(metrics)
    error_by_price_bucket(y_test, y_pred)
    full_dashboard(y_test, y_pred, residuals, X_raw)

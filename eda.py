"""
eda.py — Exploratory Data Analysis for California Housing
=========================================================
Run this BEFORE training to understand the dataset.
Run:  python eda.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

FEATURE_NAMES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
FEATURE_LABELS = {
    "MedInc":     "Median Income ($10k)",
    "HouseAge":   "House Age (years)",
    "AveRooms":   "Avg Rooms",
    "AveBedrms":  "Avg Bedrooms",
    "Population": "Block Population",
    "AveOccup":   "Avg Occupants",
    "Latitude":   "Latitude",
    "Longitude":  "Longitude",
}


def load():
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing()
    return housing.data, housing.target, housing.feature_names


def print_stats(X, y, feature_names):
    import pandas as pd
    df = pd.DataFrame(X, columns=feature_names)
    df["Price"] = y

    print("\n── Dataset Summary ─────────────────────────────────────")
    print(f"  Rows    : {df.shape[0]:,}")
    print(f"  Features: {df.shape[1] - 1}")
    print(f"\n── Descriptive Statistics ──────────────────────────────")
    stats = df.describe().T[["mean", "std", "min", "50%", "max"]]
    stats.columns = ["Mean", "Std", "Min", "Median", "Max"]
    print(stats.to_string())

    missing = df.isnull().sum().sum()
    print(f"\n  Missing values: {missing} {'✓ None!' if missing == 0 else '⚠ Found!'}")


def plot_distributions(X, y, feature_names):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    axes = axes.flatten()

    for i, (name, ax) in enumerate(zip(feature_names, axes)):
        ax.hist(X[:, i], bins=50, color="#3498db", edgecolor="white", linewidth=0.3)
        ax.set_title(FEATURE_LABELS.get(name, name), fontsize=10)
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.25)

    # Target distribution in last subplot
    axes[-1].hist(y, bins=60, color="#e74c3c", edgecolor="white", linewidth=0.3)
    axes[-1].set_title("Price ($100k)  ← TARGET", fontsize=10)
    axes[-1].set_ylabel("Count")
    axes[-1].grid(True, alpha=0.25)

    plt.suptitle("Feature & Target Distributions", fontsize=13)
    plt.tight_layout()
    plt.savefig("eda_distributions.png", dpi=150)
    print("Saved → eda_distributions.png")
    plt.show()


def plot_correlation(X, y, feature_names):
    import numpy as np
    data = np.column_stack([X, y])
    names = list(feature_names) + ["Price"]
    corr = np.corrcoef(data.T)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Pearson r")

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)

    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs(corr[i,j]) < 0.6 else "white")

    ax.set_title("Correlation Matrix", fontsize=13)
    plt.tight_layout()
    plt.savefig("eda_correlation.png", dpi=150)
    print("Saved → eda_correlation.png")
    plt.show()


def plot_geo_heatmap(X, y, feature_names):
    """Plot house prices on a California map using lat/lon."""
    lat_idx = list(feature_names).index("Latitude")
    lon_idx = list(feature_names).index("Longitude")

    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(
        X[:, lon_idx], X[:, lat_idx],
        c=y, cmap="plasma", alpha=0.4, s=2, rasterized=True
    )
    plt.colorbar(sc, ax=ax, label="Median house price ($100k)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("California Housing Prices — Geographic Distribution")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig("eda_geo_map.png", dpi=150)
    print("Saved → eda_geo_map.png")
    plt.show()


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  EDA — California Housing Dataset")
    print("=" * 50)

    X, y, feature_names = load()
    print_stats(X, y, feature_names)
    plot_distributions(X, y, feature_names)
    plot_correlation(X, y, feature_names)
    plot_geo_heatmap(X, y, feature_names)

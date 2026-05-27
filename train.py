"""
House Price Predictor — TensorFlow / Keras
==========================================
Dataset  : California Housing (sklearn built-in, ~20,000 samples)
Target   : Median house price (in $100,000 units)
Model    : Deep fully-connected neural network with BatchNorm + Dropout
Run      : python train.py
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ─── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ─── Hyperparameters ─────────────────────────────────────────────────────────
BATCH_SIZE    = 64
EPOCHS        = 100
LEARNING_RATE = 0.001
VAL_SPLIT     = 0.15        # 15% for validation
TEST_SPLIT    = 0.15        # 15% held-out test set
MODEL_PATH    = "saved_model/house_price_model.keras"

# ─── 1. Load & Explore Data ───────────────────────────────────────────────────
def load_data():
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    print("Loading California Housing dataset...")
    housing = fetch_california_housing()

    X, y = housing.data, housing.target   # y in $100k units
    feature_names = list(housing.feature_names)

    print(f"\nDataset shape : {X.shape}")
    print(f"Target range  : ${y.min()*100:.0f}k – ${y.max()*100:.0f}k")
    print(f"Features      : {feature_names}\n")

    # Train / test split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=SEED
    )
    # Train / val split from the training portion
    val_ratio = VAL_SPLIT / (1 - TEST_SPLIT)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio, random_state=SEED
    )

    # Standardise features (zero mean, unit variance)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    print(f"Train samples : {X_train.shape[0]}")
    print(f"Val   samples : {X_val.shape[0]}")
    print(f"Test  samples : {X_test.shape[0]}")

    # Save scaler for inference
    import pickle
    os.makedirs("saved_model", exist_ok=True)
    with open("saved_model/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("Scaler saved  → saved_model/scaler.pkl")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_names


# ─── 2. Build the Model ───────────────────────────────────────────────────────
def build_model(input_dim: int) -> keras.Model:
    """
    Architecture:
        Input(8) → Dense(256) → BN → ReLU → Dropout(0.3)
                 → Dense(128) → BN → ReLU → Dropout(0.3)
                 → Dense(64)  → BN → ReLU → Dropout(0.2)
                 → Dense(32)  → ReLU
                 → Dense(1)   → linear output (price)
    """
    inputs = keras.Input(shape=(input_dim,), name="features")

    x = layers.Dense(256, name="fc1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.Dropout(0.3, name="drop1")(x)

    x = layers.Dense(128, name="fc2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.Dropout(0.3, name="drop2")(x)

    x = layers.Dense(64, name="fc3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("relu", name="relu3")(x)
    x = layers.Dropout(0.2, name="drop3")(x)

    x = layers.Dense(32, activation="relu", name="fc4")(x)

    # Linear output for regression
    output = layers.Dense(1, name="price_output")(x)

    model = keras.Model(inputs, output, name="HousePriceNet")
    return model


# ─── 3. Compile & Train ──────────────────────────────────────────────────────
def train_model(model, X_train, y_train, X_val, y_val):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=[
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=7, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH, monitor="val_loss",
            save_best_only=True, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    return history


# ─── 4. Evaluate ─────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    results = model.evaluate(X_test, y_test, verbose=0)
    mse, mae, rmse = results

    print("\n" + "=" * 45)
    print("  TEST SET RESULTS")
    print("=" * 45)
    print(f"  MSE  (Mean Sq. Error)     : {mse:.4f}")
    print(f"  RMSE (Root MSE)           : {rmse:.4f}  (×$100k = ${rmse*100:.1f}k)")
    print(f"  MAE  (Mean Abs. Error)    : {mae:.4f}  (×$100k = ${mae*100:.1f}k)")
    print("=" * 45)

    y_pred = model.predict(X_test, verbose=0).flatten()
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - y_test.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    print(f"  R² Score                  : {r2:.4f}")
    print("=" * 45 + "\n")

    return y_pred


# ─── 5. Plots ────────────────────────────────────────────────────────────────
def plot_training_curves(history):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, metric, title in zip(
        axes,
        ["loss", "mae", "rmse"],
        ["MSE Loss", "MAE", "RMSE"],
    ):
        ax.plot(history.history[metric],     label="Train")
        ax.plot(history.history[f"val_{metric}"], label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Training Curves — House Price Predictor", fontsize=13)
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Saved → training_curves.png")
    plt.show()


def plot_predictions(y_test, y_pred):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter: actual vs predicted
    mn = min(y_test.min(), y_pred.min())
    mx = max(y_test.max(), y_pred.max())
    axes[0].scatter(y_test, y_pred, alpha=0.35, s=10, color="#3498db")
    axes[0].plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect prediction")
    axes[0].set_xlabel("Actual price ($100k)")
    axes[0].set_ylabel("Predicted price ($100k)")
    axes[0].set_title("Actual vs Predicted")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Residuals histogram
    residuals = y_pred - y_test
    axes[1].hist(residuals, bins=60, color="#2ecc71", edgecolor="white", linewidth=0.4)
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residual (Predicted − Actual, $100k)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Residuals  (mean={residuals.mean():.3f}, std={residuals.std():.3f})")
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Model Predictions — House Price Predictor", fontsize=13)
    plt.tight_layout()
    plt.savefig("predictions.png", dpi=150)
    print("Saved → predictions.png")
    plt.show()


def plot_feature_importance(model, feature_names, X_sample):
    """
    Approximate feature importance via input-gradient magnitudes.
    """
    X_tensor = tf.constant(X_sample[:500].astype("float32"))

    with tf.GradientTape() as tape:
        tape.watch(X_tensor)
        preds = model(X_tensor, training=False)

    grads = tape.gradient(preds, X_tensor)           # (500, 8)
    importance = tf.reduce_mean(tf.abs(grads), axis=0).numpy()
    importance = importance / importance.sum()        # normalise to sum=1

    sorted_idx = np.argsort(importance)
    sorted_imp = importance[sorted_idx]
    sorted_names = [feature_names[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#e74c3c" if v == sorted_imp.max() else "#3498db" for v in sorted_imp]
    ax.barh(sorted_names, sorted_imp * 100, color=colors)
    ax.set_xlabel("Relative importance (%)")
    ax.set_title("Feature Importance (gradient-based)")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    print("Saved → feature_importance.png")
    plt.show()


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs("saved_model", exist_ok=True)

    print("=" * 50)
    print("   House Price Predictor — TensorFlow")
    print("=" * 50)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_names = load_data()

    model = build_model(input_dim=X_train.shape[1])

    history = train_model(model, X_train, y_train, X_val, y_val)

    y_pred = evaluate_model(model, X_test, y_test)

    plot_training_curves(history)
    plot_predictions(y_test, y_pred)
    plot_feature_importance(model, feature_names, X_train)

    print("\nDone! Saved files:")
    print("  saved_model/house_price_model.keras")
    print("  saved_model/scaler.pkl")

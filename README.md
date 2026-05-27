# House Price Predictor — TensorFlow

A deep regression neural network that predicts California median house prices.
Expected **R² ≈ 0.84**, **MAE ≈ $34k** on the held-out test set.

---

## Project structure

```
house_price/
├── eda.py            # Explore & visualise the dataset (run first)
├── train.py          # Build, train, and save the model
├── predict.py        # Predict prices for new houses
├── evaluate.py       # Full evaluation dashboard
├── requirements.txt
└── README.md

After training:
saved_model/
├── house_price_model.keras
└── scaler.pkl        # StandardScaler fitted on training data
```

---

## Quick start

```bash
# 1 — Install
pip install -r requirements.txt

# 2 — Explore the data (optional but recommended)
python eda.py

# 3 — Train
python train.py

# 4 — Predict on example houses
python predict.py

# 5 — Predict from your own CSV  (columns must match FEATURE_NAMES)
python predict.py --csv my_houses.csv

# 6 — Full evaluation report
python evaluate.py
```

---

## Dataset: California Housing (sklearn)

| Property         | Value                  |
|------------------|------------------------|
| Samples          | 20,640                 |
| Features         | 8                      |
| Target           | Median house price ($100k) |
| Source           | 1990 US Census         |

### Features

| Feature      | Description                        |
|--------------|------------------------------------|
| MedInc       | Median income in block ($10k)      |
| HouseAge     | Median house age (years)           |
| AveRooms     | Average rooms per household        |
| AveBedrms    | Average bedrooms per household     |
| Population   | Block population                   |
| AveOccup     | Average occupants per household    |
| Latitude     | Block latitude                     |
| Longitude    | Block longitude                    |

---

## Model architecture

```
Input (8 features)
  └─ Dense(256) → BatchNorm → ReLU → Dropout(0.3)
       └─ Dense(128) → BatchNorm → ReLU → Dropout(0.3)
            └─ Dense(64) → BatchNorm → ReLU → Dropout(0.2)
                 └─ Dense(32) → ReLU
                      └─ Dense(1)  ← linear, no activation
```

**Total parameters: ~73,000**

---

## Training configuration

| Setting           | Value                           |
|-------------------|---------------------------------|
| Loss              | MSE (Mean Squared Error)        |
| Optimizer         | Adam (lr = 0.001)               |
| LR scheduler      | ReduceLROnPlateau (patience=7)  |
| Early stopping    | patience=15, restore best weights |
| Batch size        | 64                              |
| Max epochs        | 100                             |
| Train / Val / Test| 70% / 15% / 15%                 |
| Preprocessing     | StandardScaler (zero-mean, unit variance) |

---

## Expected results

| Metric       | Value          |
|--------------|----------------|
| R² Score     | ~0.84          |
| MAE          | ~$33–36k       |
| RMSE         | ~$47–52k       |
| Within 10%   | ~55–60%        |
| Within 20%   | ~80–85%        |

---

## Output files generated

| File                      | Contents                              |
|---------------------------|---------------------------------------|
| `training_curves.png`     | MSE / MAE / RMSE vs epoch             |
| `predictions.png`         | Actual vs predicted + residuals       |
| `feature_importance.png`  | Gradient-based feature ranking        |
| `evaluation_dashboard.png`| 4-panel full analysis                 |
| `eda_distributions.png`   | Feature & target histograms           |
| `eda_correlation.png`     | Pearson correlation heatmap           |
| `eda_geo_map.png`         | Geographic price scatter map          |

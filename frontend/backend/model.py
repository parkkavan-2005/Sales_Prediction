"""
model.py
--------
Random Forest based sales forecasting model.

Trains a RandomForestRegressor on the synthetic retail dataset to predict
`revenue` from operational + calendar features, and exposes helpers to:
  - train() / save the model, encoders and metrics to disk
  - load the saved model bundle
  - predict a single scenario, returning a point estimate PLUS a
    forecast confidence band derived from the spread of individual
    trees in the forest (min / mean-std / mean+std / max)
  - return feature importances for the "model instrumentation" panel
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "sales_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "sales_rf_model.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

FEATURE_COLUMNS = [
    "store_id_enc",
    "category_enc",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "promotion",
    "price",
    "competitor_price",
    "marketing_spend",
    "footfall",
    "temperature",
]
TARGET_COLUMN = "revenue"


def _load_raw_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        from data_generator import generate_dataset  # local import to avoid cost unless needed

        df = generate_dataset()
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


def train(n_estimators: int = 300, max_depth: int = 14, random_state: int = 42) -> dict:
    """Train the Random Forest model and persist model + encoders + metrics."""
    df = _load_raw_data()

    store_encoder = LabelEncoder()
    category_encoder = LabelEncoder()
    df["store_id_enc"] = store_encoder.fit_transform(df["store_id"])
    df["category_enc"] = category_encoder.fit_transform(df["category"])

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mape = float(np.mean(np.abs((y_test - preds) / y_test.replace(0, np.nan))) * 100)

    importances = dict(
        sorted(
            zip(FEATURE_COLUMNS, model.feature_importances_.tolist()),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    metrics = {
        "r2": round(float(r2), 4),
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
        "mape": round(float(mape), 2),
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_importances": importances,
        "stores": store_encoder.classes_.tolist(),
        "categories": category_encoder.classes_.tolist(),
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "store_encoder": store_encoder,
            "category_encoder": category_encoder,
            "feature_columns": FEATURE_COLUMNS,
        },
        MODEL_PATH,
    )
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def load_bundle():
    if not os.path.exists(MODEL_PATH):
        train()
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    if not os.path.exists(METRICS_PATH):
        return train()
    with open(METRICS_PATH) as f:
        return json.load(f)


def predict(payload: dict) -> dict:
    """
    payload keys: store_id, category, day_of_week, month, is_weekend,
                  is_holiday, promotion, price, competitor_price,
                  marketing_spend, footfall, temperature
    Returns point estimate + a confidence band built from the spread
    of predictions across every tree in the forest.
    """
    bundle = load_bundle()
    model: RandomForestRegressor = bundle["model"]
    store_encoder: LabelEncoder = bundle["store_encoder"]
    category_encoder: LabelEncoder = bundle["category_encoder"]

    store_enc = int(store_encoder.transform([payload["store_id"]])[0])
    category_enc = int(category_encoder.transform([payload["category"]])[0])

    row = pd.DataFrame(
        [
            {
                "store_id_enc": store_enc,
                "category_enc": category_enc,
                "day_of_week": int(payload["day_of_week"]),
                "month": int(payload["month"]),
                "is_weekend": int(payload["is_weekend"]),
                "is_holiday": int(payload["is_holiday"]),
                "promotion": int(payload["promotion"]),
                "price": float(payload["price"]),
                "competitor_price": float(payload["competitor_price"]),
                "marketing_spend": float(payload["marketing_spend"]),
                "footfall": float(payload["footfall"]),
                "temperature": float(payload["temperature"]),
            }
        ]
    )[FEATURE_COLUMNS]

    tree_preds = np.array([tree.predict(row.values)[0] for tree in model.estimators_])
    point_estimate = float(tree_preds.mean())
    std = float(tree_preds.std())

    return {
        "predicted_revenue": round(point_estimate, 2),
        "confidence_low": round(max(0.0, point_estimate - std), 2),
        "confidence_high": round(point_estimate + std, 2),
        "std_dev": round(std, 2),
        "tree_count": len(tree_preds),
    }


if __name__ == "__main__":
    m = train()
    print(json.dumps(m, indent=2))

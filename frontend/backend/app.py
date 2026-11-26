"""
app.py
------
Flask REST API for the Sales Forecast Station.

Endpoints
  GET  /api/health                    -> liveness check
  POST /api/auth/login                -> email + password sign in
  POST /api/auth/signup               -> email + password sign up
  POST /api/auth/guest                -> continue without an account
  POST /api/auth/logout               -> end the session
  GET  /api/auth/me                   -> current signed-in user (or 401)
  GET  /api/dataset/summary           -> headline KPIs across the dataset      [login required]
  GET  /api/dataset/history           -> time series for charts (query filters) [login required]
  GET  /api/dataset/options           -> stores & categories for form dropdowns [login required]
  GET  /api/model/metrics             -> R2 / MAE / RMSE / MAPE / feature importances [login required]
  POST /api/model/train               -> retrain the Random Forest from scratch [login required]
  POST /api/predict                   -> single-scenario revenue forecast       [login required]

Also serves the static frontend (login page + dashboard) from ../frontend
so the whole app can be run with a single `python app.py`.
"""

import os
import sys
import secrets
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory, redirect

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as ml_model  # noqa: E402
import auth  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "sales_data.csv")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
# Needed to sign the session cookie. Set FLASK_SECRET_KEY in production so
# sessions survive a server restart instead of invalidating everyone.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(32))


# ---------------------------------------------------------------------------
# CORS (hand-rolled, no third-party dependency)
# ---------------------------------------------------------------------------
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


_dataset_cache = None


def get_dataset() -> pd.DataFrame:
    global _dataset_cache
    if _dataset_cache is None:
        if not os.path.exists(DATA_PATH):
            from data_generator import generate_dataset

            df = generate_dataset()
            os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
            df.to_csv(DATA_PATH, index=False)
        _dataset_cache = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return _dataset_cache


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    if not auth.current_user():
        return redirect("/login")
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/login")
def login_page():
    if auth.current_user():
        return redirect("/")
    return send_from_directory(FRONTEND_DIR, "login.html")


# ---------------------------------------------------------------------------
# Auth routes
# ---------------------------------------------------------------------------
@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "service": "sales-forecast-station"})


@app.route("/api/auth/me")
def auth_me():
    user = auth.current_user()
    if not user:
        return jsonify({"error": "Not signed in."}), 401
    return jsonify(user)


@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    body = request.get_json(silent=True) or {}
    email = body.get("email", "")
    password = body.get("password", "")
    ok, message = auth.verify_user(email, password)
    if not ok:
        return jsonify({"error": message}), 401
    auth.start_session(email)
    return jsonify({"message": message, "user": auth.current_user()})


@app.route("/api/auth/signup", methods=["POST"])
def auth_signup():
    body = request.get_json(silent=True) or {}
    email = body.get("email", "")
    password = body.get("password", "")
    name = body.get("name", "")
    ok, message = auth.create_user(email, password, name)
    if not ok:
        return jsonify({"error": message}), 400
    auth.start_session(email)
    return jsonify({"message": message, "user": auth.current_user()})


@app.route("/api/auth/guest", methods=["POST"])
def auth_guest():
    auth.start_session(email=None, guest=True)
    return jsonify({"message": "Continuing as guest.", "user": auth.current_user()})


@app.route("/api/auth/logout", methods=["POST"])
def auth_logout():
    auth.end_session()
    return jsonify({"message": "Signed out."})


# ---------------------------------------------------------------------------
# API routes (dashboard data + model) -- all require a session
# ---------------------------------------------------------------------------
@app.route("/api/dataset/options")
@auth.login_required
def dataset_options():
    df = get_dataset()
    stores = (
        df[["store_id", "store_name"]]
        .drop_duplicates()
        .sort_values("store_id")
        .to_dict(orient="records")
    )
    categories = sorted(df["category"].unique().tolist())
    return jsonify({"stores": stores, "categories": categories})


@app.route("/api/dataset/summary")
@auth.login_required
def dataset_summary():
    df = get_dataset()
    latest_year = df["date"].dt.year.max()
    this_year = df[df["date"].dt.year == latest_year]
    prev_year = df[df["date"].dt.year == latest_year - 1]

    total_revenue = float(this_year["revenue"].sum())
    prev_revenue = float(prev_year["revenue"].sum()) if len(prev_year) else None
    yoy_growth = (
        round((total_revenue - prev_revenue) / prev_revenue * 100, 2)
        if prev_revenue
        else None
    )

    return jsonify(
        {
            "date_range": {
                "start": df["date"].min().strftime("%Y-%m-%d"),
                "end": df["date"].max().strftime("%Y-%m-%d"),
            },
            "total_records": int(len(df)),
            "store_count": int(df["store_id"].nunique()),
            "category_count": int(df["category"].nunique()),
            "current_year": int(latest_year),
            "current_year_revenue": round(total_revenue, 2),
            "current_year_units": int(this_year["units_sold"].sum()),
            "avg_daily_revenue": round(float(df.groupby("date")["revenue"].sum().mean()), 2),
            "yoy_growth_pct": yoy_growth,
            "promotion_share_pct": round(float(df["promotion"].mean() * 100), 2),
        }
    )


@app.route("/api/dataset/history")
@auth.login_required
def dataset_history():
    df = get_dataset()

    store_id = request.args.get("store_id")
    category = request.args.get("category")
    days = int(request.args.get("days", 180))

    filtered = df.copy()
    if store_id and store_id != "ALL":
        filtered = filtered[filtered["store_id"] == store_id]
    if category and category != "ALL":
        filtered = filtered[filtered["category"] == category]

    daily = (
        filtered.groupby("date")
        .agg(revenue=("revenue", "sum"), units_sold=("units_sold", "sum"))
        .reset_index()
        .sort_values("date")
    )
    daily = daily.tail(days)

    return jsonify(
        {
            "dates": daily["date"].dt.strftime("%Y-%m-%d").tolist(),
            "revenue": daily["revenue"].round(2).tolist(),
            "units_sold": daily["units_sold"].tolist(),
        }
    )


@app.route("/api/model/metrics")
@auth.login_required
def model_metrics():
    return jsonify(ml_model.load_metrics())


@app.route("/api/model/train", methods=["POST"])
@auth.login_required
def model_train():
    body = request.get_json(silent=True) or {}
    n_estimators = int(body.get("n_estimators", 300))
    max_depth = int(body.get("max_depth", 14))
    metrics = ml_model.train(n_estimators=n_estimators, max_depth=max_depth)
    return jsonify(metrics)


@app.route("/api/predict", methods=["POST", "OPTIONS"])
@auth.login_required
def predict():
    if request.method == "OPTIONS":
        return "", 204

    payload = request.get_json(force=True)
    required = [
        "store_id",
        "category",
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
    missing = [k for k in required if k not in payload]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

    try:
        result = ml_model.predict(payload)
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


if __name__ == "__main__":
    # Warm the model on startup so the first prediction isn't slow
    ml_model.load_bundle()
    port = int(os.environ.get("PORT", 5050))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)

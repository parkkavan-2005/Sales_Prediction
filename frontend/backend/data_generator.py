"""
data_generator.py
------------------
Generates a synthetic, but realistic, daily retail sales dataset used to
train the Random Forest forecasting model.

Simulates 4 stores x 5 product categories over 3 years with:
  - yearly seasonality (holiday peaks, summer lull)
  - weekly seasonality (weekend lift)
  - long term growth trend
  - promotions & holiday flags
  - price / competitor price / marketing spend / footfall as drivers
  - realistic random noise

Run directly to (re)generate data/sales_data.csv
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

RNG_SEED = 42
np.random.seed(RNG_SEED)

STORES = [
    ("S1", "Connaught Place, Delhi"),
    ("S2", "Phoenix Mall, Mumbai"),
    ("S3", "Airport Road, Bengaluru"),
    ("S4", "Anna Nagar, Chennai"),
]

# (category, base price in INR, competitor price volatility multiplier)
CATEGORIES = [
    ("Electronics", 24999.0, 1.15),
    ("Apparel", 1499.0, 1.35),
    ("Home & Kitchen", 2199.0, 1.10),
    ("Beauty", 899.0, 1.25),
    ("Groceries", 399.0, 1.05),
]

# Major Indian holidays / shopping-season dates, 2023-2025
HOLIDAYS_2023_2025 = [
    "2023-01-26", "2023-03-08", "2023-08-15", "2023-10-24", "2023-11-12", "2023-12-25",
    "2024-01-26", "2024-03-25", "2024-08-15", "2024-10-12", "2024-11-01", "2024-12-25",
    "2025-01-26", "2025-03-14", "2025-08-15", "2025-10-02", "2025-10-21", "2025-12-25",
]
HOLIDAYS = set(pd.to_datetime(HOLIDAYS_2023_2025))


def generate_dataset(start="2023-01-01", end="2025-12-31") -> pd.DataFrame:
    dates = pd.date_range(start=start, end=end, freq="D")
    rows = []

    for store_id, store_name in STORES:
        store_base_multiplier = np.random.uniform(0.85, 1.25)

        for cat_name, base_price, price_volatility in CATEGORIES:
            cat_base_demand = np.random.uniform(35, 90)

            for i, date in enumerate(dates):
                day_of_week = date.dayofweek          # 0=Mon
                month = date.month
                is_weekend = 1 if day_of_week >= 5 else 0
                is_holiday = 1 if date.normalize() in HOLIDAYS else 0

                # Long term upward trend (~12% growth per year)
                trend = 1 + (i / len(dates)) * 0.12

                # Yearly seasonality: bump around Nov-Dec, dip in Feb
                seasonal = 1 + 0.35 * np.sin((month - 3) / 12 * 2 * np.pi) \
                             + (0.55 if month in (11, 12) else 0)

                # Weekend lift
                weekend_lift = 1.22 if is_weekend else 1.0

                # Holiday lift
                holiday_lift = 1.75 if is_holiday else 1.0

                # Promotions: ~18% of days, more likely near holidays/weekends
                promo_prob = 0.30 if (is_weekend or is_holiday) else 0.12
                promotion = 1 if np.random.rand() < promo_prob else 0
                promo_lift = 1.40 if promotion else 1.0

                # Marketing spend in INR (drives some demand, with noise)
                marketing_spend = max(
                    0, np.random.normal(64000 if promotion else 28000, 9500)
                )

                # Price fluctuates slightly day to day, higher around holidays
                price = round(
                    base_price
                    * np.random.uniform(0.95, 1.05)
                    * (1.05 if is_holiday else 1.0)
                    * (0.90 if promotion else 1.0),
                    2,
                )
                competitor_price = round(price * price_volatility * np.random.uniform(0.95, 1.08), 2)

                # Footfall (store traffic) correlates with weekend/holiday/promo
                footfall = max(
                    20,
                    np.random.normal(
                        220 * weekend_lift * holiday_lift * (1.15 if promotion else 1.0), 35
                    ),
                )

                # Temperature (affects Apparel/Groceries slightly) synthetic seasonal curve
                temperature = round(
                    15 + 12 * np.sin((month - 3) / 12 * 2 * np.pi) + np.random.normal(0, 3), 1
                )

                # Core demand model
                demand = (
                    cat_base_demand
                    * store_base_multiplier
                    * trend
                    * seasonal
                    * weekend_lift
                    * holiday_lift
                    * promo_lift
                    * (1 + marketing_spend / 320000)
                    * (1 - (price - competitor_price) / (competitor_price * 8 + 1e-6))
                )
                noise = np.random.normal(1.0, 0.10)
                units_sold = max(0, round(demand * noise))

                revenue = round(units_sold * price, 2)

                rows.append(
                    {
                        "date": date.strftime("%Y-%m-%d"),
                        "store_id": store_id,
                        "store_name": store_name,
                        "category": cat_name,
                        "day_of_week": day_of_week,
                        "month": month,
                        "is_weekend": is_weekend,
                        "is_holiday": is_holiday,
                        "promotion": promotion,
                        "price": price,
                        "competitor_price": competitor_price,
                        "marketing_spend": round(marketing_spend, 2),
                        "footfall": round(footfall),
                        "temperature": temperature,
                        "units_sold": units_sold,
                        "revenue": revenue,
                    }
                )

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    df = generate_dataset()
    out_path = os.path.join(out_dir, "sales_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df):,} rows -> {out_path}")
    print(df.head())

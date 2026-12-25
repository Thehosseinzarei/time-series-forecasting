"""Generate a synthetic monthly sales series with trend + seasonality + noise.

The series is deliberately transparent: every component is known, so the
forecasting methods in ``forecasting.py`` can be judged against a ground
truth structure (a steady upward trend and a repeating yearly pattern with
a December peak) rather than against an unexplained real-world series.

    sales[t] = base + trend * t + seasonal[month(t)] + noise[t]

A seeded RNG makes the dataset fully reproducible.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# Additive seasonal pattern (Jan..Dec), in sales units. It sums to zero so
# it does not shift the overall level: quiet winter months, a summer lift,
# and a strong December peak.
SEASONAL_PATTERN = np.array(
    [-180, -140, -60, 20, 80, 140, 180, 150, 70, 0, -40, 220], dtype=float
)
# The pattern above sums to 440; centre it so the components stay clean.
SEASONAL_PATTERN = SEASONAL_PATTERN - SEASONAL_PATTERN.mean()


def generate_monthly_sales(
    n_months: int = 60,
    start: str = "2021-01-01",
    base: float = 1200.0,
    trend_per_month: float = 12.0,
    noise_std: float = 45.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a DataFrame with columns ``date`` and ``sales``."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_months)
    dates = pd.date_range(start=start, periods=n_months, freq="MS")
    seasonal = SEASONAL_PATTERN[dates.month - 1]
    noise = rng.normal(loc=0.0, scale=noise_std, size=n_months)
    sales = base + trend_per_month * t + seasonal + noise
    sales = np.maximum(sales, 0.0)  # sales cannot be negative
    return pd.DataFrame({"date": dates, "sales": np.round(sales, 2)})


def save_monthly_sales(path: str = "data/monthly_sales.csv", **kwargs) -> pd.DataFrame:
    """Generate the series and write it to ``path`` (creating folders)."""
    df = generate_monthly_sales(**kwargs)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    return df


if __name__ == "__main__":
    frame = save_monthly_sales()
    print(frame.head(12).to_string(index=False))
    print(f"\nSaved {len(frame)} months to data/monthly_sales.csv")

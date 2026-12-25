"""End-to-end pipeline: generate data, compare methods, forecast ahead.

Usage:
    python main.py                 # full pipeline with default settings
    python main.py --horizon 12    # forecast 12 months ahead instead of 6
    python main.py --seed 7        # regenerate the data with another seed

Evaluation design (no leakage):
    * Months 1-48  : training set for the method comparison.
    * Months 37-48 : validation split *inside* training, used only to
                     grid-search smoothing parameters.
    * Months 49-60 : held-out test set, scored once per method.
    * Finally the best method is refitted on all 60 months and used to
      forecast the next ``--horizon`` months with prediction intervals.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless: save charts to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecasting import (
    all_metrics,
    classical_decomposition,
    decomposition_forecast,
    grid_search,
    holt_linear_trend,
    holt_winters_additive,
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
    simple_exponential_smoothing,
)
from generate_data import save_monthly_sales

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "monthly_sales.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

TEST_MONTHS = 12
VALIDATION_MONTHS = 12


def build_methods(train: np.ndarray) -> dict:
    """Return {name: (forecast_fn, chosen_params)} tuned on validation only.

    ``train`` is the 48-month training set; its last 12 months act as the
    validation split for grid search, and every method is then refitted on
    all 48 months with the winning parameters before touching the test set.
    """
    sub_train, validation = train[:-VALIDATION_MONTHS], train[-VALIDATION_MONTHS:]
    alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    betas = [0.05, 0.1, 0.2, 0.3, 0.5]
    gammas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]

    tuned = {}
    tuned["Moving Average"], _ = grid_search(
        moving_average_forecast, {"window": [3, 6, 9, 12]}, sub_train, validation
    )
    tuned["Simple Exponential Smoothing"], _ = grid_search(
        simple_exponential_smoothing, {"alpha": alphas}, sub_train, validation
    )
    tuned["Holt Linear Trend"], _ = grid_search(
        holt_linear_trend, {"alpha": alphas, "beta": betas}, sub_train, validation
    )
    tuned["Holt-Winters (additive)"], _ = grid_search(
        holt_winters_additive,
        {"alpha": alphas, "beta": betas, "gamma": gammas},
        sub_train,
        validation,
    )

    methods = {
        "Naive": (lambda tr, h: naive_forecast(tr, h), {}),
        "Seasonal Naive": (lambda tr, h: seasonal_naive_forecast(tr, h), {}),
        "Moving Average": (
            lambda tr, h, p=tuned["Moving Average"]: moving_average_forecast(tr, h, **p),
            tuned["Moving Average"],
        ),
        "Simple Exponential Smoothing": (
            lambda tr, h, p=tuned["Simple Exponential Smoothing"]: (
                simple_exponential_smoothing(tr, h, **p)
            ),
            tuned["Simple Exponential Smoothing"],
        ),
        "Holt Linear Trend": (
            lambda tr, h, p=tuned["Holt Linear Trend"]: holt_linear_trend(tr, h, **p),
            tuned["Holt Linear Trend"],
        ),
        "Classical Decomposition": (
            lambda tr, h: decomposition_forecast(tr, h),
            {},
        ),
        "Holt-Winters (additive)": (
            lambda tr, h, p=tuned["Holt-Winters (additive)"]: (
                holt_winters_additive(tr, h, **p)
            ),
            tuned["Holt-Winters (additive)"],
        ),
    }
    return methods


def save_charts(df, train, test, test_forecasts, best_name, future_dates,
                forecast, lower, upper) -> list:
    """Write the three charts and return their file names."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dates = df["date"]
    written = []

    # 1) Series + classical decomposition panels (full 60 months).
    parts = classical_decomposition(df["sales"].to_numpy(dtype=float))
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    panels = [
        ("Observed", df["sales"].to_numpy(dtype=float)),
        ("Trend (centred moving average)", parts["trend"]),
        ("Seasonal", parts["seasonal"]),
        ("Residual", parts["residual"]),
    ]
    for ax, (title, series) in zip(axes, panels):
        ax.plot(dates, series, color="#2563eb", linewidth=1.6)
        if title == "Residual":
            ax.axhline(0, color="#6b7280", linewidth=0.8, linestyle="--")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(alpha=0.25)
    fig.suptitle("Monthly sales — classical seasonal decomposition", fontsize=13)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "decomposition.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # 2) Test-set forecast vs actual for every method.
    test_dates = dates.iloc[len(train):]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(dates.iloc[: len(train)], train, color="#111827",
            linewidth=1.4, label="Train (months 1-48)")
    ax.plot(test_dates, test, color="#111827", linewidth=2.2,
            marker="o", markersize=3, label="Actual (test, months 49-60)")
    for name, predicted in test_forecasts.items():
        style = {"linewidth": 2.2} if name == best_name else {"linewidth": 1.2, "alpha": 0.75}
        ax.plot(test_dates, predicted, linestyle="--", label=name, **style)
    ax.set_title("Held-out test year: forecast vs actual by method")
    ax.set_ylabel("Sales (units)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "test_forecast.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # 3) Final forecast with prediction interval.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(dates, df["sales"], color="#111827", linewidth=1.6, label="Observed")
    ax.plot(future_dates, forecast, color="#2563eb", linewidth=2.2,
            marker="o", markersize=4, label=f"Forecast ({best_name})")
    ax.fill_between(future_dates, lower, upper, color="#2563eb", alpha=0.18,
                    label="Approx. 95% prediction interval")
    ax.set_title(f"Final forecast — next {len(forecast)} months ({best_name})")
    ax.set_ylabel("Sales (units)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "final_forecast.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=6,
                        help="months to forecast ahead (default: 6)")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for the synthetic data (default: 42)")
    args = parser.parse_args()

    df = save_monthly_sales(DATA_PATH, seed=args.seed)
    values = df["sales"].to_numpy(dtype=float)
    train, test = values[:-TEST_MONTHS], values[-TEST_MONTHS:]

    # --- Compare methods on the held-out test year -----------------------
    methods = build_methods(train)
    results, test_forecasts = {}, {}
    for name, (forecast_fn, params) in methods.items():
        predicted = forecast_fn(train, TEST_MONTHS)
        test_forecasts[name] = predicted
        results[name] = {"params": params, **all_metrics(test, predicted)}

    ranked = sorted(results.items(), key=lambda item: item[1]["MAPE"])
    best_name = ranked[0][0]
    best_fn = methods[best_name][0]

    print(f"Data: {len(df)} months "
          f"({df['date'].iloc[0].date()} to {df['date'].iloc[-1].date()}), "
          f"train={len(train)}, test={len(test)} (last {TEST_MONTHS} months)")
    print("\nHeld-out test results (ranked by MAPE):")
    print(f"{'Method':<34}{'MAE':>10}{'RMSE':>10}{'MAPE %':>10}  Params")
    print("-" * 84)
    for name, scores in ranked:
        params = ", ".join(f"{k}={v}" for k, v in scores["params"].items()) or "-"
        print(f"{name:<34}{scores['MAE']:>10.2f}{scores['RMSE']:>10.2f}"
              f"{scores['MAPE']:>10.2f}  {params}")
    print(f"\nBest method on the test year: {best_name}")

    # --- Refit the winner on all data and forecast ahead -----------------
    forecast = best_fn(values, args.horizon)
    # Simple prediction intervals: sigma from the winner's test residuals,
    # widened with sqrt(h) as uncertainty grows with the horizon.
    sigma = float(np.std(test - test_forecasts[best_name], ddof=1))
    steps = np.arange(1, args.horizon + 1)
    margin = 1.96 * sigma * np.sqrt(steps)
    lower, upper = forecast - margin, forecast + margin
    future_dates = pd.date_range(
        start=df["date"].iloc[-1] + pd.offsets.MonthBegin(1),
        periods=args.horizon, freq="MS",
    )

    print(f"\nForecast for the next {args.horizon} months "
          f"({best_name}, refitted on all {len(values)} months):")
    print(f"{'Month':<12}{'Forecast':>12}{'Lower 95%':>12}{'Upper 95%':>12}")
    print("-" * 48)
    for date, point, lo, hi in zip(future_dates, forecast, lower, upper):
        print(f"{date.strftime('%Y-%m'):<12}{point:>12.2f}{lo:>12.2f}{hi:>12.2f}")

    # --- Save outputs -----------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    forecast_df = pd.DataFrame({
        "date": future_dates.strftime("%Y-%m-%d"),
        "forecast": np.round(forecast, 2),
        "lower_95": np.round(lower, 2),
        "upper_95": np.round(upper, 2),
    })
    forecast_path = os.path.join(OUTPUT_DIR, "forecast.csv")
    forecast_df.to_csv(forecast_path, index=False)

    metrics_path = os.path.join(OUTPUT_DIR, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "train_months": int(len(train)),
                "test_months": int(len(test)),
                "best_method": best_name,
                "residual_std": round(sigma, 2),
                "results": results,
            },
            fh, indent=2,
        )

    charts = save_charts(df, train, test, test_forecasts, best_name,
                         future_dates, forecast, lower, upper)
    print("\nSaved:")
    print(f"  {os.path.relpath(DATA_PATH, BASE_DIR)}")
    print(f"  {os.path.relpath(forecast_path, BASE_DIR)}")
    print(f"  {os.path.relpath(metrics_path, BASE_DIR)}")
    for chart in charts:
        print(f"  {os.path.relpath(chart, BASE_DIR)}")


if __name__ == "__main__":
    main()

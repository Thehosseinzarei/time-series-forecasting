# Time Series Forecasting — Classical Methods from Scratch

A monthly sales forecasting project that implements seven classical
forecasting methods **by hand with NumPy** — no scikit-learn, statsmodels
or Prophet — and compares them honestly on a held-out test year.

The point of the project is to show the mechanics: how exponential
smoothing updates a level, how Holt's method adds a trend, how classical
decomposition separates trend from seasonality, and how Holt-Winters
combines all three. Every formula below is exactly what the code computes.

**Portfolio:** https://thehosseinzarei.github.io/

## What it does

1. **Generates** a synthetic monthly sales series — 60 months
   (Jan 2021 – Dec 2025) built from a known structure:
   `sales[t] = 1200 + 12*t + seasonal[month] + noise`, with a seeded RNG
   (seed 42) so the data in `data/monthly_sales.csv` is fully reproducible.
   The seasonal pattern has quiet winter months, a summer lift and a
   December peak.
2. **Tunes** smoothing parameters by grid search on a validation split
   (months 37–48) — the test set is never used for tuning.
3. **Evaluates** all seven methods on the held-out final 12 months
   (train = months 1–48, test = months 49–60) using MAE, RMSE and MAPE.
4. **Refits** the winning method on all 60 months and forecasts the next
   6 months with approximate 95% prediction intervals.
5. **Saves** charts, a forecast CSV and a metrics JSON to `output/`.

## Methods (formulas)

Notation: `y[t]` is the observed value, `y_hat[t+h]` the forecast `h`
months ahead, `l[t]` the level, `b[t]` the trend, `s[t]` the seasonal
component, and `alpha` / `beta` / `gamma` smoothing parameters in (0, 1).

| Method | Idea |
| --- | --- |
| **Naive** | `y_hat[t+h] = y[t]` — repeat the last value. The baseline every method must beat. |
| **Seasonal Naive** | `y_hat[t+h] = y[t+h-12]` — repeat the same month last year. Captures seasonality but ignores trend. |
| **Moving Average** | `y_hat[t+h] = mean(y[t-window+1 .. t])` — flat forecast at the recent average. Window chosen by grid search (3/6/9/12). |
| **Simple Exponential Smoothing (SES)** | `l[t] = alpha*y[t] + (1-alpha)*l[t-1]`, forecast `y_hat[t+h] = l[t]`. Level only — no trend, no seasonality, so it lags on this series by design. |
| **Holt Linear Trend** | `l[t] = alpha*y[t] + (1-alpha)*(l[t-1]+b[t-1])`; `b[t] = beta*(l[t]-l[t-1]) + (1-beta)*b[t-1]`; `y_hat[t+h] = l[t] + h*b[t]`. Adds a trend, still no seasonality. |
| **Classical Decomposition** | Additive split `y = trend + seasonal + residual`. Trend from a centred 2×12 moving average; each month's seasonal index is the mean detrended value for that month (re-centred to sum to zero). Forecast: OLS line fitted to the deseasonalised series, extrapolated, with the seasonal index added back. |
| **Holt-Winters (additive)** | `l[t] = alpha*(y[t]-s[t-12]) + (1-alpha)*(l[t-1]+b[t-1])`; `b[t] = beta*(l[t]-l[t-1]) + (1-beta)*b[t-1]`; `s[t] = gamma*(y[t]-l[t-1]-b[t-1]) + (1-gamma)*s[t-12]`; `y_hat[t+h] = l[t] + h*b[t] + s[t+h-12]`. Level + trend + seasonality in one recursion. |

**Prediction intervals** for the final forecast are deliberately simple
and labelled approximate: `forecast ± 1.96 * sigma * sqrt(h)`, where
`sigma` is the standard deviation of the winning method's test-set
residuals (53.70 units) and `sqrt(h)` widens the interval as the horizon
grows.

## Evaluation setup

- **Train:** months 1–48 (Jan 2021 – Dec 2024)
- **Validation (tuning only):** months 37–48, inside the training set;
  grid search minimises validation MAE
  (alpha ∈ 0.1…0.9, beta ∈ {0.05, 0.1, 0.2, 0.3, 0.5},
  gamma ∈ {0.05, 0.1, 0.2, 0.3, 0.5, 0.7}, MA window ∈ {3, 6, 9, 12})
- **Test:** months 49–60 (Jan–Dec 2025), scored once per method
- **Metrics:** MAE and RMSE in sales units; MAPE in percent

## Results (verified test run)

Held-out test year (months 49–60), ranked by MAPE:

| Method | MAE | RMSE | MAPE % | Tuned parameters |
| --- | ---: | ---: | ---: | --- |
| **Classical Decomposition** | **39.81** | 52.83 | **2.16** | — |
| Holt-Winters (additive) | 41.16 | **48.55** | 2.27 | alpha=0.1, beta=0.2, gamma=0.7 |
| Holt Linear Trend | 101.73 | 125.11 | 5.76 | alpha=0.1, beta=0.05 |
| Moving Average | 125.07 | 153.97 | 6.75 | window=6 |
| Simple Exponential Smoothing | 121.31 | 150.14 | 6.77 | alpha=0.6 |
| Seasonal Naive | 140.05 | 148.44 | 7.69 | — |
| Naive | 146.73 | 187.78 | 8.44 | — |

**Reading the table:** the two seasonal methods (decomposition and
Holt-Winters) cut the error to roughly one third of the non-seasonal
methods — about **2.2% MAPE versus 6.8% for the moving average and 8.4%
for the naive baseline**. That is the expected lesson of this dataset:
when a series has a strong yearly pattern, modelling the seasonality
matters far more than fine-tuning a level or trend. Holt-Winters has the
lowest RMSE (it avoids the decomposition's one larger miss), while the
decomposition wins on MAE and MAPE. Seasonal Naive does poorly despite
"knowing" the season, because it repeats last year's level and misses
the +12/month trend entirely.

### Six-month forecast

Classical Decomposition refitted on all 60 months
(saved to `output/forecast.csv`):

| Month | Forecast | Lower 95% | Upper 95% |
| --- | ---: | ---: | ---: |
| 2026-01 | 1705.82 | 1600.58 | 1811.07 |
| 2026-02 | 1756.12 | 1607.28 | 1904.96 |
| 2026-03 | 1853.69 | 1671.40 | 2035.98 |
| 2026-04 | 1948.47 | 1737.98 | 2158.96 |
| 2026-05 | 2012.19 | 1776.86 | 2247.53 |
| 2026-06 | 2080.84 | 1823.05 | 2338.64 |

The January dip after the December peak, then the climb into summer, is
the seasonal pattern carrying forward on top of the upward trend.

## Charts

**Decomposition** — observed series split into trend, seasonal and residual:

![Classical seasonal decomposition](output/decomposition.png)

**Test year** — every method's forecast against the actual held-out year:

![Test forecast vs actual](output/test_forecast.png)

**Final forecast** — next 6 months with approximate 95% prediction interval:

![Final forecast with prediction interval](output/final_forecast.png)

## Quick start

```bash
git clone <this-repo-url>
cd time-series-forecasting
pip install -r requirements.txt
python main.py                  # full pipeline: data, comparison, forecast, charts
python main.py --horizon 12     # forecast 12 months ahead instead of 6
python main.py --seed 7         # regenerate the synthetic data with another seed
python generate_data.py         # only regenerate data/monthly_sales.csv
```

Console output prints the ranked comparison table and the forecast;
files land in `data/` and `output/`.

## Project structure

```
time-series-forecasting/
├── main.py              # CLI: generate → tune → evaluate → forecast → charts
├── forecasting.py       # all seven methods + metrics + grid search (NumPy only)
├── generate_data.py     # synthetic series: trend + seasonality + seeded noise
├── data/
│   └── monthly_sales.csv
├── output/
│   ├── decomposition.png
│   ├── test_forecast.png
│   ├── final_forecast.png
│   ├── forecast.csv     # 6-month forecast with prediction intervals
│   └── metrics.json     # MAE / RMSE / MAPE per method, tuned parameters
├── requirements.txt
├── LICENSE
└── README.md
```

## Tech stack

- **Python 3** — CLI pipeline (`argparse`)
- **NumPy** — every forecasting recursion, decomposition and metric
- **pandas** — dates, CSV input/output
- **Matplotlib** — decomposition, evaluation and forecast charts

No machine-learning or forecasting libraries are used; the methods are
implemented directly from their defining equations.

## Limitations

- The data is synthetic with a stable trend and fixed seasonality, so the
  seasonal methods are favoured by construction — real sales series add
  promotions, price changes, calendar effects and structural breaks.
- A single train/test split is used; rolling-origin (backtesting)
  evaluation would give a more robust ranking.
- Prediction intervals assume roughly normal, independent residuals and
  use one residual standard deviation — a simplification, not a full
  probabilistic forecast.

## Author

**Hossein** — big data, Python automation and SQL reporting; MSc Computer
Science student in Finland, with a background in financial data.
Portfolio: https://thehosseinzarei.github.io/

## Tests

```bash
python -m unittest discover -s tests -v   # 10 tests: metrics (including length-mismatch rejection), baselines, smoothing, decomposition
```

## License

MIT — see [LICENSE](LICENSE).

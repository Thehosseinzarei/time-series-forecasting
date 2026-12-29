"""Classical time-series forecasting methods, implemented from scratch.

Only NumPy is used for the mathematics — no scikit-learn, statsmodels or
Prophet. Each method takes a 1-D training array and a forecast horizon and
returns a 1-D array of point forecasts.

Methods
-------
- ``naive_forecast``            last observed value, repeated
- ``seasonal_naive_forecast``   value from the same month last year
- ``moving_average_forecast``   mean of the last ``window`` observations
- ``simple_exponential_smoothing``  level only (alpha)
- ``holt_linear_trend``         level + trend (alpha, beta)
- ``classical_decomposition``   centred-MA trend + seasonal indices + residual
- ``decomposition_forecast``    linear trend on the deseasonalised series,
                                with the seasonal indices added back
- ``holt_winters_additive``     level + trend + seasonal (alpha, beta, gamma)

Smoothing parameters are chosen by grid search on a validation split
(see ``grid_search``), never on the test set.
"""

from __future__ import annotations

import itertools

import numpy as np

PERIOD = 12  # monthly data, yearly seasonality


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def _paired(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Actual/predicted as equal-length 1-D float arrays.

    NumPy broadcasting would otherwise compare a length-1 forecast
    against every actual (or a column vector against a row) and
    return a plausible-looking but meaningless score, so a shape
    mismatch is an error, never a silent broadcast.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Metrics need 1-D actual and predicted arrays.")
    if len(actual) != len(predicted):
        raise ValueError(
            f"Length mismatch: {len(actual)} actual vs "
            f"{len(predicted)} predicted values.")
    if len(actual) == 0:
        raise ValueError("Metrics are undefined for an empty series.")
    return actual, predicted


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error."""
    actual, predicted = _paired(actual, predicted)
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error (penalises large errors more than MAE)."""
    actual, predicted = _paired(actual, predicted)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute percentage error, in percent.

    Percentage error is undefined for an actual value of zero, so zero
    actuals are excluded (rather than silently producing ``inf``). If
    every actual is zero there is nothing meaningful to average.
    """
    actual, predicted = _paired(actual, predicted)
    nonzero = actual != 0
    if not nonzero.any():
        raise ValueError("MAPE is undefined when every actual value is zero.")
    errors = np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])
    return float(np.mean(errors) * 100.0)


def all_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "MAE": round(mae(actual, predicted), 2),
        "RMSE": round(rmse(actual, predicted), 2),
        "MAPE": round(mape(actual, predicted), 2),
    }


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
def naive_forecast(train: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the last observed value: y_hat[t+h] = y[t]."""
    return np.repeat(float(train[-1]), horizon)


def seasonal_naive_forecast(train: np.ndarray, horizon: int, period: int = PERIOD) -> np.ndarray:
    """Repeat the last full season: y_hat[t+h] = y[t+h-period]."""
    if len(train) < period:
        raise ValueError(
            f"Seasonal naive needs at least one full season "
            f"({period} observations), got {len(train)}."
        )
    last_season = train[-period:]
    reps = int(np.ceil(horizon / period))
    return np.tile(last_season, reps)[:horizon]


def moving_average_forecast(train: np.ndarray, horizon: int, window: int = 6) -> np.ndarray:
    """Forecast the mean of the last ``window`` observations, flat ahead."""
    return np.repeat(float(np.mean(train[-window:])), horizon)


# --------------------------------------------------------------------------
# Exponential smoothing family
# --------------------------------------------------------------------------
def simple_exponential_smoothing(train: np.ndarray, horizon: int, alpha: float) -> np.ndarray:
    """SES: level l[t] = alpha*y[t] + (1-alpha)*l[t-1]; forecast = l[t].

    Suitable for series with no trend and no seasonality, so it is expected
    to lag on this data — that is part of the comparison.
    """
    level = float(train[0])
    for value in train[1:]:
        level = alpha * float(value) + (1.0 - alpha) * level
    return np.repeat(level, horizon)


def holt_linear_trend(
    train: np.ndarray, horizon: int, alpha: float, beta: float
) -> np.ndarray:
    """Holt's linear trend method.

        level  l[t] = alpha*y[t] + (1-alpha)*(l[t-1] + b[t-1])
        trend  b[t] = beta*(l[t] - l[t-1]) + (1-beta)*b[t-1]
        forecast y_hat[t+h] = l[t] + h*b[t]
    """
    level = float(train[0])
    trend = float(train[1] - train[0])
    for value in train[1:]:
        previous_level = level
        level = alpha * float(value) + (1.0 - alpha) * (level + trend)
        trend = beta * (level - previous_level) + (1.0 - beta) * trend
    steps = np.arange(1, horizon + 1)
    return level + steps * trend


def holt_winters_additive(
    train: np.ndarray,
    horizon: int,
    alpha: float,
    beta: float,
    gamma: float,
    period: int = PERIOD,
) -> np.ndarray:
    """Holt-Winters with additive trend and additive seasonality.

        level    l[t] = alpha*(y[t] - s[t-period])
                        + (1-alpha)*(l[t-1] + b[t-1])
        trend    b[t] = beta*(l[t] - l[t-1]) + (1-beta)*b[t-1]
        seasonal s[t] = gamma*(y[t] - l[t-1] - b[t-1])
                        + (1-gamma)*s[t-period]
        forecast y_hat[t+h] = l[t] + h*b[t] + s[t+h-period]

    Initialisation: level = mean of the first season, trend = (mean of the
    second season - mean of the first season) / period, seasonal indices =
    first-season deviations from that level.
    """
    train = np.asarray(train, dtype=float)
    if len(train) < 2 * period:
        raise ValueError("Holt-Winters needs at least two full seasons of data.")

    level = float(np.mean(train[:period]))
    trend = float((np.mean(train[period : 2 * period]) - level) / period)
    seasonal = list(train[:period] - level)

    for t in range(period, len(train)):
        s_old = seasonal[t - period]
        previous_level, previous_trend = level, trend
        level = alpha * (train[t] - s_old) + (1.0 - alpha) * (level + trend)
        trend = beta * (level - previous_level) + (1.0 - beta) * trend
        seasonal.append(
            gamma * (train[t] - previous_level - previous_trend)
            + (1.0 - gamma) * s_old
        )

    forecasts = []
    for h in range(1, horizon + 1):
        seasonal_index = seasonal[len(train) + h - 1 - period]
        forecasts.append(level + h * trend + seasonal_index)
    return np.array(forecasts)


# --------------------------------------------------------------------------
# Classical seasonal decomposition
# --------------------------------------------------------------------------
def classical_decomposition(y: np.ndarray, period: int = PERIOD) -> dict:
    """Additive decomposition: y = trend + seasonal + residual.

    The trend is a centred moving average (for an even period, a 2x12 MA:
    a 12-month mean averaged with its neighbour, which centres it). The
    seasonal index for each calendar month is the mean detrended value for
    that month, re-centred so the indices sum to zero.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)

    # Centred moving average trend (NaN at the edges, where it is undefined).
    trend = np.full(n, np.nan)
    half = period // 2
    # Weights for a 2x12 MA: endpoints count half.
    weights = np.ones(period + 1)
    weights[0] = weights[-1] = 0.5
    weights = weights / period
    for t in range(half, n - half):
        trend[t] = np.dot(weights, y[t - half : t + half + 1])

    detrended = y - trend
    seasonal_indices = np.zeros(period)
    for month in range(period):
        values = detrended[month::period]
        seasonal_indices[month] = np.nanmean(values)
    seasonal_indices -= seasonal_indices.mean()  # force sum to zero

    seasonal = seasonal_indices[np.arange(n) % period]
    residual = y - trend - seasonal
    return {
        "trend": trend,
        "seasonal": seasonal,
        "seasonal_indices": seasonal_indices,
        "residual": residual,
    }


def decomposition_forecast(
    train: np.ndarray, horizon: int, period: int = PERIOD
) -> np.ndarray:
    """Forecast = linear trend fitted to the deseasonalised series + seasonal.

    The deseasonalised series is y[t] - s[month(t)]; an ordinary least
    squares line (via NumPy) is fitted to it and extrapolated, then the
    seasonal index for each future month is added back.
    """
    train = np.asarray(train, dtype=float)
    parts = classical_decomposition(train, period=period)
    deseasonalised = train - parts["seasonal"]

    t = np.arange(len(train), dtype=float)
    slope, intercept = np.polyfit(t, deseasonalised, deg=1)

    future_t = np.arange(len(train), len(train) + horizon, dtype=float)
    future_seasonal = parts["seasonal_indices"][
        (len(train) + np.arange(horizon)) % period
    ]
    return intercept + slope * future_t + future_seasonal


# --------------------------------------------------------------------------
# Grid search on a validation split
# --------------------------------------------------------------------------
def grid_search(forecast_fn, param_grid: dict, train: np.ndarray, validation: np.ndarray):
    """Pick the parameters with the lowest validation MAE.

    ``forecast_fn(train, horizon, **params)`` must return ``len(validation)``
    forecasts. Returns ``(best_params, best_mae)``. The test set is never
    touched here, so the reported test scores stay honest.
    """
    keys = list(param_grid)
    best_params, best_score = None, np.inf
    for combo in itertools.product(*(param_grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        try:
            predicted = forecast_fn(train, len(validation), **params)
        except ValueError:
            continue
        score = mae(validation, predicted)
        if score < best_score:
            best_params, best_score = params, score
    return best_params, float(best_score)

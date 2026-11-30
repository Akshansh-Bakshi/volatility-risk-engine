"""Leakage-safe recursive XGBoost forecasting for adjusted close prices."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from src.exceptions import ForecastingDataError, ForecastingError
from src.forecasting.evaluation import evaluate_forecast
from src.forecasting.result import ForecastResult

LAGS = (1, 2, 5, 10, 20)
ROLLING_WINDOWS = (5, 20)
RANDOM_SEED = 42
DEFAULT_CONFIG: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "reg:squarederror",
    "random_state": RANDOM_SEED,
    "n_jobs": 1,
    "tree_method": "hist",
    "verbosity": 0,
}
TUNING_CANDIDATES: tuple[dict[str, Any], ...] = (
    {"n_estimators": 150, "max_depth": 2},
    {"n_estimators": 300, "max_depth": 2},
    {"n_estimators": 150, "max_depth": 3},
    {"n_estimators": 300, "max_depth": 3},
)


@dataclass(frozen=True)
class XGBoostTuningResult:
    selected_config: dict[str, Any]
    selected_candidate: int
    candidates: tuple[dict[str, Any], ...]
    fit_start: date
    fit_end: date
    validation_start: date
    validation_end: date
    fit_observations: int
    validation_observations: int

    def metadata(self) -> dict[str, Any]:
        return {
            "method": "single chronological 60-session validation; recursive forecasts",
            "selection_metric": "RMSE; ties resolved by MAE then candidate order",
            "random_seed": RANDOM_SEED,
            "fit_start": self.fit_start.isoformat(),
            "fit_end": self.fit_end.isoformat(),
            "fit_observations": self.fit_observations,
            "validation_start": self.validation_start.isoformat(),
            "validation_end": self.validation_end.isoformat(),
            "validation_observations": self.validation_observations,
            "selected_candidate": self.selected_candidate,
            "selected_configuration": self.selected_config,
            "candidates": list(self.candidates),
        }


def tune_xgboost(
    pre_holdout_prices: pd.Series,
    *,
    ticker: str,
    validation_horizon: int = 60,
    candidate_overrides: tuple[dict[str, Any], ...] = TUNING_CANDIDATES,
) -> XGBoostTuningResult:
    """Select settings using only a recursive forecast within pre-holdout history."""
    prices = _validate_prices(pre_holdout_prices)
    if isinstance(validation_horizon, bool) or not isinstance(validation_horizon, int) or validation_horizon < 1:
        raise ForecastingDataError("validation_horizon must be a positive integer.")
    if len(prices) - validation_horizon < max(LAGS) + 30:
        raise ForecastingDataError("Insufficient pre-holdout history for XGBoost fit and validation.")
    if not candidate_overrides:
        raise ForecastingDataError("At least one tuning candidate is required.")
    fit_prices = prices.iloc[:-validation_horizon]
    validation = prices.iloc[-validation_horizon:]
    records: list[dict[str, Any]] = []
    for overrides in candidate_overrides:
        config = {**DEFAULT_CONFIG, **overrides}
        model = XGBoostPriceForecaster(config).fit(fit_prices)
        prediction = model.forecast(validation.index)
        result = ForecastResult(
            model_name="XGBoost recursive validation",
            model_type="xgboost",
            config=config,
            ticker=ticker,
            series_description="adjusted close price",
            frequency="1d",
            train_start=fit_prices.index[0].date(),
            train_end=fit_prices.index[-1].date(),
            n_train=len(fit_prices),
            forecast_start=validation.index[0].date(),
            forecast_end=validation.index[-1].date(),
            n_forecast=len(validation),
            forecast_values={timestamp.date().isoformat(): float(value) for timestamp, value in prediction.items()},
            fitted=True,
        )
        score = evaluate_forecast(validation, result)
        records.append({
            "configuration": config,
            "rmse": score.rmse,
            "mae": score.mae,
            "mape": score.mape,
        })
    best = min(range(len(records)), key=lambda i: (records[i]["rmse"], records[i]["mae"], i))
    return XGBoostTuningResult(
        selected_config=records[best]["configuration"],
        selected_candidate=best,
        candidates=tuple(records),
        fit_start=fit_prices.index[0].date(),
        fit_end=fit_prices.index[-1].date(),
        validation_start=validation.index[0].date(),
        validation_end=validation.index[-1].date(),
        fit_observations=len(fit_prices),
        validation_observations=len(validation),
    )


def _validate_prices(prices: pd.Series) -> pd.Series:
    if not isinstance(prices, pd.Series) or not isinstance(prices.index, pd.DatetimeIndex):
        raise ForecastingDataError("prices must be a Series with a DatetimeIndex.")
    if prices.empty or prices.index.hasnans or prices.index.has_duplicates:
        raise ForecastingDataError("prices must have non-empty, unique, non-missing dates.")
    values = pd.to_numeric(prices, errors="coerce").to_numpy(dtype="float64")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ForecastingDataError("prices must be finite, non-missing, and strictly positive.")
    return pd.Series(values, index=prices.index, name=prices.name or "close").sort_index()


def build_price_features(prices: pd.Series) -> pd.DataFrame:
    """Build one-step features for each date using observations strictly before it."""
    series = _validate_prices(prices)
    past = series.shift(1)
    frame = pd.DataFrame(index=series.index)
    for lag in LAGS:
        frame[f"lag_{lag}"] = series.shift(lag)
    for window in ROLLING_WINDOWS:
        rolling = past.rolling(window=window, min_periods=window)
        frame[f"rolling_mean_{window}"] = rolling.mean()
        frame[f"rolling_std_{window}"] = rolling.std(ddof=1)
    return frame


def build_supervised_price_data(prices: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Return aligned features and price-level targets, dropping warm-up rows only."""
    series = _validate_prices(prices)
    features = build_price_features(series)
    valid = features.notna().all(axis=1)
    return features.loc[valid], series.loc[valid].rename("target")


def _features_from_history(history: list[float]) -> np.ndarray:
    if len(history) < max(LAGS):
        raise ForecastingDataError(f"At least {max(LAGS)} prior prices are required to forecast.")
    values: dict[str, float] = {}
    for lag in LAGS:
        values[f"lag_{lag}"] = float(history[-lag])
    for window in ROLLING_WINDOWS:
        past = np.asarray(history[-window:], dtype="float64")
        values[f"rolling_mean_{window}"] = float(past.mean())
        values[f"rolling_std_{window}"] = float(past.std(ddof=1))
    return np.asarray([values[name] for name in _feature_columns()], dtype="float64")


def _feature_columns() -> list[str]:
    return [
        *(f"lag_{lag}" for lag in LAGS),
        *(name for window in ROLLING_WINDOWS for name in (f"rolling_mean_{window}", f"rolling_std_{window}")),
    ]


@dataclass
class XGBoostPriceForecaster:
    """Train a reproducible XGBoost model and forecast recursively from train history."""

    config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.config = dict(DEFAULT_CONFIG if self.config is None else self.config)
        self._model: Any = None
        self._train: pd.Series | None = None
        self._xgboost_version: str | None = None

    @property
    def xgboost_version(self) -> str:
        if self._xgboost_version is None:
            raise ForecastingError("XGBoost version is available after fitting.")
        return self._xgboost_version

    def fit(self, train_prices: pd.Series) -> "XGBoostPriceForecaster":
        train = _validate_prices(train_prices)
        features, target = build_supervised_price_data(train)
        if len(target) < 30:
            raise ForecastingDataError(
                f"Insufficient history: need at least {max(LAGS) + 30} prices; got {len(train)}."
            )
        try:
            import xgboost
        except ImportError as exc:
            raise ForecastingError(
                "XGBoost is required for Stage 12A; install dependencies from requirements.txt."
            ) from exc
        self._model = xgboost.XGBRegressor(**self.config)
        self._model.fit(features, target)
        self._train = train
        self._xgboost_version = xgboost.__version__
        return self

    def forecast(self, forecast_index: pd.DatetimeIndex) -> pd.Series:
        if self._model is None or self._train is None:
            raise ForecastingError("Fit the XGBoost forecaster before requesting a forecast.")
        if (
            not isinstance(forecast_index, pd.DatetimeIndex)
            or forecast_index.empty
            or forecast_index.hasnans
            or forecast_index.has_duplicates
            or not forecast_index.is_monotonic_increasing
            or forecast_index[0] <= self._train.index[-1]
        ):
            raise ForecastingDataError("forecast_index must contain unique future dates in order.")
        history = self._train.to_list()
        predictions: list[float] = []
        for _ in forecast_index:
            row = _features_from_history(history).reshape(1, -1)
            prediction = float(self._model.predict(row)[0])
            if not np.isfinite(prediction):
                raise ForecastingError("XGBoost produced a non-finite forecast.")
            predictions.append(prediction)
            history.append(prediction)
        return pd.Series(predictions, index=forecast_index.copy(), name="xgboost_forecast")

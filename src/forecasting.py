"""Leakage-free time-series forecasting pipeline (Random Forest, Linear Regression, Naive)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RF_FEATURE_COLS: list[str] = [
    "Return_1d",
    "Return_2d",
    "Return_3d",
    "Return_5d",
    "Return_10d",
    "Close_to_MA5",
    "Close_to_MA20",
    "Close_to_MA50",
    "Volatility_20d",
    "RSI_14",
    "HL_Spread",
    "Vol_Ratio_20d",
]

LR_FEATURE_COLS: list[str] = [
    "Close_t",
    "Close_lag1",
    "Close_lag2",
    "Close_lag5",
    "MA5",
    "MA20",
    "MA50",
]


@dataclass
class ForecastResult:
    """Container for chronological evaluation metrics, test predictions, and future projections."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    n_train: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_test: int
    metrics_df: pd.DataFrame
    test_predictions_df: pd.DataFrame
    future_forecast_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    last_actual_close: float
    last_actual_date: pd.Timestamp


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute Relative Strength Index (RSI) causally."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def build_supervised_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct causal technical features at time t to predict t+1."""
    work = df.sort_values("Date").reset_index(drop=True).copy()
    close = work["Close"].astype(float)
    high = work["High"].astype(float)
    low = work["Low"].astype(float)
    volume = work["Volume"].astype(float)

    work["Close_t"] = close
    work["Close_lag1"] = close.shift(1)
    work["Close_lag2"] = close.shift(2)
    work["Close_lag5"] = close.shift(5)

    work["MA5"] = close.rolling(5, min_periods=5).mean()
    work["MA20"] = close.rolling(20, min_periods=20).mean()
    work["MA50"] = close.rolling(50, min_periods=50).mean()

    work["Return_1d"] = close.pct_change(1)
    work["Return_2d"] = close.pct_change(2)
    work["Return_3d"] = close.pct_change(3)
    work["Return_5d"] = close.pct_change(5)
    work["Return_10d"] = close.pct_change(10)

    work["Close_to_MA5"] = (close / work["MA5"]) - 1.0
    work["Close_to_MA20"] = (close / work["MA20"]) - 1.0
    work["Close_to_MA50"] = (close / work["MA50"]) - 1.0

    work["Volatility_20d"] = work["Return_1d"].rolling(20, min_periods=20).std()
    work["RSI_14"] = _compute_rsi(close, window=14) / 100.0
    work["HL_Spread"] = ((high - low) / close.replace(0.0, np.nan)).fillna(0.0)

    vol_ma20 = volume.rolling(20, min_periods=1).mean()
    work["Vol_Ratio_20d"] = np.where(vol_ma20 > 0, volume / vol_ma20, 1.0)

    # Next-day targets (strictly t+1)
    work["Target_Next_Close"] = close.shift(-1)
    work["Target_Next_Return"] = (work["Target_Next_Close"] / close) - 1.0
    work["Target_Date"] = work["Date"].shift(-1)

    return work


def _evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict[str, object]:
    """Compute RMSE (Rp), MAE (Rp), MAPE (%), and R2 Score."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    safe_true = np.where(np.abs(y_true) > 1e-9, np.abs(y_true), 1e-9)
    mape = float(np.mean(np.abs((y_true - y_pred) / safe_true)) * 100.0)
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    return {
        "Model": model_name,
        "RMSE (Rp)": rmse,
        "MAE (Rp)": mae,
        "MAPE (%)": mape,
        "R² Score": r2,
    }


def _build_single_step_features_from_history(
    closes: list[float],
    hl_spread_default: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Build RF and LR feature vectors from a rolling list of closing prices."""
    s = pd.Series(closes, dtype=float)
    c_t = float(s.iloc[-1])
    ma5 = float(s.tail(5).mean())
    ma20 = float(s.tail(20).mean())
    ma50 = float(s.tail(50).mean())

    ret_1d_series = s.pct_change(1).dropna()
    vol_20 = float(ret_1d_series.tail(20).std()) if len(ret_1d_series) >= 2 else 0.015
    rsi_14 = float(_compute_rsi(s, window=14).iloc[-1]) / 100.0

    rf_row = {
        "Return_1d": float(c_t / s.iloc[-2] - 1.0),
        "Return_2d": float(c_t / s.iloc[-3] - 1.0),
        "Return_3d": float(c_t / s.iloc[-4] - 1.0),
        "Return_5d": float(c_t / s.iloc[-6] - 1.0),
        "Return_10d": float(c_t / s.iloc[-11] - 1.0),
        "Close_to_MA5": (c_t / ma5) - 1.0,
        "Close_to_MA20": (c_t / ma20) - 1.0,
        "Close_to_MA50": (c_t / ma50) - 1.0,
        "Volatility_20d": vol_20,
        "RSI_14": rsi_14,
        "HL_Spread": hl_spread_default,
        "Vol_Ratio_20d": 1.0,
    }
    lr_row = {
        "Close_t": c_t,
        "Close_lag1": float(s.iloc[-2]),
        "Close_lag2": float(s.iloc[-3]),
        "Close_lag5": float(s.iloc[-6]),
        "MA5": ma5,
        "MA20": ma20,
        "MA50": ma50,
    }
    return rf_row, lr_row


def run_forecasting_pipeline(
    df: pd.DataFrame,
    horizon: int = 30,
    train_ratio: float = 0.8,
    n_estimators: int = 200,
    max_depth: int | None = 10,
    random_state: int = 42,
) -> ForecastResult:
    """Train Random Forest, Linear Regression, and Naive models on chronological 80:20 split and forecast t+1..t+horizon."""
    if not 1 <= horizon <= 30:
        raise ValueError("Horizon prediksi harus berada di rentang 1 hingga 30 hari bursa.")

    featured = build_supervised_features(df)
    supervised = featured.dropna(subset=RF_FEATURE_COLS + LR_FEATURE_COLS + ["Target_Next_Close", "Target_Next_Return", "Target_Date"]).reset_index(drop=True)

    if len(supervised) < 60:
        raise ValueError(
            f"Jumlah observasi valid setelah feature engineering terlalu sedikit ({len(supervised)} baris). "
            "Minimal diperlukan 60 baris agar split 80:20 stabil."
        )

    split_idx = int(len(supervised) * train_ratio)
    split_idx = max(30, min(split_idx, len(supervised) - 10))

    train_df = supervised.iloc[:split_idx].copy()
    test_df = supervised.iloc[split_idx:].copy()

    # 1. Main Model: Random Forest Regressor (predicts next-day return, reconstructs price)
    rf_model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=1,
    )
    rf_model.fit(train_df[RF_FEATURE_COLS], train_df["Target_Next_Return"])
    rf_test_ret = rf_model.predict(test_df[RF_FEATURE_COLS])
    rf_test_pred = test_df["Close_t"].to_numpy() * (1.0 + rf_test_ret)

    # 2. Baseline 1: Linear Regression (multivariate on lag prices & moving averages)
    lr_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", LinearRegression()),
        ]
    )
    lr_model.fit(train_df[LR_FEATURE_COLS], train_df["Target_Next_Close"])
    lr_test_pred = lr_model.predict(test_df[LR_FEATURE_COLS])

    # 3. Baseline 2: Naive Forecast (previous day's close price)
    naive_test_pred = test_df["Close_t"].to_numpy()

    y_test_actual = test_df["Target_Next_Close"].to_numpy()

    metrics_rows = [
        _evaluate_metrics(y_test_actual, rf_test_pred, "Random Forest Regressor (Utama)"),
        _evaluate_metrics(y_test_actual, lr_test_pred, "Linear Regression (Baseline)"),
        _evaluate_metrics(y_test_actual, naive_test_pred, "Naive Forecast (Baseline t-1)"),
    ]
    metrics_df = pd.DataFrame(metrics_rows)

    test_predictions_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(test_df["Target_Date"]).reset_index(drop=True),
            "Harga Aktual (Rp)": y_test_actual,
            "Random Forest (Rp)": rf_test_pred,
            "Linear Regression (Rp)": lr_test_pred,
            "Naive Forecast (Rp)": naive_test_pred,
        }
    )

    # Refit models on all supervised rows before generating out-of-sample future horizon t+1..t+horizon
    rf_full = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=3,
        random_state=random_state,
        n_jobs=1,
    )
    rf_full.fit(supervised[RF_FEATURE_COLS], supervised["Target_Next_Return"])

    lr_full = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", LinearRegression()),
        ]
    )
    lr_full.fit(supervised[LR_FEATURE_COLS], supervised["Target_Next_Close"])

    feature_importance_df = (
        pd.DataFrame(
            {
                "Fitur": RF_FEATURE_COLS,
                "Importance": rf_full.feature_importances_,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    raw_sorted = df.sort_values("Date").reset_index(drop=True)
    last_actual_close = float(raw_sorted["Close"].iloc[-1])
    last_actual_date = pd.to_datetime(raw_sorted["Date"].iloc[-1])

    rf_history = raw_sorted["Close"].astype(float).tail(80).tolist()
    lr_history = raw_sorted["Close"].astype(float).tail(80).tolist()
    hl_spread_default = float(featured["HL_Spread"].tail(20).mean())

    # Clip projected single-day returns using observed historical 99th percentile bounds
    hist_abs_ret = float(supervised["Target_Next_Return"].abs().quantile(0.99))
    max_step_ret = max(0.03, min(hist_abs_ret, 0.15))

    future_dates = pd.bdate_range(start=last_actual_date + pd.Timedelta(days=1), periods=horizon)
    future_rows: list[dict[str, object]] = []

    for step_idx, next_date in enumerate(future_dates, start=1):
        rf_feats, _ = _build_single_step_features_from_history(rf_history, hl_spread_default)
        _, lr_feats = _build_single_step_features_from_history(lr_history, hl_spread_default)

        pred_rf_ret = float(rf_full.predict(pd.DataFrame([rf_feats])[RF_FEATURE_COLS])[0])
        pred_rf_ret = float(np.clip(pred_rf_ret, -max_step_ret, max_step_ret))
        pred_rf_price = max(1.0, rf_history[-1] * (1.0 + pred_rf_ret))

        pred_lr_price = float(lr_full.predict(pd.DataFrame([lr_feats])[LR_FEATURE_COLS])[0])
        pred_lr_price = max(1.0, pred_lr_price)

        rf_history.append(pred_rf_price)
        lr_history.append(pred_lr_price)

        pct_vs_t0 = ((pred_rf_price / last_actual_close) - 1.0) * 100.0
        future_rows.append(
            {
                "Hari Ke-": f"t+{step_idx}",
                "Date": next_date,
                "Prediksi Random Forest (Rp)": pred_rf_price,
                "Perubahan RF vs Terakhir (%)": pct_vs_t0,
                "Prediksi Linear Regression (Rp)": pred_lr_price,
                "Baseline Naive Forecast (Rp)": last_actual_close,
            }
        )

    future_forecast_df = pd.DataFrame(future_rows)

    return ForecastResult(
        train_start=pd.to_datetime(train_df["Target_Date"].iloc[0]),
        train_end=pd.to_datetime(train_df["Target_Date"].iloc[-1]),
        n_train=int(len(train_df)),
        test_start=pd.to_datetime(test_df["Target_Date"].iloc[0]),
        test_end=pd.to_datetime(test_df["Target_Date"].iloc[-1]),
        n_test=int(len(test_df)),
        metrics_df=metrics_df,
        test_predictions_df=test_predictions_df,
        future_forecast_df=future_forecast_df,
        feature_importance_df=feature_importance_df,
        last_actual_close=last_actual_close,
        last_actual_date=last_actual_date,
    )

"""Plotly interactive visualizations for JII historical charts, forecasts, and zakat simulation."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.zakat import ZakatEvaluation


def create_historical_chart(
    df: pd.DataFrame,
    ticker: str,
    chart_type: str = "Candlestick",
) -> go.Figure:
    """Create interactive Plotly chart with Close/Candlestick, MA20, MA50, and Volume subplot."""
    work = df.sort_values("Date").copy()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
        subplot_titles=(f"Pergerakan Harga & Moving Average ({ticker})", "Volume Perdagangan"),
    )

    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=work["Date"],
                open=work["Open"],
                high=work["High"],
                low=work["Low"],
                close=work["Close"],
                name="OHLC",
                increasing_line_color="#059669",
                decreasing_line_color="#dc2626",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=work["Date"],
                y=work["Close"],
                mode="lines",
                name="Close Price",
                line=dict(color="#047857", width=2),
            ),
            row=1,
            col=1,
        )

    if "MA20" in work.columns:
        fig.add_trace(
            go.Scatter(
                x=work["Date"],
                y=work["MA20"],
                mode="lines",
                name="MA20",
                line=dict(color="#d97706", width=1.6),
            ),
            row=1,
            col=1,
        )

    if "MA50" in work.columns:
        fig.add_trace(
            go.Scatter(
                x=work["Date"],
                y=work["MA50"],
                mode="lines",
                name="MA50",
                line=dict(color="#2563eb", width=1.8),
            ),
            row=1,
            col=1,
        )

    vol_colors = [
        "#10b981" if c >= o else "#ef4444"
        for c, o in zip(work["Close"], work["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=work["Date"],
            y=work["Volume"],
            name="Volume",
            marker_color=vol_colors,
            opacity=0.75,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        height=600,
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_yaxes(title_text="Harga (Rp)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


def create_test_comparison_chart(test_predictions_df: pd.DataFrame, ticker: str) -> go.Figure:
    """Plot actual vs predicted prices on the 20% out-of-sample chronological test set."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=test_predictions_df["Date"],
            y=test_predictions_df["Harga Aktual (Rp)"],
            mode="lines",
            name="Harga Aktual",
            line=dict(color="#0f172a", width=2.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_predictions_df["Date"],
            y=test_predictions_df["Random Forest (Rp)"],
            mode="lines",
            name="Random Forest (Utama)",
            line=dict(color="#059669", width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_predictions_df["Date"],
            y=test_predictions_df["Linear Regression (Rp)"],
            mode="lines",
            name="Linear Regression (Baseline)",
            line=dict(color="#2563eb", width=1.7, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_predictions_df["Date"],
            y=test_predictions_df["Naive Forecast (Rp)"],
            mode="lines",
            name="Naive Forecast (t-1)",
            line=dict(color="#94a3b8", width=1.3, dash="dash"),
        )
    )

    fig.update_layout(
        title=f"Perbandingan Harga Aktual vs Prediksi pada Data Uji (20%) — {ticker}",
        xaxis_title="Tanggal",
        yaxis_title="Harga (Rp)",
        template="plotly_white",
        hovermode="x unified",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def create_future_forecast_chart(
    df_raw: pd.DataFrame,
    future_forecast_df: pd.DataFrame,
    ticker: str,
) -> go.Figure:
    """Plot recent 60 trading days of actual Close prices plus t+1..t+N projections."""
    recent = df_raw.sort_values("Date").tail(60).copy()
    last_date = pd.to_datetime(recent["Date"].iloc[-1])
    last_close = float(recent["Close"].iloc[-1])

    rf_dates = [last_date] + pd.to_datetime(future_forecast_df["Date"]).tolist()
    rf_vals = [last_close] + future_forecast_df["Prediksi Random Forest (Rp)"].astype(float).tolist()
    lr_vals = [last_close] + future_forecast_df["Prediksi Linear Regression (Rp)"].astype(float).tolist()
    naive_vals = [last_close] + future_forecast_df["Baseline Naive Forecast (Rp)"].astype(float).tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent["Date"],
            y=recent["Close"],
            mode="lines",
            name="Historis Aktual (60 Hari Terakhir)",
            line=dict(color="#0f172a", width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rf_dates,
            y=rf_vals,
            mode="lines+markers",
            name="Proyeksi Random Forest",
            line=dict(color="#059669", width=2.4),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rf_dates,
            y=lr_vals,
            mode="lines",
            name="Proyeksi Linear Regression",
            line=dict(color="#2563eb", width=1.8, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rf_dates,
            y=naive_vals,
            mode="lines",
            name="Baseline Naive",
            line=dict(color="#94a3b8", width=1.4, dash="dash"),
        )
    )

    fig.update_layout(
        title=f"Proyeksi Harga Saham {ticker} ({len(future_forecast_df)} Hari Bursa ke Depan)",
        xaxis_title="Tanggal",
        yaxis_title="Harga (Rp)",
        template="plotly_white",
        hovermode="x unified",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def create_feature_importance_chart(feature_importance_df: pd.DataFrame) -> go.Figure:
    """Create horizontal bar chart showing Random Forest feature importances."""
    top_df = feature_importance_df.sort_values("Importance", ascending=True).copy()
    fig = go.Figure(
        go.Bar(
            x=top_df["Importance"],
            y=top_df["Fitur"],
            orientation="h",
            marker_color="#059669",
        )
    )
    fig.update_layout(
        title="Kontribusi Fitur (Random Forest)",
        xaxis_title="Importance",
        yaxis_title="",
        template="plotly_white",
        height=360,
        margin=dict(l=10, r=20, t=45, b=20),
    )
    return fig


def create_zakat_comparison_chart(
    current_eval: ZakatEvaluation,
    projected_eval: ZakatEvaluation,
    horizon_label: str,
) -> go.Figure:
    """Compare current and projected portfolio values against the 85g gold nisab threshold."""
    categories = ["Saat Ini (t0)", f"Proyeksi ({horizon_label})"]
    portfolio_vals = [current_eval.portfolio_value, projected_eval.portfolio_value]
    zakat_vals = [current_eval.zakat_amount, projected_eval.zakat_amount]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Nilai Portofolio vs Nisab (85g Emas)", "Nominal Zakat Saham (2,5%)"),
    )

    fig.add_trace(
        go.Bar(
            x=categories,
            y=portfolio_vals,
            name="Nilai Portofolio",
            marker_color=["#047857", "#0ea5e9"],
            text=[f"Rp {v:,.0f}" for v in portfolio_vals],
            textposition="auto",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=current_eval.nisab_value,
        line_dash="dash",
        line_color="#d97706",
        annotation_text=f"Nisab (85g): Rp {current_eval.nisab_value:,.0f}",
        annotation_position="top left",
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=categories,
            y=zakat_vals,
            name="Zakat 2,5%",
            marker_color=["#d97706", "#f59e0b"],
            text=[f"Rp {v:,.0f}" for v in zakat_vals],
            textposition="auto",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        height=390,
        template="plotly_white",
        showlegend=False,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_yaxes(title_text="Rupiah (Rp)", row=1, col=1)
    fig.update_yaxes(title_text="Rupiah (Rp)", row=1, col=2)
    return fig

"""Plotly interactive visualizations for JII historical charts, forecasts, and zakat simulation."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.zakat import ZakatEvaluation

_GRID_COLOR = "rgba(148, 163, 184, 0.22)"
_AXIS_LINE_COLOR = "rgba(148, 163, 184, 0.35)"


def _apply_vibrant_theme(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    """Apply a vibrant, transparent-canvas layout that adapts cleanly to light and dark modes."""
    layout_kwargs: dict = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(148, 163, 184, 0.05)",
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="rgba(15, 23, 42, 0.92)",
            bordercolor="#10b981",
            font=dict(color="#f8fafc", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=20, r=20, t=60, b=24),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(size=16))

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=True,
        gridcolor=_GRID_COLOR,
        linecolor=_AXIS_LINE_COLOR,
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=_GRID_COLOR,
        linecolor=_AXIS_LINE_COLOR,
        zeroline=False,
    )
    return fig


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
        vertical_spacing=0.07,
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
                increasing_line_color="#10b981",
                increasing_fillcolor="rgba(16, 185, 129, 0.75)",
                decreasing_line_color="#f43f5e",
                decreasing_fillcolor="rgba(244, 63, 94, 0.75)",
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
                line=dict(color="#06b6d4", width=2.4),
                fill="tozeroy",
                fillcolor="rgba(6, 182, 212, 0.14)",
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
                name="MA20 (Jangka Pendek)",
                line=dict(color="#f59e0b", width=2.0),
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
                name="MA50 (Jangka Menengah)",
                line=dict(color="#8b5cf6", width=2.1),
            ),
            row=1,
            col=1,
        )

    vol_colors = [
        "#10b981" if c >= o else "#f43f5e"
        for c, o in zip(work["Close"], work["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=work["Date"],
            y=work["Volume"],
            name="Volume",
            marker_color=vol_colors,
            opacity=0.82,
        ),
        row=2,
        col=1,
    )

    _apply_vibrant_theme(fig, height=620)
    fig.update_layout(xaxis_rangeslider_visible=False)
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
            line=dict(color="#38bdf8", width=2.8),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.10)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_predictions_df["Date"],
            y=test_predictions_df["Random Forest (Rp)"],
            mode="lines",
            name="Random Forest (Utama)",
            line=dict(color="#10b981", width=2.3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_predictions_df["Date"],
            y=test_predictions_df["Linear Regression (Rp)"],
            mode="lines",
            name="Linear Regression (Baseline)",
            line=dict(color="#f59e0b", width=2.0, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_predictions_df["Date"],
            y=test_predictions_df["Naive Forecast (Rp)"],
            mode="lines",
            name="Naive Forecast (t-1)",
            line=dict(color="#ec4899", width=1.6, dash="dash"),
        )
    )

    _apply_vibrant_theme(
        fig,
        height=440,
        title=f"Perbandingan Harga Aktual vs Prediksi pada Data Uji (20%) — {ticker}",
    )
    fig.update_xaxes(title_text="Tanggal")
    fig.update_yaxes(title_text="Harga (Rp)")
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
            line=dict(color="#38bdf8", width=2.6),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rf_dates,
            y=rf_vals,
            mode="lines+markers",
            name="Proyeksi Random Forest",
            line=dict(color="#10b981", width=2.8),
            marker=dict(size=6, color="#34d399", line=dict(width=1.2, color="#064e3b")),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rf_dates,
            y=lr_vals,
            mode="lines",
            name="Proyeksi Linear Regression",
            line=dict(color="#f59e0b", width=2.1, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rf_dates,
            y=naive_vals,
            mode="lines",
            name="Baseline Naive",
            line=dict(color="#a855f7", width=1.7, dash="dash"),
        )
    )

    fig.add_shape(
        type="line",
        x0=last_date,
        x1=last_date,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="#f43f5e", width=1.6, dash="dashdot"),
    )
    fig.add_annotation(
        x=last_date,
        y=1,
        yref="paper",
        text="Titik t₀",
        showarrow=False,
        xanchor="right",
        yanchor="top",
        bgcolor="rgba(244, 63, 94, 0.85)",
        font=dict(color="#ffffff", size=11),
        borderpad=3,
    )

    _apply_vibrant_theme(
        fig,
        height=440,
        title=f"Proyeksi Harga Saham {ticker} ({len(future_forecast_df)} Hari Bursa ke Depan)",
    )
    fig.update_xaxes(title_text="Tanggal")
    fig.update_yaxes(title_text="Harga (Rp)")
    return fig


def create_feature_importance_chart(feature_importance_df: pd.DataFrame) -> go.Figure:
    """Create colorful horizontal gradient bar chart showing Random Forest feature importances."""
    top_df = feature_importance_df.sort_values("Importance", ascending=True).copy()
    importances = top_df["Importance"].astype(float).tolist()

    fig = go.Figure(
        go.Bar(
            x=importances,
            y=top_df["Fitur"],
            orientation="h",
            text=[f"{v * 100:.1f}%" for v in importances],
            textposition="outside",
            marker=dict(
                color=importances,
                colorscale=[
                    [0.0, "#6366f1"],
                    [0.35, "#06b6d4"],
                    [0.7, "#10b981"],
                    [1.0, "#f59e0b"],
                ],
                line=dict(color="rgba(255,255,255,0.25)", width=1),
            ),
        )
    )

    _apply_vibrant_theme(fig, height=370, title="Kontribusi Fitur (Random Forest)")
    max_imp = max(importances) if importances else 0.2
    fig.update_xaxes(title_text="Importance", range=[0, max_imp * 1.22])
    fig.update_yaxes(title_text="", showgrid=False)
    fig.update_layout(margin=dict(l=10, r=30, t=55, b=24))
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
            marker=dict(
                color=["#14b8a6", "#3b82f6"],
                line=dict(color="rgba(255,255,255,0.25)", width=1.2),
            ),
            text=[f"Rp {v:,.0f}" for v in portfolio_vals],
            textposition="auto",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=current_eval.nisab_value,
        line_dash="dash",
        line_color="#f59e0b",
        line_width=2.2,
        annotation_text=f"Nisab (85g): Rp {current_eval.nisab_value:,.0f}",
        annotation_position="top left",
        annotation_bgcolor="rgba(245, 158, 11, 0.88)",
        annotation_font_color="#1e293b",
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=categories,
            y=zakat_vals,
            name="Zakat 2,5%",
            marker=dict(
                color=["#f59e0b", "#ec4899"],
                line=dict(color="rgba(255,255,255,0.25)", width=1.2),
            ),
            text=[f"Rp {v:,.0f}" for v in zakat_vals],
            textposition="auto",
        ),
        row=1,
        col=2,
    )

    _apply_vibrant_theme(fig, height=400)
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="Rupiah (Rp)", row=1, col=1)
    fig.update_yaxes(title_text="Rupiah (Rp)", row=1, col=2)
    return fig


def create_nisab_gauge_chart(evaluation: ZakatEvaluation, label: str = "Saat Ini (t0)") -> go.Figure:
    """Create a vibrant speedometer-style gauge showing portfolio progress toward 85g gold nisab."""
    ratio = float(evaluation.nisab_ratio_pct)
    max_axis = max(120.0, ((int(ratio // 50) + 1) * 50))
    bar_color = "#10b981" if evaluation.is_zakat_obligatory else ("#f59e0b" if evaluation.reaches_nisab else "#38bdf8")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=ratio,
            number={"suffix": "%", "font": {"size": 30}},
            delta={"reference": 100.0, "suffix": "% vs Nisab", "increasing": {"color": "#10b981"}, "decreasing": {"color": "#f43f5e"}},
            title={"text": f"Meteran Nisab 85g Emas — {label}", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, max_axis], "ticksuffix": "%"},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.3)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(244, 63, 94, 0.16)"},
                    {"range": [50, 100], "color": "rgba(245, 158, 11, 0.20)"},
                    {"range": [100, max_axis], "color": "rgba(16, 185, 129, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 4},
                    "thickness": 0.82,
                    "value": 100.0,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=24, r=24, t=48, b=12),
    )
    return fig

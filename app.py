"""SyariahStock Analytics: Prediksi Harga Saham JII dan Simulasi Zakat Portofolio."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.charts import (
    create_feature_importance_chart,
    create_future_forecast_chart,
    create_historical_chart,
    create_nisab_gauge_chart,
    create_test_comparison_chart,
    create_zakat_comparison_chart,
)
from src.data_loader import (
    add_technical_features,
    find_local_csv,
    get_available_stocks,
    get_summary_stats,
    inspect_uploaded_csv,
    load_stock_data,
)
from src.forecasting import ForecastResult, run_forecasting_pipeline
from src.zakat import NISAB_GOLD_GRAMS, SHARES_PER_LOT, evaluate_portfolio_zakat, format_idr

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="SyariahStock Analytics | JII & Zakat Portofolio",
    page_icon="🕌",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(125deg, #065f46 0%, #0d9488 45%, #2563eb 100%);
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(251, 191, 36, 0.45);
        box-shadow: 0 10px 28px -8px rgba(13, 148, 136, 0.38);
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
        line-height: 1.25;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.25);
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #ecfeff;
        margin-bottom: 0.75rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .pill-badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        padding: 0.24rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .pill-emerald { background: rgba(16, 185, 129, 0.28); border-color: rgba(52, 211, 153, 0.6); }
    .pill-cyan { background: rgba(6, 182, 212, 0.28); border-color: rgba(34, 211, 238, 0.6); }
    .pill-amber { background: rgba(245, 158, 11, 0.28); border-color: rgba(251, 191, 36, 0.6); }
    .pill-violet { background: rgba(139, 92, 246, 0.30); border-color: rgba(167, 139, 250, 0.6); }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.08), rgba(59, 130, 246, 0.08));
        border: 1px solid rgba(20, 184, 166, 0.28);
        border-left: 4px solid #10b981;
        padding: 0.85rem 1rem;
        border-radius: 12px;
    }
    button[data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        font-weight: 600;
    }
    .edu-card {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border-left: 5px solid #f59e0b;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        color: #451a03;
        margin-top: 0.9rem;
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.14);
    }
    /* Sidebar theme: deep emerald-teal-indigo gradient with high-contrast labels */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #064e3b 52%, #1e1b4b 100%);
        border-right: 2px solid rgba(45, 212, 191, 0.38);
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2 {
        color: #fde68a !important;
    }
    section[data-testid="stSidebar"] h3 {
        color: #5eead4 !important;
    }
    section[data-testid="stSidebar"] label[data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] li,
    section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] p,
    section[data-testid="stSidebar"] div[data-testid="stRadio"] label p {
        color: #f1f5f9 !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(45, 212, 191, 0.32);
    }
    section[data-testid="stSidebar"] div[data-testid="stFileUploaderDropzone"] {
        background: rgba(15, 23, 42, 0.55);
        border: 1.5px dashed #2dd4bf;
        border-radius: 12px;
        color: #f8fafc;
    }
    section[data-testid="stSidebar"] div[data-testid="stFileUploaderDropzone"] small {
        color: #cbd5e1 !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stExpander"] details {
        background: rgba(15, 23, 42, 0.42);
        border: 1px solid rgba(94, 234, 212, 0.30);
        border-radius: 10px;
    }
    section[data-testid="stSidebar"] div[data-testid="stExpander"] summary p {
        color: #e2e8f0 !important;
    }
    section[data-testid="stSidebar"] button[kind="headerNoPadding"],
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
        color: #f8fafc !important;
    }
    /* Calculator-style Zakat UI */
    .calc-panel-header {
        background: linear-gradient(135deg, #065f46 0%, #0f766e 100%);
        color: #ffffff;
        padding: 0.75rem 1.05rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 0.85rem;
        border: 1px solid rgba(52, 211, 153, 0.45);
        letter-spacing: 0.01em;
    }
    .calc-lcd {
        background: linear-gradient(145deg, #091e1a 0%, #0f172a 60%, #172554 100%);
        border: 2px solid #10b981;
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        color: #ecfdf5;
        box-shadow: inset 0 0 24px rgba(16, 185, 129, 0.16), 0 10px 25px -8px rgba(15, 23, 42, 0.45);
        margin-bottom: 0.9rem;
    }
    .calc-lcd-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        border-bottom: 1px dashed rgba(94, 234, 212, 0.28);
        padding-bottom: 0.65rem;
        margin-bottom: 0.85rem;
        font-size: 0.8rem;
        color: #99f6e4;
    }
    .calc-status-pill {
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.76rem;
    }
    .calc-status-ok { background: rgba(16, 185, 129, 0.25); color: #6ee7b7; border: 1px solid #10b981; }
    .calc-status-wait { background: rgba(245, 158, 11, 0.25); color: #fcd34d; border: 1px solid #f59e0b; }
    .calc-status-no { background: rgba(56, 189, 248, 0.20); color: #bae6fd; border: 1px solid #38bdf8; }
    .calc-lcd-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 1rem;
    }
    .calc-lcd-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.2rem;
    }
    .calc-lcd-amount {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 1.65rem;
        font-weight: 800;
        color: #fde047;
        line-height: 1.2;
    }
    .calc-lcd-sub {
        font-size: 0.82rem;
        color: #cbd5e1;
        margin-top: 0.25rem;
    }
    .calc-tape {
        background: rgba(148, 163, 184, 0.08);
        border: 1px dashed rgba(45, 212, 191, 0.45);
        border-radius: 12px;
        padding: 0.8rem 1rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.82rem;
        line-height: 1.65;
        margin-top: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300, show_spinner=False)
def cached_stock_catalog() -> dict[str, dict[str, str]]:
    """Cache workspace CSV discovery so sidebar reruns stay instant."""
    return get_available_stocks(BASE_DIR)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fetch_data(ticker: str, period: str, prefer_local: bool) -> tuple[pd.DataFrame, str]:
    """Cache downloaded or local workspace stock data to keep UI responsive."""
    df, source_info = load_stock_data(
        ticker=ticker,
        period=period,
        uploaded_csv=None,
        prefer_local=prefer_local,
        base_dir=BASE_DIR,
    )
    df = add_technical_features(df)
    return df, source_info


@st.cache_data(show_spinner=False)
def cached_forecast(
    df_json: str,
    horizon: int,
    n_estimators: int,
    max_depth: int | None,
) -> ForecastResult:
    """Cache time-series modeling results per dataset and model configuration."""
    df = pd.read_json(io.StringIO(df_json), orient="split")
    df["Date"] = pd.to_datetime(df["Date"])
    return run_forecasting_pipeline(
        df=df,
        horizon=horizon,
        train_ratio=0.8,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )


def render_hero() -> None:
    """Display top header banner with title and target audience context."""
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">SyariahStock Analytics: Prediksi Harga Saham Jakarta Islamic Index (JII) dan Simulasi Zakat Portofolio</div>
            <div class="hero-sub">
                Platform analitik kuantitatif berbasis Machine Learning &amp; kepatuhan Fatwa DSN-MUI No. 80 untuk pengambilan keputusan investasi syariah yang amanah, terukur, dan bebas spekulasi.
            </div>
            <div class="badge-row">
                <span class="pill-badge pill-emerald">👤 Investor Ritel Muslim</span>
                <span class="pill-badge pill-cyan">💼 Manajer Portofolio Syariah</span>
                <span class="pill-badge pill-amber">🕌 Amil &amp; Lembaga Zakat</span>
                <span class="pill-badge pill-violet">📊 Time-Series Split 80:20</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict:
    """Render sidebar controls for dynamic CSV upload, JII/custom ticker, and forecast settings."""
    st.sidebar.header("⚙️ Pengaturan Analisis")

    # 1. Always-available dynamic CSV uploader in sidebar
    st.sidebar.subheader("📤 Upload CSV Saham (Dinamis)")
    uploaded_csv = st.sidebar.file_uploader(
        "Unggah file CSV historis saham",
        type=["csv"],
        help=(
            "Mendukung seluruh format dataset contoh: "
            "(1) Date,Close,High,Low,Open,Volume,Ticker | "
            "(2) Date,Open,High,Low,Close,Adj Close,Volume | "
            "(3) Date;Close;High;Low;Open;Volume (titik koma / multi-header)."
        ),
    )

    with st.sidebar.expander("ℹ️ Format CSV yang Didukung", expanded=False):
        st.markdown(
            "- **Pemisah**: Koma (`,`) atau titik koma (`;`)\n"
            "- **Kolom wajib**: `Date` dan `Close` (atau `Adj Close`)\n"
            "- **Kolom opsional**: `Open`, `High`, `Low`, `Volume`, `Ticker`\n"
            "- **Tanggal**: `YYYY-MM-DD` atau `DD/MM/YYYY`"
        )

    stock_catalog = cached_stock_catalog()
    uploaded_ticker: str | None = None
    data_mode = "Yahoo Finance (Auto Fallback Lokal)"
    period = "5y"

    if uploaded_csv is not None:
        try:
            csv_meta = inspect_uploaded_csv(uploaded_csv)
            detected_tickers: list[str] = csv_meta["tickers"]
        except Exception:
            detected_tickers = []

        if len(detected_tickers) > 1:
            uploaded_ticker = st.sidebar.selectbox(
                "Pilih Ticker dari CSV Unggahan",
                options=detected_tickers,
                index=0,
            )
            selected_ticker = uploaded_ticker
        elif len(detected_tickers) == 1:
            uploaded_ticker = detected_tickers[0]
            selected_ticker = uploaded_ticker
        else:
            selected_ticker = st.sidebar.text_input(
                "Kode Ticker Saham (CSV)",
                value="CUSTOM.JK",
            ).strip().upper() or "CUSTOM.JK"

        data_mode = "Upload File CSV"
        st.sidebar.success(f"CSV Aktif: **{uploaded_csv.name}** ({selected_ticker})")
    else:
        st.sidebar.divider()
        st.sidebar.subheader("📈 Pemilihan Saham & Sumber Data")
        custom_option = "__CUSTOM__"
        ticker_options = list(stock_catalog.keys()) + [custom_option]
        default_idx = ticker_options.index("TLKM.JK") if "TLKM.JK" in ticker_options else 0

        chosen = st.sidebar.selectbox(
            "Pilih Saham JII / Dataset Workspace",
            options=ticker_options,
            index=default_idx,
            format_func=lambda t: (
                "➕ Input Ticker Kustom (yfinance)..."
                if t == custom_option
                else f"{t} — {stock_catalog.get(t, {}).get('name', t)}"
            ),
        )

        if chosen == custom_option:
            selected_ticker = (
                st.sidebar.text_input(
                    "Masukkan Kode Ticker Yahoo Finance",
                    value="BRIS.JK",
                    help="Contoh emiten syariah BEI: BRIS.JK, MDKA.JK, ASII.JK, ^JKII",
                )
                .strip()
                .upper()
                or "BRIS.JK"
            )
            st.sidebar.caption("Sektor: **Ticker Kustom (Dinamis)**")
        else:
            selected_ticker = chosen
            meta = stock_catalog.get(selected_ticker, {})
            st.sidebar.caption(f"Sektor: **{meta.get('sector', 'Saham BEI')}**")

        has_local = find_local_csv(selected_ticker, base_dir=BASE_DIR) is not None
        source_modes = [
            "Yahoo Finance (Auto Fallback Lokal)",
            "Dataset Lokal Workspace (Offline)",
        ]
        data_mode = st.sidebar.radio("Sumber Pengambilan Data", options=source_modes, index=0)
        if data_mode == "Yahoo Finance (Auto Fallback Lokal)":
            period = st.sidebar.selectbox(
                "Periode Historis (yfinance)",
                options=["5y", "2y", "1y", "max"],
                index=0,
            )
        elif not has_local:
            st.sidebar.warning(
                f"Dataset lokal untuk {selected_ticker} belum tersedia di workspace; "
                "gunakan mode Yahoo Finance atau unggah CSV di atas."
            )

    st.sidebar.divider()
    st.sidebar.subheader("🤖 Parameter Prediksi")
    horizon = st.sidebar.slider(
        "Horizon Proyeksi (Hari Bursa)",
        min_value=1,
        max_value=30,
        value=30,
        help="Jumlah hari bursa ke depan (t+1 hingga t+30) untuk diproyeksikan.",
    )
    n_estimators = st.sidebar.select_slider(
        "Jumlah Trees (Random Forest)",
        options=[50, 100, 150, 200, 300],
        value=100,
    )
    depth_choice = st.sidebar.selectbox(
        "Kedalaman Maksimum Tree",
        options=["10 (Direkomendasikan)", "6 (Konservatif)", "15 (Fleksibel)", "Tanpa Batas"],
        index=0,
    )
    depth_map = {
        "10 (Direkomendasikan)": 10,
        "6 (Konservatif)": 6,
        "15 (Fleksibel)": 15,
        "Tanpa Batas": None,
    }

    st.sidebar.divider()
    st.sidebar.info(
        "**Prinsip Syariah (Fatwa DSN-MUI No. 80)**\n\n"
        "Transaksi efek syariah wajib terhindar dari *gharar*, *maysir*, *riba*, dan spekulasi manipulatif. "
        "Gunakan proyeksi harga hanya sebagai alat bantu evaluasi."
    )

    return {
        "ticker": selected_ticker,
        "data_mode": data_mode,
        "period": period,
        "uploaded_csv": uploaded_csv,
        "uploaded_ticker": uploaded_ticker,
        "horizon": horizon,
        "n_estimators": n_estimators,
        "max_depth": depth_map[depth_choice],
    }


def main() -> None:
    render_hero()
    cfg = render_sidebar()
    ticker = cfg["ticker"]

    # Load data dynamically from uploaded CSV, yfinance, or workspace fallback
    df_raw: pd.DataFrame | None = None
    source_info = ""

    with st.spinner(f"Memuat data historis {ticker}..."):
        try:
            if cfg["uploaded_csv"] is not None:
                df_raw, source_info = load_stock_data(
                    ticker=ticker,
                    period=cfg["period"],
                    uploaded_csv=cfg["uploaded_csv"],
                    base_dir=BASE_DIR,
                    uploaded_ticker=cfg["uploaded_ticker"],
                )
                df_raw = add_technical_features(df_raw)
            else:
                prefer_local = cfg["data_mode"] == "Dataset Lokal Workspace (Offline)"
                df_raw, source_info = cached_fetch_data(
                    ticker=ticker,
                    period=cfg["period"],
                    prefer_local=prefer_local,
                )
        except Exception as exc:
            st.error(f"Gagal memuat data untuk **{ticker}**: {exc}")
            st.stop()

    assert df_raw is not None
    stats = get_summary_stats(df_raw)

    st.caption(
        f"📌 **Sumber Data Aktif:** {source_info} | "
        f"**Rentang Tanggal:** {stats['start_date']} s.d. {stats['last_date']} "
        f"({int(stats['n_rows']):,} hari bursa)"
    )

    # Top KPI summary cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            label="Harga Penutupan Terakhir",
            value=format_idr(float(stats["last_close"])),
            delta=f"{format_idr(float(stats['daily_change']))} ({float(stats['daily_return']):+.2f}%)",
        )
    with k2:
        st.metric(
            label="Return Harian & Rata-rata",
            value=f"{float(stats['daily_return']):+.2f}%",
            delta=f"Mean: {float(stats['mean_daily_return']):+.3f}% / hari",
        )
    with k3:
        st.metric(
            label="Volatilitas (Std Return)",
            value=f"{float(stats['daily_volatility']):.2f}% / hari",
            delta=f"Tahunan: {float(stats['annual_volatility']):.2f}%",
            delta_color="off",
        )
    with k4:
        st.metric(
            label="Rentang 52 Minggu (Low–High)",
            value=format_idr(float(stats["high_52w"])),
            delta=f"Low: {format_idr(float(stats['low_52w']))}",
            delta_color="off",
        )

    # Compute forecasting pipeline once for tabs 2 & 3
    forecast_res: ForecastResult | None = None
    forecast_error: str | None = None
    try:
        with st.spinner("Melatih Random Forest Regressor & model baseline (80:20 chronological split)..."):
            forecast_res = cached_forecast(
                df_json=df_raw[["Date", "Open", "High", "Low", "Close", "Volume"]].to_json(orient="split", date_format="iso"),
                horizon=cfg["horizon"],
                n_estimators=cfg["n_estimators"],
                max_depth=cfg["max_depth"],
            )
    except Exception as exc:
        forecast_error = str(exc)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Visualisasi Historis & Teknikal",
            "🤖 Prediksi Harga Saham (t+1 s.d. t+30)",
            "🕌 Simulasi Zakat Saham (DSN-MUI No. 80)",
            "📘 Metodologi & Edukasi Syariah",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Historical Visualization & Technical Indicators
    # ------------------------------------------------------------------
    with tab1:
        c_left, c_right = st.columns([3, 1])
        with c_left:
            st.subheader(f"Grafik Historis & Indikator Teknikal — {ticker}")
        with c_right:
            chart_type = st.radio(
                "Tipe Grafik",
                options=["Candlestick", "Line"],
                horizontal=True,
                key="hist_chart_type",
            )

        hist_fig = create_historical_chart(df_raw, ticker=ticker, chart_type=chart_type)
        st.plotly_chart(hist_fig, width="stretch")

        st.subheader("Statistik Ringkas & Data Fitur Turunan Terbaru")
        s1, s2, s3 = st.columns(3)
        latest_ma20 = df_raw["MA20"].iloc[-1]
        latest_ma50 = df_raw["MA50"].iloc[-1]
        s1.metric("Moving Average 20 Hari (MA20)", format_idr(float(latest_ma20)) if pd.notna(latest_ma20) else "-")
        s2.metric("Moving Average 50 Hari (MA50)", format_idr(float(latest_ma50)) if pd.notna(latest_ma50) else "-")
        s3.metric("Rata-rata Volume (20 Hari)", f"{int(stats['avg_volume_20d']):,} lembar")

        display_cols = ["Date", "Open", "High", "Low", "Close", "Volume", "MA20", "MA50", "Daily_Return"]
        recent_table = df_raw[display_cols].tail(20).sort_values("Date", ascending=False).copy()
        recent_table["Date"] = pd.to_datetime(recent_table["Date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(
            recent_table.style.format(
                {
                    "Open": "Rp {:,.0f}",
                    "High": "Rp {:,.0f}",
                    "Low": "Rp {:,.0f}",
                    "Close": "Rp {:,.0f}",
                    "Volume": "{:,.0f}",
                    "MA20": "Rp {:,.2f}",
                    "MA50": "Rp {:,.2f}",
                    "Daily_Return": "{:+.2f}%",
                },
                na_rep="-",
            ),
            width="stretch",
            hide_index=True,
        )

        csv_bytes = df_raw.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Data Historis + Indikator (CSV)",
            data=csv_bytes,
            file_name=f"{ticker.replace('^', '')}_historis_teknikal.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # TAB 2: Stock Price Prediction (t+1 to t+30)
    # ------------------------------------------------------------------
    with tab2:
        if forecast_error is not None or forecast_res is None:
            st.error(f"Modul prediksi tidak dapat dijalankan: {forecast_error}")
        else:
            st.subheader("Tabel Perbandingan Metrik Evaluasi pada Data Uji")
            st.dataframe(
                forecast_res.metrics_df.style.format(
                    {
                        "RMSE (Rp)": "Rp {:,.2f}",
                        "MAE (Rp)": "Rp {:,.2f}",
                        "MAPE (%)": "{:.2f}%",
                        "R² Score": "{:.4f}",
                    }
                ).highlight_min(
                    subset=["RMSE (Rp)", "MAE (Rp)", "MAPE (%)"],
                    props="background-color: #059669; color: #ffffff; font-weight: 600;",
                ).highlight_max(
                    subset=["R² Score"],
                    props="background-color: #059669; color: #ffffff; font-weight: 600;",
                ),
                width="stretch",
                hide_index=True,
            )

            st.plotly_chart(
                create_test_comparison_chart(forecast_res.test_predictions_df, ticker=ticker),
                width="stretch",
            )

            st.divider()
            st.subheader(f"Proyeksi Harga Saham 1–{cfg['horizon']} Hari Bursa ke Depan")

            last_proj = forecast_res.future_forecast_df.iloc[-1]
            t1_proj = forecast_res.future_forecast_df.iloc[0]
            p1, p2, p3 = st.columns(3)
            p1.metric(
                label="Harga Aktual Terakhir (t0)",
                value=format_idr(forecast_res.last_actual_close),
                delta=f"Tanggal {forecast_res.last_actual_date:%Y-%m-%d}",
                delta_color="off",
            )
            p2.metric(
                label="Proyeksi Random Forest (t+1)",
                value=format_idr(float(t1_proj["Prediksi Random Forest (Rp)"])),
                delta=f"{float(t1_proj['Perubahan RF vs Terakhir (%)']):+.2f}% vs t0",
            )
            p3.metric(
                label=f"Proyeksi Random Forest ({last_proj['Hari Ke-']})",
                value=format_idr(float(last_proj["Prediksi Random Forest (Rp)"])),
                delta=f"{float(last_proj['Perubahan RF vs Terakhir (%)']):+.2f}% vs t0",
            )

            st.plotly_chart(
                create_future_forecast_chart(df_raw, forecast_res.future_forecast_df, ticker=ticker),
                width="stretch",
            )

            col_tbl, col_imp = st.columns([3, 2])
            with col_tbl:
                st.markdown("**Rincian Proyeksi Harian (t+1 s.d. t+{})**".format(cfg["horizon"]))
                f_display = forecast_res.future_forecast_df.copy()
                f_display["Date"] = pd.to_datetime(f_display["Date"]).dt.strftime("%Y-%m-%d")
                st.dataframe(
                    f_display[
                        [
                            "Hari Ke-",
                            "Date",
                            "Prediksi Random Forest (Rp)",
                            "Perubahan RF vs Terakhir (%)",
                            "Prediksi Linear Regression (Rp)",
                            "Baseline Naive Forecast (Rp)",
                        ]
                    ].style.format(
                        {
                            "Prediksi Random Forest (Rp)": "Rp {:,.2f}",
                            "Perubahan RF vs Terakhir (%)": "{:+.2f}%",
                            "Prediksi Linear Regression (Rp)": "Rp {:,.2f}",
                            "Baseline Naive Forecast (Rp)": "Rp {:,.2f}",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                    height=350,
                )
            with col_imp:
                st.plotly_chart(
                    create_feature_importance_chart(forecast_res.feature_importance_df),
                    width="stretch",
                )

    # ------------------------------------------------------------------
    # TAB 3: Zakat Portfolio Calculator & Simulation (Fatwa DSN-MUI No. 80)
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Kalkulator & Simulasi Zakat Saham Syariah (Fatwa DSN-MUI No. 80)")
        st.caption(
            "Simulasi interaktif layaknya kalkulator finansial syariah: masukkan kepemilikan lot, harga emas, dan status haul "
            "untuk melihat kewajiban zakat mal 2,5% saat ini maupun proyeksi ke depan."
        )

        if "zakat_lots_input" not in st.session_state:
            st.session_state["zakat_lots_input"] = 300

        calc_left, calc_right = st.columns([1.02, 1.38], gap="large")

        with calc_left:
            st.markdown('<div class="calc-panel-header">🧮 Keypad &amp; Parameter Portofolio</div>', unsafe_allow_html=True)

            # Quick keypad preset buttons for lot size
            st.caption("Pilih Cepat Jumlah Lot (Preset):")
            kp1, kp2, kp3, kp4 = st.columns(4)
            if kp1.button("100 Lot", width="stretch", key="preset_100"):
                st.session_state["zakat_lots_input"] = 100
            if kp2.button("500 Lot", width="stretch", key="preset_500"):
                st.session_state["zakat_lots_input"] = 500
            if kp3.button("1.000 Lot", width="stretch", key="preset_1000"):
                st.session_state["zakat_lots_input"] = 1000
            if kp4.button("2.500 Lot", width="stretch", key="preset_2500"):
                st.session_state["zakat_lots_input"] = 2500

            lots = st.number_input(
                "Jumlah Lot Saham Dimiliki (1 Lot = 100 Lembar)",
                min_value=0,
                max_value=10_000_000,
                step=10,
                key="zakat_lots_input",
                help="1 lot = 100 lembar saham sesuai aturan perdagangan BEI.",
            )
            gold_price = st.number_input(
                "Harga Emas per Gram Saat Ini (Rp)",
                min_value=100_000,
                max_value=10_000_000,
                value=1_550_000,
                step=25_000,
                help="Digunakan untuk menghitung Nisab Zakat = 85 gram emas.",
            )
            haul_choice = st.selectbox(
                "Status Haul Kepemilikan",
                options=["Sudah Mencapai 1 Tahun (Haul)", "Belum Mencapai 1 Tahun"],
                index=0,
            )
            haul_met = haul_choice.startswith("Sudah")

            if forecast_res is not None:
                max_h = len(forecast_res.future_forecast_df)
                sim_step = st.slider(
                    "Hari Proyeksi Simulasi (t+n)",
                    min_value=1,
                    max_value=max_h,
                    value=max_h,
                    key="zakat_sim_step",
                )
                model_choice = st.radio(
                    "Model Acuan Proyeksi Harga",
                    options=["Random Forest Regressor (Utama)", "Linear Regression (Baseline)"],
                    horizontal=True,
                )
            else:
                sim_step = 1
                model_choice = "Random Forest Regressor (Utama)"

            # Determine current and projected share price
            current_price = float(stats["last_close"])
            if forecast_res is not None:
                proj_row = forecast_res.future_forecast_df.iloc[sim_step - 1]
                if model_choice.startswith("Random Forest"):
                    projected_price = float(proj_row["Prediksi Random Forest (Rp)"])
                else:
                    projected_price = float(proj_row["Prediksi Linear Regression (Rp)"])
                horizon_label = str(proj_row["Hari Ke-"])
                proj_date_str = pd.to_datetime(proj_row["Date"]).strftime("%Y-%m-%d")
            else:
                projected_price = current_price
                horizon_label = "t0"
                proj_date_str = str(stats["last_date"])

            current_eval = evaluate_portfolio_zakat(
                lots=int(lots),
                share_price=current_price,
                gold_price_per_gram=float(gold_price),
                haul_met=haul_met,
            )
            projected_eval = evaluate_portfolio_zakat(
                lots=int(lots),
                share_price=projected_price,
                gold_price_per_gram=float(gold_price),
                haul_met=haul_met,
            )

            # Calculator tape summary
            st.markdown(
                f"""
                <div class="calc-tape">
                    <strong>🧾 Rincian Rumus Kalkulator ({ticker})</strong><br>
                    • Total Saham  : {current_eval.lots:,} lot × 100 = <strong>{current_eval.total_shares:,} lembar</strong><br>
                    • Harga t₀     : {format_idr(current_price, 2)} / lembar<br>
                    • Harga {horizon_label:<4}   : {format_idr(projected_price, 2)} / lembar<br>
                    • Nisab (85 g) : 85 × {format_idr(float(gold_price))} = <strong>{format_idr(current_eval.nisab_value)}</strong><br>
                    • Kadar Zakat  : <strong>2,5%</strong> (jika mencapai Nisab &amp; Haul)
                </div>
                """,
                unsafe_allow_html=True,
            )

        with calc_right:
            st.markdown('<div class="calc-panel-header">📟 Layar Hasil Kalkulator Zakat</div>', unsafe_allow_html=True)

            if current_eval.is_zakat_obligatory:
                lcd_badge = '<span class="calc-status-pill calc-status-ok">✅ WAJIB ZAKAT (NISAB &amp; HAUL TERPENUHI)</span>'
            elif current_eval.reaches_nisab:
                lcd_badge = '<span class="calc-status-pill calc-status-wait">⏳ MENCAPAI NISAB — MENUNGGU HAUL 1 TAHUN</span>'
            else:
                lcd_badge = '<span class="calc-status-pill calc-status-no">ℹ️ BELUM MENCAPAI NISAB 85g EMAS</span>'

            st.markdown(
                f"""
                <div class="calc-lcd">
                    <div class="calc-lcd-top">
                        <span>EMITEN: <strong>{ticker}</strong> | {current_eval.total_shares:,} LEMBAR</span>
                        {lcd_badge}
                    </div>
                    <div class="calc-lcd-grid">
                        <div>
                            <div class="calc-lcd-label">Zakat Saat Ini (t₀)</div>
                            <div class="calc-lcd-amount">{format_idr(current_eval.zakat_amount)}</div>
                            <div class="calc-lcd-sub">Portofolio: {format_idr(current_eval.portfolio_value)}</div>
                        </div>
                        <div>
                            <div class="calc-lcd-label">Proyeksi Zakat ({horizon_label})</div>
                            <div class="calc-lcd-amount" style="color: #5eead4;">{format_idr(projected_eval.zakat_amount)}</div>
                            <div class="calc-lcd-sub">Proyeksi ({proj_date_str}): {format_idr(projected_eval.portfolio_value)}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_now, col_proj = st.columns(2)
            with col_now:
                st.metric("Nilai Wajar Portofolio Saat Ini", format_idr(current_eval.portfolio_value))
                st.metric(
                    "Nominal Zakat Saham (2,5%)",
                    format_idr(current_eval.zakat_amount),
                    delta=f"Rasio Nisab: {current_eval.nisab_ratio_pct:.1f}%",
                    delta_color="off",
                )
                if current_eval.is_zakat_obligatory:
                    st.success(f"Status: **{current_eval.status_label}**")
                elif current_eval.reaches_nisab:
                    st.warning(
                        f"Status: **{current_eval.status_label}** — Estimasi jika genap haul: "
                        f"**{format_idr(current_eval.potential_zakat_if_haul)}**"
                    )
                else:
                    st.warning(
                        f"Status: **{current_eval.status_label}** — Kurang **{format_idr(abs(current_eval.nisab_gap))}** "
                        f"untuk mencapai nisab."
                    )

            with col_proj:
                val_diff = projected_eval.portfolio_value - current_eval.portfolio_value
                st.metric(
                    f"Proyeksi Nilai Portofolio ({horizon_label})",
                    format_idr(projected_eval.portfolio_value),
                    delta=f"{format_idr(val_diff)} vs t0 (Est. {format_idr(projected_price, 2)})",
                )
                st.metric(
                    f"Proyeksi Zakat Saham 2,5% ({horizon_label})",
                    format_idr(projected_eval.zakat_amount),
                    delta=f"Rasio Nisab: {projected_eval.nisab_ratio_pct:.1f}%",
                    delta_color="off",
                )
                if projected_eval.is_zakat_obligatory:
                    st.success(f"Status Proyeksi: **{projected_eval.status_label}**")
                elif projected_eval.reaches_nisab:
                    st.warning(
                        f"Status Proyeksi: **{projected_eval.status_label}** — Estimasi jika haul: "
                        f"**{format_idr(projected_eval.potential_zakat_if_haul)}**"
                    )
                else:
                    st.warning(
                        f"Status Proyeksi: **{projected_eval.status_label}** — Kurang **{format_idr(abs(projected_eval.nisab_gap))}** "
                        f"untuk mencapai nisab."
                    )

            st.plotly_chart(
                create_nisab_gauge_chart(current_eval, label="Saat Ini (t0)"),
                width="stretch",
            )

        st.progress(
            min(1.0, max(0.0, current_eval.nisab_ratio_pct / 100.0)),
            text=f"Progres Nisab Saat Ini: {current_eval.nisab_ratio_pct:.1f}% dari 85g Emas ({format_idr(current_eval.nisab_value)})",
        )

        st.plotly_chart(
            create_zakat_comparison_chart(current_eval, projected_eval, horizon_label=horizon_label),
            width="stretch",
        )

        st.markdown(
            """
            <div class="edu-card">
                <strong>⚠️ Catatan Edukasi Syariah &amp; Anti-Gharar (Fatwa DSN-MUI No. 80):</strong><br>
                1. <strong>Bukan Jaminan Keuntungan:</strong> Hasil prediksi harga saham oleh Random Forest maupun Linear Regression merupakan <em>alat bantu analisis kuantitatif</em> berbasis data historis, bukan kepastian harga di masa depan.<br>
                2. <strong>Hindari Gharar &amp; Maysir:</strong> Investor dilarang menjadikan peramalan sebagai dasar spekulasi jangka pendek yang tidak terukur, transaksi semu (<em>najasy</em>), ataupun penjualan barang yang belum dimiliki (<em>short selling / bai' al-ma'dum</em>).<br>
                3. <strong>Kewajiban Zakat Investasi:</strong> Perhitungan zakat 2,5% atas nilai wajar portofolio (apabila telah mencapai nisab 85 gram emas dan haul 1 tahun) merupakan simulasi edukatif untuk membantu muzakki dan amil zakat mencatat kewajiban zakat secara transparan dan amanah.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # TAB 4: Methodology & Shariah Governance Guide
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Arsitektur Metodologi & Tata Kelola Syariah")
        st.markdown(
            f"""
            ### 1. Sumber Data & Indikator Teknikal
            - Data historis harian (`Open`, `High`, `Low`, `Close`, `Volume`) diambil untuk periode **5 tahun terakhir** dari Yahoo Finance (`yfinance`) untuk emiten syariah konstituen **Jakarta Islamic Index (JII)**, dengan cadangan unggah CSV manual dan dataset lokal workspace.
            - Fitur turunan yang dihitung otomatis:
              - **MA20 & MA50**: Rata-rata bergerak harga penutupan 20 hari dan 50 hari bursa untuk membaca tren jangka pendek dan menengah.
              - **Daily Return (%)**: Persentase imbal hasil harian, $\\frac{{Close_t - Close_{{t-1}}}}{{Close_{{t-1}}}} \\times 100\\%$.
              - **Volatilitas**: Simpangan baku *daily return* harian dan tahunan ($\\sigma_{{harian}} \\times \\sqrt{{252}}$).

            ### 2. Pemodelan Time-Series Bebas Data Leakage
            - Data diurutkan secara **kronologis** dan dibagi **80% data latih** serta **20% data uji** *tanpa pengacakan (no shuffling)* sehingga model tidak pernah melihat informasi masa depan saat pelatihan.
            - **Model Utama — Random Forest Regressor**: Memodelkan *next-day return* menggunakan fitur teknikal kausal (`Return_1d..10d`, rasio harga terhadap `MA5`/`MA20`/`MA50`, `Volatility_20d`, `RSI_14`) lalu merekonstruksi estimasi harga dalam Rupiah agar mampu beradaptasi saat harga menembus rekor tertinggi baru.
            - **Model Pembanding (Baseline)**:
              - *Linear Regression*: Regresi linier multivariat pada fitur harga lag dan Moving Average.
              - *Naive Forecast*: Model baseline random walk ($\\hat{{y}}_{{t+1}} = Close_t$).
            - **Metrik Evaluasi**: `RMSE (Rp)`, `MAE (Rp)`, `MAPE (%)`, dan `R² Score` dihitung pada 20% data uji out-of-sample.

            ### 3. Simulasi Zakat Saham (Fatwa DSN-MUI No. 80 & Kaidah Zakat Investasi)
            - **1 Lot BEI** = {SHARES_PER_LOT} lembar saham.
            - **Nilai Wajar Portofolio** = $\\text{{Jumlah Lot}} \\times 100 \\times \\text{{Harga Penutupan}}$.
            - **Nisab** = ${int(NISAB_GOLD_GRAMS)}\\text{{ gram emas}} \\times \\text{{Harga Emas per Gram}}$.
            - **Haul** = Masa kepemilikan minimal 1 tahun penuh (354/365 hari).
            - **Kadar Zakat** = **2,5%** dari total nilai wajar portofolio apabila mencapai **Nisab** dan **Haul**.
            """
        )


if __name__ == "__main__":
    main()

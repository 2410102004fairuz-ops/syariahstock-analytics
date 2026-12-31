# SyariahStock Analytics

**Prediksi Harga Saham Jakarta Islamic Index (JII) dan Simulasi Zakat Portofolio**

Aplikasi web analitik interaktif berbasis Python dan Streamlit untuk **investor ritel muslim**, **manajer portofolio syariah**, dan **amil/lembaga zakat**.

## Fitur Utama

1. **Pemilihan Saham JII & Pengambilan Data (5 Tahun Terakhir)**
   - Mengambil data historis harian (`Open`, `High`, `Low`, `Close`, `Volume`) dari Yahoo Finance (`yfinance`) untuk emiten JII (`TLKM.JK`, `ANTM.JK`, `ICBP.JK`, `BRIS.JK`, `^JKII`, dll.).
   - Mendukung mode dataset lokal offline dan fitur **upload CSV cadangan** (format standar maupun pemisah `;`).
   - Menghitung otomatis indikator **MA20**, **MA50**, dan **Daily Return (%)**.

2. **Visualisasi Historis & Teknikal (Plotly)**
   - Grafik interaktif **Candlestick / Line** lengkap dengan garis **MA20**, **MA50**, dan subplot **Volume**.
   - Ringkasan statistik pasar: harga penutupan terakhir, return harian, dan volatilitas.

3. **Prediksi Harga Saham (`t+1` hingga `t+30`)**
   - Validasi **time-series split kronologis (80% train, 20% test, tanpa shuffling)** agar bebas *data leakage*.
   - **Model Utama:** `RandomForestRegressor` (memodelkan return harian kausal dan merekonstruksi harga penutupan).
   - **Model Pembanding (Baseline):** `LinearRegression` dan `Naive Forecast` ($\\hat{y}_{t+1} = Close_t$).
   - Perbandingan metrik **RMSE (Rp)**, **MAE (Rp)**, **MAPE (%)**, dan **R² Score**, grafik aktual vs prediksi pada data uji, serta proyeksi 1–30 hari bursa ke depan.

4. **Kalkulator & Simulasi Zakat Saham (Fatwa DSN-MUI No. 80)**
   - Input jumlah lot saham (`1 lot = 100 lembar`), harga emas per gram (`Nisab = 85 gram emas`), dan status **Haul (1 tahun)**.
   - Menghitung nilai wajar portofolio saat ini dan proyeksi nilai portofolio dari model prediksi, beserta status wajib zakat dan nominal zakat saham **2,5%** dalam Rupiah.
   - Dilengkapi catatan edukasi **anti-gharar / anti-spekulasi**.

## Cara Menjalankan Aplikasi

```powershell
.\.venv\Scripts\activate
streamlit run app.py
```

Atau jalankan pengujian otomatis:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

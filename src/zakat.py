"""Shariah portfolio zakat calculation module (Fatwa DSN-MUI No. 80 & 85g gold nisab)."""

from __future__ import annotations

from dataclasses import dataclass

SHARES_PER_LOT: int = 100
NISAB_GOLD_GRAMS: float = 85.0
ZAKAT_RATE: float = 0.025


@dataclass
class ZakatEvaluation:
    """Result of evaluating shariah stock portfolio value and zakat obligation."""

    lots: int
    total_shares: int
    share_price: float
    gold_price_per_gram: float
    nisab_value: float
    portfolio_value: float
    reaches_nisab: bool
    haul_met: bool
    is_zakat_obligatory: bool
    zakat_amount: float
    potential_zakat_if_haul: float
    nisab_gap: float
    nisab_ratio_pct: float
    status_label: str


def format_idr(amount: float, decimals: int = 0) -> str:
    """Format a numeric Rupiah value with Indonesian-friendly prefix."""
    sign = "-" if amount < 0 else ""
    abs_val = abs(float(amount))
    formatted = f"{abs_val:,.{decimals}f}"
    # Convert standard US separators to Indonesian dot/comma style
    if decimals > 0:
        int_part, frac_part = formatted.split(".")
        int_part = int_part.replace(",", ".")
        formatted = f"{int_part},{frac_part}"
    else:
        formatted = formatted.replace(",", ".")
    return f"{sign}Rp {formatted}"


def evaluate_portfolio_zakat(
    lots: int,
    share_price: float,
    gold_price_per_gram: float,
    haul_met: bool,
) -> ZakatEvaluation:
    """Evaluate portfolio fair value, nisab threshold (85g gold), haul, and 2.5% zakat."""
    if lots < 0:
        raise ValueError("Jumlah lot tidak boleh negatif.")
    if share_price < 0:
        raise ValueError("Harga saham tidak boleh negatif.")
    if gold_price_per_gram <= 0:
        raise ValueError("Harga emas per gram harus lebih besar dari nol.")

    total_shares = int(lots) * SHARES_PER_LOT
    portfolio_value = float(total_shares) * float(share_price)
    nisab_value = NISAB_GOLD_GRAMS * float(gold_price_per_gram)

    reaches_nisab = portfolio_value >= nisab_value
    is_zakat_obligatory = reaches_nisab and bool(haul_met)
    potential_zakat_if_haul = portfolio_value * ZAKAT_RATE if reaches_nisab else 0.0
    zakat_amount = potential_zakat_if_haul if is_zakat_obligatory else 0.0
    nisab_gap = portfolio_value - nisab_value
    nisab_ratio_pct = (portfolio_value / nisab_value) * 100.0 if nisab_value > 0 else 0.0

    if is_zakat_obligatory:
        status_label = "Wajib Zakat (Mencapai Nisab & Haul)"
    elif reaches_nisab and not haul_met:
        status_label = "Mencapai Nisab (Belum Wajib Zakat — Menunggu Haul 1 Tahun)"
    else:
        status_label = "Belum Mencapai Nisab"

    return ZakatEvaluation(
        lots=int(lots),
        total_shares=total_shares,
        share_price=float(share_price),
        gold_price_per_gram=float(gold_price_per_gram),
        nisab_value=nisab_value,
        portfolio_value=portfolio_value,
        reaches_nisab=reaches_nisab,
        haul_met=bool(haul_met),
        is_zakat_obligatory=is_zakat_obligatory,
        zakat_amount=zakat_amount,
        potential_zakat_if_haul=potential_zakat_if_haul,
        nisab_gap=nisab_gap,
        nisab_ratio_pct=nisab_ratio_pct,
        status_label=status_label,
    )

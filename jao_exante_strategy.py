#!/usr/bin/env python3
"""
=============================================================================
 EX-ANTE TRANSMISSION RIGHTS STRATEGY
 A no-look-ahead backtest: buy capacity only when a signal known BEFORE the
 auction predicts the right is underpriced.
=============================================================================

The problem with jao_comparison.py's "buy everything" backtest: it compares
the auction price to the value realized *in the same period* - information
that did not exist yet when the auction cleared. This module fixes that.

Signal (deliberately simple and legitimate):
    At the time of the auction for month M in year Y, the realized value of
    month M in year Y-1 is already fully known (that month is over). Use it
    as the predictor of month M's value in year Y.

Decision rule:
    BUY  if  signal (prior-year same-month realized value) - clearing_price
             > MARGIN_EUR_MWH
    SKIP otherwise.

This requires TWO years of history: one full year to compute the signal,
one full year to trade on it. Set ANALYSIS_START = two years before
ANALYSIS_END in cross_border_power_analysis.py and jao_api_fetch.py before
running this (both already updated).

Outputs (./output/): exante_strategy.png, exante_strategy.csv,
exante_report.md
=============================================================================
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cross_border_power_analysis import load_prices, OUTPUT_DIR
from jao_comparison import BORDER, DIRECTION_LABEL, load_jao_auctions, \
    realized_option_value

MARGIN_EUR_MWH = 0.0   # required edge over the auction price to trigger a buy
                       # raise this (e.g. 5.0) for a more conservative strategy


# ----------------------------------------------------------------------------
# 1. BUILD THE NO-LOOK-AHEAD SIGNAL
# ----------------------------------------------------------------------------
def build_signal(cmp: pd.DataFrame) -> pd.DataFrame:
    """
    For each auction month, attach the realized value of the SAME calendar
    month one year earlier - the only information legitimately available at
    auction time under our simple seasonal-persistence signal.
    """
    out = cmp.copy()
    out["period_start"] = pd.to_datetime(out["period_start"])
    out["ym"] = out["period_start"].dt.to_period("M")
    lookup = out.set_index("ym")["realized_value_eur_mwh"]

    signal, has_signal = [], []
    for ym in out["ym"]:
        prior = ym - 12
        if prior in lookup.index:
            signal.append(lookup.loc[prior])
            has_signal.append(True)
        else:
            signal.append(np.nan)
            has_signal.append(False)
    out["signal_prior_year_value"] = signal
    out["has_signal"] = has_signal
    out["edge_eur_mwh"] = out["signal_prior_year_value"] - out["clearing_price_eur_mwh"]
    out["buy"] = out["has_signal"] & (out["edge_eur_mwh"] > MARGIN_EUR_MWH)
    return out


# ----------------------------------------------------------------------------
# 2. BACKTEST
# ----------------------------------------------------------------------------
def backtest(signal_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Restrict to the tradeable window (has_signal==True) for a fair,
    apples-to-apples comparison of strategy vs always-buy vs never-buy."""
    tradeable = signal_df[signal_df["has_signal"]].copy()
    tradeable = tradeable.sort_values("period_start").reset_index(drop=True)

    tradeable["strategy_pnl"] = np.where(tradeable["buy"],
                                        tradeable["pnl_eur_per_mw"], 0.0)
    tradeable["strategy_cum"] = tradeable["strategy_pnl"].cumsum()
    tradeable["buyall_cum"] = tradeable["pnl_eur_per_mw"].cumsum()

    n_bought = int(tradeable["buy"].sum())
    n_total = len(tradeable)
    hit_rate_strategy = (tradeable.loc[tradeable["buy"], "pnl_eur_per_mw"] > 0).mean() \
        if n_bought else np.nan
    hit_rate_buyall = (tradeable["pnl_eur_per_mw"] > 0).mean()

    summary = {
        "n_tradeable_months": n_total,
        "n_bought": n_bought,
        "strategy_total_pnl": tradeable["strategy_pnl"].sum(),
        "buyall_total_pnl": tradeable["pnl_eur_per_mw"].sum(),
        "strategy_hit_rate_pct": 100 * hit_rate_strategy if n_bought else 0.0,
        "buyall_hit_rate_pct": 100 * hit_rate_buyall,
        "margin_used": MARGIN_EUR_MWH,
    }
    return tradeable, summary


def margin_sweep(signal_df: pd.DataFrame,
                 margins=(0, 2, 5, 10, 15)) -> pd.DataFrame:
    """Sensitivity of the rule to the required-edge threshold."""
    tradeable = signal_df[signal_df["has_signal"]].copy()
    rows = []
    for m in margins:
        buy = tradeable["edge_eur_mwh"] > m
        pnl = tradeable.loc[buy, "pnl_eur_per_mw"]
        rows.append({
            "margin_eur_mwh": m,
            "n_bought": int(buy.sum()),
            "total_pnl_eur_per_mw": pnl.sum(),
            "hit_rate_pct": 100 * (pnl > 0).mean() if buy.any() else np.nan,
            "avg_pnl_per_trade": pnl.mean() if buy.any() else np.nan,
        })
    return pd.DataFrame(rows)


def fig_margin_sweep(sweep: pd.DataFrame, baseline_pnl: float, path: Path):
    fig, ax1 = plt.subplots(figsize=(7.5, 4.4))
    fig.suptitle("Sensitivity to the required-edge margin",
                 fontsize=11, fontweight="bold")
    x = sweep["margin_eur_mwh"]
    ax1.bar(x, sweep["total_pnl_eur_per_mw"] / 1000, width=1.2,
            color="#1a7f5a", label="Strategy P&L")
    ax1.axhline(baseline_pnl / 1000, color="#7f8c8d", ls="--",
                label="Buy-everything baseline")
    ax1.axhline(0, color="black", lw=0.6)
    ax1.set_xlabel("Required edge: signal - price (EUR/MW/h)")
    ax1.set_ylabel("Total P&L (kEUR per MW)")
    ax2 = ax1.twinx()
    ax2.plot(x, sweep["n_bought"], "o-", color="#2456a6", lw=1.5)
    ax2.set_ylabel("Months bought", color="#2456a6")
    ax2.tick_params(axis="y", labelcolor="#2456a6")
    ax2.grid(False)
    ax1.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3. CHART
# ----------------------------------------------------------------------------
def fig_strategy(tradeable: pd.DataFrame, summary: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle(f"Ex-ante transmission rights strategy - {DIRECTION_LABEL}\n"
                 f"(signal: prior-year same-month realized value, "
                 f"margin={MARGIN_EUR_MWH:.1f} EUR/MW/h)",
                 fontsize=11, fontweight="bold")
    x = tradeable["period_start"]

    ax = axes[0]
    ax.plot(x, tradeable["clearing_price_eur_mwh"], "o-", color="#2456a6",
            label="Auction price", lw=1.4, ms=4)
    ax.plot(x, tradeable["signal_prior_year_value"], "^--", color="#e67e22",
            label="Signal (prior-year value)", lw=1.4, ms=5)
    ax.plot(x, tradeable["realized_value_eur_mwh"], "s-", color="#1a7f5a",
            label="Actual realized value", lw=1.4, ms=4)
    buys = tradeable[tradeable["buy"]]
    ax.scatter(buys["period_start"], buys["clearing_price_eur_mwh"],
              s=120, facecolors="none", edgecolors="black", linewidths=1.5,
              zorder=5, label="BUY signal")
    ax.set_title("Price, signal & outcome")
    ax.set_ylabel("EUR/MW/h")
    ax.legend(fontsize=7)
    ax.tick_params(axis="x", rotation=45)

    ax = axes[1]
    colors = ["#1a7f5a" if b else "#bdc3c7" for b in tradeable["buy"]]
    ax.bar(x, tradeable["pnl_eur_per_mw"] / 1000, width=20, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("P&L per month (green = bought, grey = skipped)")
    ax.set_ylabel("kEUR per MW")
    ax.tick_params(axis="x", rotation=45)

    ax = axes[2]
    ax.plot(x, tradeable["strategy_cum"] / 1000, lw=2, color="#1a7f5a",
            label=f"Strategy ({summary['n_bought']}/"
                  f"{summary['n_tradeable_months']} bought)")
    ax.plot(x, tradeable["buyall_cum"] / 1000, lw=2, color="#7f8c8d",
            ls="--", label="Buy-everything baseline")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("Cumulative P&L: strategy vs baseline")
    ax.set_ylabel("kEUR per MW")
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. REPORT
# ----------------------------------------------------------------------------
def write_report(tradeable: pd.DataFrame, summary: dict, path: Path):
    detail_cols = ["period_start", "clearing_price_eur_mwh",
                  "signal_prior_year_value", "realized_value_eur_mwh",
                  "edge_eur_mwh", "buy", "pnl_eur_per_mw"]
    detail = tradeable[detail_cols].copy()
    num_cols = detail.select_dtypes(include="number").columns
    detail[num_cols] = detail[num_cols].round(2)
    lines = [
        f"# Ex-ante transmission rights strategy - {DIRECTION_LABEL}",
        "",
        "## Method",
        "",
        "- **Signal:** at auction time for month M/year Y, use the already-"
        "realized value of month M/year Y-1 (fully known, no look-ahead).",
        f"- **Rule:** BUY if signal - auction price > {MARGIN_EUR_MWH:.1f} "
        "EUR/MW/h, else SKIP.",
        f"- **Tradeable window:** {summary['n_tradeable_months']} months "
        "(the second year of the sample, once a full prior year exists).",
        "",
        "## Results",
        "",
        f"- Bought {summary['n_bought']} of {summary['n_tradeable_months']} "
        f"tradeable months.",
        f"- Strategy total P&L: {summary['strategy_total_pnl']:+,.0f} "
        f"EUR/MW  (hit rate on bought months: "
        f"{summary['strategy_hit_rate_pct']:.0f}%)",
        f"- Buy-everything baseline P&L (same window): "
        f"{summary['buyall_total_pnl']:+,.0f} EUR/MW  (hit rate: "
        f"{summary['buyall_hit_rate_pct']:.0f}%)",
        "",
        "## Detail",
        "",
        detail.to_markdown(index=False),
        "",
        "## Caveats",
        "",
        "- The signal is deliberately the simplest legitimate one (seasonal "
        "persistence). It is a baseline to beat, not a finished trading "
        "model - a regression on fundamentals (gas, French nuclear "
        "availability, solar) would be the natural next iteration.",
        "- Only one margin threshold is shown; a sensitivity sweep over "
        "MARGIN_EUR_MWH would show the precision/recall trade-off of the "
        "rule.",
        "- Sample size is small (12 tradeable months) - encouraging results "
        "here are illustrative, not statistically conclusive.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    prices, price_src = load_prices()
    auctions, jao_src = load_jao_auctions(prices.index)
    cmp = realized_option_value(prices, auctions)

    print(f"[exante] Spread data: {price_src}")
    print(f"[exante] Auction data: {jao_src}")
    print(f"[exante] {len(cmp)} settled auction months loaded.\n")

    signal_df = build_signal(cmp)
    tradeable, summary = backtest(signal_df)

    if tradeable.empty:
        print("[exante] No tradeable months found - you need at least 13 "
              "months of settled auctions (12 to build the signal + 1 to "
              "trade on). Extend ANALYSIS_START and re-run the data "
              "pipeline and jao_api_fetch.py --build-csv first.")
        return

    console_cols = ["period_start", "clearing_price_eur_mwh",
                    "signal_prior_year_value", "realized_value_eur_mwh",
                    "buy", "pnl_eur_per_mw"]
    console_df = tradeable[console_cols].copy()
    num_cols = console_df.select_dtypes(include="number").columns
    console_df[num_cols] = console_df[num_cols].round(2)
    print(console_df.to_string(index=False))
    print(f"\n[exante] Summary: {summary}")

    fig_strategy(tradeable, summary, OUTPUT_DIR / "exante_strategy.png")
    tradeable.to_csv(OUTPUT_DIR / "exante_strategy.csv", index=False)
    write_report(tradeable, summary, OUTPUT_DIR / "exante_report.md")

    sweep = margin_sweep(signal_df)
    print("\n[exante] Margin sensitivity sweep:")
    print(sweep.round(2).to_string(index=False))
    fig_margin_sweep(sweep, summary["buyall_total_pnl"],
                     OUTPUT_DIR / "exante_margin_sweep.png")
    sweep.to_csv(OUTPUT_DIR / "exante_margin_sweep.csv", index=False)
    print(f"\n[done] Outputs written to ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()

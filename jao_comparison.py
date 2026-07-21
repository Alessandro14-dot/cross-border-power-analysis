#!/usr/bin/env python3
"""
=============================================================================
 JAO AUCTION COMPARISON MODULE
 Realized transmission-right value vs long-term auction clearing prices
=============================================================================

The trading question this module answers:
    "Were transmission rights on this border cheap or expensive at auction?"

Method:
    1. Take hourly day-ahead prices from the main pipeline
       (cross_border_power_analysis.py): real ENTSO-E data if the token is
       set, otherwise the calibrated simulation.
    2. Compute the *realized* value of 1 MW of capacity for each auction
       product period: E[max(spread, 0)] averaged over the hours of the
       period, in EUR/MW/h (PTR/FTR-option payoff).
    3. Compare with the *auction clearing price* paid at JAO for the same
       product (EUR/MW/h).
    4. Risk premium = realized value - auction price.
       Positive  -> buying the right ex-ante would have been profitable.
       Negative  -> the market overpaid relative to realization.

JAO data:
    Long-term auction results (yearly / monthly products) are public on
    https://www.jao.eu -> Auctions -> select border (e.g. IT-FR) -> download.
    Save them as a CSV with the columns below and point JAO_CSV to it:

        product,period_start,period_end,direction,clearing_price_eur_mwh,offered_mw,requested_mw
        monthly,2025-07-01,2025-07-31,FR->IT_NORD,11.50,500,1450

    - clearing_price_eur_mwh : marginal price in EUR/MW per hour
    - offered_mw / requested_mw : optional, used for the demand-cover ratio

    If the CSV is missing, the module generates ILLUSTRATIVE sample auction
    data (clearly labelled) so the pipeline runs end-to-end immediately.

Run:  python jao_comparison.py          (after the main script works)
Outputs (./output/): jao_comparison.png, jao_comparison.csv, jao_report.md
=============================================================================
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cross_border_power_analysis import load_prices, OUTPUT_DIR

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
BORDER = ("IT_NORD", "FR")          # spread = P(IT_NORD) - P(FR)
DIRECTION_LABEL = "FR->IT_NORD"     # direction of the right being valued
JAO_CSV = Path("jao_auction_results.csv")   # your downloaded JAO data


# ----------------------------------------------------------------------------
# 1. AUCTION DATA
# ----------------------------------------------------------------------------
def load_jao_auctions(index: pd.DatetimeIndex) -> tuple[pd.DataFrame, str]:
    """Load JAO auction results from CSV, or build labelled sample data."""
    if JAO_CSV.exists():
        df = pd.read_csv(JAO_CSV, parse_dates=["period_start", "period_end"])
        df = df[df["direction"] == DIRECTION_LABEL].reset_index(drop=True)
        # Drop auctions with no offered capacity (cancelled / zero-capacity
        # months, e.g. FR->IT March 2025): price 0 with nothing on offer is
        # not a tradeable product and would fake a huge profit.
        if "offered_mw" in df.columns:
            n0 = int((df["offered_mw"].fillna(1) <= 0).sum())
            if n0:
                print(f"[jao] Dropping {n0} zero-capacity auction(s).")
            df = df[df["offered_mw"].fillna(1) > 0].reset_index(drop=True)
        return df, f"JAO auction results from {JAO_CSV} (real data)"

    # ---- Illustrative sample: monthly products covering the price period --
    months = pd.period_range(index.min(), index.max(), freq="M")
    rng = np.random.default_rng(7)
    rows = []
    for m in months:
        start, end = m.start_time, m.end_time.normalize()
        # Stylised: auctions clear below typical realized value (risk premium),
        # higher in winter; purely illustrative numbers.
        winter = 1 + 0.35 * np.cos(2 * np.pi * (start.month - 1) / 12)
        price = max(2.0, 9.0 * winter + rng.normal(0, 1.2))
        offered = 500
        rows.append({"product": "monthly", "period_start": start,
                     "period_end": end, "direction": DIRECTION_LABEL,
                     "clearing_price_eur_mwh": round(price, 2),
                     "offered_mw": offered,
                     "requested_mw": int(offered * rng.uniform(1.5, 4.0))})
    df = pd.DataFrame(rows)
    return df, "ILLUSTRATIVE sample auction data (replace with real JAO CSV)"


# ----------------------------------------------------------------------------
# 2. REALIZED VALUE PER AUCTION PRODUCT
# ----------------------------------------------------------------------------
def realized_option_value(prices: pd.DataFrame,
                          auctions: pd.DataFrame) -> pd.DataFrame:
    """For each auction product, compute realized E[max(spread,0)] EUR/MW/h."""
    a, b = BORDER
    spread = prices[a] - prices[b]
    payoff = np.maximum(spread, 0)

    out = auctions.copy()
    realized, hours = [], []
    for _, r in out.iterrows():
        mask = (payoff.index >= r["period_start"]) & \
               (payoff.index <= r["period_end"] + pd.Timedelta(hours=23))
        realized.append(payoff[mask].mean() if mask.any() else np.nan)
        hours.append(int(mask.sum()))
    out["realized_value_eur_mwh"] = np.round(realized, 2)
    out["hours_covered"] = hours
    out = out.dropna(subset=["realized_value_eur_mwh"]).reset_index(drop=True)

    out["risk_premium_eur_mwh"] = (out["realized_value_eur_mwh"]
                                   - out["clearing_price_eur_mwh"]).round(2)
    out["pnl_eur_per_mw"] = (out["risk_premium_eur_mwh"]
                             * out["hours_covered"]).round(0)
    if {"offered_mw", "requested_mw"}.issubset(out.columns):
        out["cover_ratio"] = (out["requested_mw"] / out["offered_mw"]).round(2)
    return out


# ----------------------------------------------------------------------------
# 3. CHART
# ----------------------------------------------------------------------------
def fig_comparison(cmp: pd.DataFrame, source: str, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    fig.suptitle(f"JAO auction price vs realized value - {DIRECTION_LABEL}\n"
                 f"({source})", fontsize=11, fontweight="bold")
    x = cmp["period_start"]

    ax = axes[0]
    ax.plot(x, cmp["clearing_price_eur_mwh"], "o-", color="#2456a6",
            label="Auction clearing price", lw=1.5, ms=4)
    ax.plot(x, cmp["realized_value_eur_mwh"], "s-", color="#1a7f5a",
            label="Realized E[max(spread,0)]", lw=1.5, ms=4)
    ax.set_title("Price paid vs value realized (EUR/MW/h)")
    ax.set_ylabel("EUR/MW/h")
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=45)

    ax = axes[1]
    colors = ["#1a7f5a" if v >= 0 else "#c0392b"
              for v in cmp["risk_premium_eur_mwh"]]
    ax.bar(x, cmp["risk_premium_eur_mwh"], width=20, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Ex-post risk premium (realized - paid)")
    ax.set_ylabel("EUR/MW/h")
    ax.tick_params(axis="x", rotation=45)

    ax = axes[2]
    ax.bar(x, cmp["pnl_eur_per_mw"] / 1000, width=20, color="#8e44ad")
    ax.axhline(0, color="black", lw=0.8)
    total = cmp["pnl_eur_per_mw"].sum() / 1000
    ax.set_title(f"P&L of buying every product: total {total:,.0f} kEUR/MW")
    ax.set_ylabel("kEUR per MW")
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. REPORT
# ----------------------------------------------------------------------------
def write_report(cmp: pd.DataFrame, price_src: str, jao_src: str, path: Path):
    won = (cmp["risk_premium_eur_mwh"] > 0).mean() * 100
    avg_prem = cmp["risk_premium_eur_mwh"].mean()
    total_pnl = cmp["pnl_eur_per_mw"].sum()
    lines = [
        f"# JAO auction comparison - {DIRECTION_LABEL}",
        "",
        f"**Spread data:** {price_src}  ",
        f"**Auction data:** {jao_src}",
        "",
        "## Findings",
        "",
        f"- Buying every product would have been profitable in {won:.0f}% of "
        f"periods, with an average ex-post risk premium of "
        f"{avg_prem:+.2f} EUR/MW/h.",
        f"- Cumulative P&L of a systematic 1 MW buyer: "
        f"{total_pnl:+,.0f} EUR/MW over the sample.",
        "- A positive average premium is the classic result: sellers of "
        "capacity (TSOs) transfer spread risk to buyers, who demand "
        "compensation. The trading edge lies in identifying *which* products "
        "are mispriced, not in buying everything.",
        "",
        "## Detail",
        "",
        cmp.drop(columns=["direction"]).to_markdown(index=False),
        "",
        "## Caveats",
        "",
        "- Realized value uses the option-style payoff E[max(spread,0)]; a "
        "PTR with UIOSI approximates this well, an FTR-obligation does not.",
        "- No curtailment/compensation rules modelled; real JAO products "
        "carry fine print that affects payoff.",
        "- With simulated spreads or sample auction data, numbers are "
        "methodological placeholders - swap in real data before quoting them.",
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

    print(f"\n[jao] Auction data: {jao_src}")
    print(f"[jao] {len(cmp)} products matched against price data.\n")
    cols = ["product", "period_start", "clearing_price_eur_mwh",
            "realized_value_eur_mwh", "risk_premium_eur_mwh",
            "pnl_eur_per_mw"]
    print(cmp[cols].to_string(index=False))

    fig_comparison(cmp, jao_src, OUTPUT_DIR / "jao_comparison.png")
    cmp.to_csv(OUTPUT_DIR / "jao_comparison.csv", index=False)
    write_report(cmp, price_src, jao_src, OUTPUT_DIR / "jao_report.md")
    print(f"\n[done] Outputs written to ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()

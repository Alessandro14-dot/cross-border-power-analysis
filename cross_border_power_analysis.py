#!/usr/bin/env python3
"""
=============================================================================
 CROSS-BORDER EUROPEAN POWER MARKET ANALYSIS
 Day-Ahead Price Spreads, Market Coupling Efficiency & Interconnector Value
=============================================================================

Bidding zones analysed : IT-North, France, Germany-Luxembourg, Switzerland
Focus borders          : IT_NORD <-> FR, IT_NORD <-> CH, FR <-> DE_LU

What this script produces (in ./output/):
  1. zone_price_overview.png      - price levels, distributions, correlations
  2. spread_analysis.png          - spread dynamics, duration curves
  3. coupling_heatmaps.png        - hour x month spread heatmaps per border
  4. interconnector_value.png     - FTR valuation & congestion rent + backtest
  5. summary_statistics.csv       - full stats table per zone and border
  6. report.md                    - auto-generated executive summary

Data source:
  - If an ENTSO-E Transparency API token is available (env var ENTSOE_API_KEY
    and package `entsoe-py` installed), real day-ahead prices are downloaded.
  - Otherwise the script generates a *realistic simulation* of hourly
    day-ahead prices (calibrated on typical 2024/2025 European market
    behaviour: gas-driven common factor, solar cannibalisation, winter
    spikes, negative-price events). Output is clearly labelled as simulated.

Dependencies: pandas, numpy, matplotlib  (optional: entsoe-py)
Run:          python cross_border_power_analysis.py
Author:       Power Trading Analyst portfolio project
=============================================================================
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
ZONES = ["IT_NORD", "FR", "DE_LU", "CH"]

# Borders analysed as (from_zone, to_zone). Spread = P(from) - P(to):
# a positive spread means importing INTO `from_zone` is profitable.
BORDERS = [("IT_NORD", "FR"), ("IT_NORD", "CH"), ("FR", "DE_LU")]

# Indicative NTC (Net Transfer Capacity) per border, MW - for congestion rent
NTC_MW = {("IT_NORD", "FR"): 3150, ("IT_NORD", "CH"): 4240, ("FR", "DE_LU"): 3000}

# Convergence threshold: hours with |spread| below this are "coupled"
CONVERGENCE_EUR = 1.0

ANALYSIS_START = "2024-07-01"
ANALYSIS_END = "2026-06-30"

OUTPUT_DIR = Path("output")

# ENTSO-E area codes for entsoe-py
ENTSOE_CODES = {"IT_NORD": "IT_NORD", "FR": "FR", "DE_LU": "DE_LU", "CH": "CH"}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 9,
})

ZONE_COLORS = {"IT_NORD": "#1a7f5a", "FR": "#2456a6", "DE_LU": "#c0392b", "CH": "#8e44ad"}


# ----------------------------------------------------------------------------
# 1. DATA LAYER
# ----------------------------------------------------------------------------
def fetch_entsoe_prices() -> pd.DataFrame | None:
    """Try to download real day-ahead prices from ENTSO-E Transparency."""
    token = os.environ.get("ENTSOE_API_KEY")
    if not token:
        return None
    try:
        from entsoe import EntsoePandasClient  # type: ignore
    except ImportError:
        print("[data] ENTSOE_API_KEY set but `entsoe-py` not installed "
              "(pip install entsoe-py). Falling back to simulation.")
        return None

    client = EntsoePandasClient(api_key=token)
    start = pd.Timestamp(ANALYSIS_START, tz="Europe/Rome")
    end = pd.Timestamp(ANALYSIS_END, tz="Europe/Rome")
    frames = {}
    for zone, code in ENTSOE_CODES.items():
        print(f"[data] Downloading day-ahead prices for {zone} ...")
        series = client.query_day_ahead_prices(code, start=start, end=end)
        # ENTSO-E may return 15-min granularity after MTU change: resample
        frames[zone] = series.resample("h").mean()
    df = pd.DataFrame(frames).dropna()
    df.index = df.index.tz_convert("Europe/Rome").tz_localize(None)
    print(f"[data] Downloaded {len(df):,} hourly observations from ENTSO-E.")
    return df


def simulate_prices(seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic hourly day-ahead prices for the four zones.

    Model structure (kept transparent on purpose - it's a talking point):
      price = gas-driven common level (mean-reverting, seasonal)
            + zone-specific hourly shape (morning/evening ramps)
            - solar cannibalisation (midday, stronger in IT/DE in summer)
            + idiosyncratic noise and occasional scarcity spikes
    Calibrated on stylised facts of 2024/2025: IT_NORD structurally at a
    premium, DE_LU with frequent negative prices, CH tracking FR/DE mix.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(ANALYSIS_START, ANALYSIS_END, freq="h", inclusive="left")
    n = len(idx)
    hours = idx.hour.values
    doy = idx.dayofyear.values
    weekend = np.asarray(idx.dayofweek >= 5, dtype=float)

    # --- Common gas/level factor: mean-reverting around a seasonal mean ---
    seasonal = 85 + 25 * np.cos(2 * np.pi * (doy - 15) / 365)      # winter high
    level = np.empty(n)
    level[0] = seasonal[0]
    shock = rng.normal(0, 2.2, n)
    for t in range(1, n):
        level[t] = level[t - 1] + 0.03 * (seasonal[t] - level[t - 1]) + shock[t]

    # --- Hourly shape: double peak (08-10h, 18-21h), night trough ----------
    shape = (14 * np.exp(-0.5 * ((hours - 8.5) / 2.0) ** 2)
             + 20 * np.exp(-0.5 * ((hours - 19.5) / 2.2) ** 2)
             - 12 * np.exp(-0.5 * ((hours - 3.5) / 2.5) ** 2))
    shape = shape * (1 - 0.35 * weekend)

    # --- Solar cannibalisation: midday dip scaling with season -------------
    solar_season = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 172) / 365)  # peak Jun
    solar_season = 1 - solar_season                                    # ->1 in Jun
    midday = np.exp(-0.5 * ((hours - 13) / 2.4) ** 2)
    solar_dip = midday * solar_season

    # --- Scarcity spikes (evening, winter-weighted) -------------------------
    winter_w = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 15) / 365)
    spike_prob = 0.004 * winter_w * (shape > 10)
    spikes = (rng.random(n) < spike_prob) * rng.gamma(3, 45, n)

    prices = {}
    # (premium, solar sensitivity, own-noise, spike multiplier)
    params = {
        "IT_NORD": (+18.0, 30.0, 6.0, 1.3),
        "FR":      (+2.0,  18.0, 7.0, 1.1),
        "DE_LU":   (-4.0,  42.0, 8.0, 1.0),
        "CH":      (+7.0,  20.0, 5.0, 1.0),
    }
    for z, (prem, solar_k, noise, spk) in params.items():
        p = (level + shape + prem
             - solar_k * solar_dip
             + rng.normal(0, noise, n)
             + spk * spikes)
        # Correlated idiosyncratic component to keep realistic co-movement
        prices[z] = p

    df = pd.DataFrame(prices, index=idx)
    # DE_LU: allow negative prices on sunny weekend middays
    de_neg = (midday > 0.6) & (weekend + (1 - solar_season) > 1.2)
    df.loc[de_neg, "DE_LU"] -= rng.gamma(2, 25, de_neg.sum())
    # Floor everything except DE at a soft minimum
    for z in ["IT_NORD", "FR", "CH"]:
        df[z] = df[z].clip(lower=-20)
    df["DE_LU"] = df["DE_LU"].clip(lower=-150)
    print(f"[data] Generated {len(df):,} hourly simulated observations "
          f"({ANALYSIS_START} -> {ANALYSIS_END}).")
    return df


def load_prices() -> tuple[pd.DataFrame, str]:
    df = fetch_entsoe_prices()
    if df is not None and len(df) > 1000:
        return df, "ENTSO-E Transparency Platform (real data)"
    return simulate_prices(), "Simulated data (calibrated on 2024/25 stylised facts)"


# ----------------------------------------------------------------------------
# 2. ANALYTICS
# ----------------------------------------------------------------------------
def zone_statistics(df: pd.DataFrame) -> pd.DataFrame:
    stats = pd.DataFrame({
        "mean": df.mean(),
        "std": df.std(),
        "min": df.min(),
        "p5": df.quantile(0.05),
        "median": df.median(),
        "p95": df.quantile(0.95),
        "max": df.max(),
        "neg_hours": (df < 0).sum(),
        "neg_hours_pct": 100 * (df < 0).mean(),
    }).round(2)
    stats.index.name = "zone"
    return stats


def spread_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in BORDERS:
        s = df[a] - df[b]
        ntc = NTC_MW[(a, b)]
        ftr_ab = np.maximum(s, 0).mean()            # value of 1 MW capacity b->a
        ftr_ba = np.maximum(-s, 0).mean()           # value of 1 MW capacity a->b
        rows.append({
            "border": f"{a} - {b}",
            "mean_spread": s.mean(),
            "std_spread": s.std(),
            "p5": s.quantile(0.05),
            "p95": s.quantile(0.95),
            "hours_positive_pct": 100 * (s > 0).mean(),
            "converged_pct": 100 * (s.abs() < CONVERGENCE_EUR).mean(),
            "FTR_import_EUR/MW/y": ftr_ab * len(s),   # direction b -> a
            "FTR_export_EUR/MW/y": ftr_ba * len(s),   # direction a -> b
            "congestion_rent_MEUR/y": (np.maximum(s, 0).sum() * ntc) / 1e6,
            "NTC_MW": ntc,
        })
    out = pd.DataFrame(rows).set_index("border").round(2)
    return out


def spreads_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({f"{a}-{b}": df[a] - df[b] for a, b in BORDERS})


def backtest_capacity(df: pd.DataFrame, border=("IT_NORD", "FR")) -> pd.Series:
    """
    P&L of holding 1 MW of financial transmission rights (FTR-obligation
    style would be the raw spread; here we value an option-like PTR with
    use-it-or-lose-it -> payoff = max(spread, 0) each hour).
    """
    a, b = border
    payoff = np.maximum(df[a] - df[b], 0)
    return payoff.cumsum()


# ----------------------------------------------------------------------------
# 3. CHARTS
# ----------------------------------------------------------------------------
def fig_zone_overview(df: pd.DataFrame, source: str, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"European Day-Ahead Prices - Zone Overview\n({source})",
                 fontsize=12, fontweight="bold")

    ax = axes[0, 0]
    weekly = df.resample("W").mean()
    for z in ZONES:
        ax.plot(weekly.index, weekly[z], label=z, color=ZONE_COLORS[z], lw=1.4)
    ax.set_title("Weekly average prices")
    ax.set_ylabel("EUR/MWh")
    ax.legend(ncol=2, fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    ax = axes[0, 1]
    ax.boxplot([df[z] for z in ZONES], tick_labels=ZONES, showfliers=False,
               medianprops=dict(color="black"))
    ax.set_title("Price distributions (outliers hidden)")
    ax.set_ylabel("EUR/MWh")

    ax = axes[1, 0]
    hourly = df.groupby(df.index.hour).mean()
    for z in ZONES:
        ax.plot(hourly.index, hourly[z], label=z, color=ZONE_COLORS[z], lw=1.4)
    ax.set_title("Average hourly shape")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("EUR/MWh")
    ax.legend(ncol=2, fontsize=8)

    ax = axes[1, 1]
    corr = df.corr()
    im = ax.imshow(corr, cmap="RdYlGn", vmin=0.5, vmax=1)
    ax.set_xticks(range(len(ZONES)), ZONES)
    ax.set_yticks(range(len(ZONES)), ZONES)
    for i in range(len(ZONES)):
        for j in range(len(ZONES)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=9)
    ax.set_title("Hourly price correlation")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_spreads(sp: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Cross-Border Spread Analysis", fontsize=12, fontweight="bold")

    ax = axes[0, 0]
    for col in sp.columns:
        ax.plot(sp.resample("W").mean(), lw=1.3)
    ax.legend(sp.columns, fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Weekly average spreads")
    ax.set_ylabel("EUR/MWh")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    ax = axes[0, 1]
    for col in sp.columns:
        dur = np.sort(sp[col].values)[::-1]
        ax.plot(np.linspace(0, 100, len(dur)), dur, lw=1.3, label=col)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Spread duration curves")
    ax.set_xlabel("% of hours")
    ax.set_ylabel("EUR/MWh")
    ax.set_ylim(sp.quantile(0.005).min(), sp.quantile(0.995).max())
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for col in sp.columns:
        ax.hist(sp[col].clip(-80, 120), bins=80, alpha=0.5, label=col)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Spread distributions (clipped at [-80, 120])")
    ax.set_xlabel("EUR/MWh")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    conv = {c: 100 * (sp[c].abs() < CONVERGENCE_EUR).mean() for c in sp.columns}
    pos = {c: 100 * (sp[c] > 0).mean() for c in sp.columns}
    x = np.arange(len(sp.columns))
    ax.bar(x - 0.2, list(conv.values()), width=0.4,
           label=f"Converged (|s|<{CONVERGENCE_EUR}EUR)", color="#2ecc71")
    ax.bar(x + 0.2, list(pos.values()), width=0.4,
           label="Hours spread > 0", color="#e67e22")
    ax.set_xticks(x, sp.columns, fontsize=8)
    ax.set_ylabel("% of hours")
    ax.set_title("Market coupling efficiency & spread direction")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_heatmaps(sp: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, len(sp.columns), figsize=(14, 4.4))
    fig.suptitle("Average spread by hour x month (EUR/MWh)",
                 fontsize=12, fontweight="bold")
    for ax, col in zip(np.atleast_1d(axes), sp.columns):
        piv = sp[col].groupby([sp.index.month, sp.index.hour]).mean().unstack(0)
        vmax = np.nanpercentile(np.abs(piv.values), 98)
        im = ax.imshow(piv.values, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, origin="lower")
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("Month")
        ax.set_ylabel("Hour")
        ax.set_xticks(range(piv.shape[1]), piv.columns)
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_interconnector_value(df: pd.DataFrame, spread_stats: pd.DataFrame,
                             path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    fig.suptitle("Interconnector Capacity Valuation", fontsize=12,
                 fontweight="bold")

    ax = axes[0]
    labels, vals_ab, vals_ba = [], [], []
    for (a, b) in BORDERS:
        row = spread_stats.loc[f"{a} - {b}"]
        labels.append(f"{a}\n- {b}")
        vals_ab.append(row["FTR_import_EUR/MW/y"] / 1000)
        vals_ba.append(row["FTR_export_EUR/MW/y"] / 1000)
    x = np.arange(len(labels))
    ax.bar(x - 0.2, vals_ab, 0.4, label="Direction ->A (import into first zone)",
           color="#1a7f5a")
    ax.bar(x + 0.2, vals_ba, 0.4, label="Direction ->B (export)", color="#c0392b")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("kEUR / MW / year")
    ax.set_title("Fair value of 1 MW transmission rights (PTR-style)")
    ax.legend(fontsize=8)

    ax = axes[1]
    pnl = backtest_capacity(df, ("IT_NORD", "FR")) / 1000
    ax.plot(pnl.index, pnl.values, color="#1a7f5a", lw=1.4)
    ax.set_title("Cumulative payoff: 1 MW PTR France -> IT-North")
    ax.set_ylabel("kEUR (cumulative)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. REPORT
# ----------------------------------------------------------------------------
def write_report(zstats: pd.DataFrame, sstats: pd.DataFrame, source: str,
                 n_obs: int, path: Path):
    it_fr = sstats.loc["IT_NORD - FR"]
    lines = [
        "# Cross-Border European Power Market Analysis",
        "",
        f"**Data source:** {source}  ",
        f"**Period:** {ANALYSIS_START} -> {ANALYSIS_END}  ",
        f"**Observations:** {n_obs:,} hourly day-ahead prices, "
        f"zones: {', '.join(ZONES)}",
        "",
        "## Key findings",
        "",
        f"1. **Structural IT-North premium.** The average IT_NORD - FR spread is "
        f"{it_fr['mean_spread']:.1f} EUR/MWh, positive in "
        f"{it_fr['hours_positive_pct']:.0f}% of hours: the Italian northern zone "
        f"remains a structural importer, priced above its neighbours.",
        f"2. **Market coupling efficiency.** Prices converge (|spread| < "
        f"{CONVERGENCE_EUR:.0f} EUR/MWh) in {it_fr['converged_pct']:.0f}% of hours "
        f"on IT-FR - the interconnector is congested most of the time, which is "
        f"what creates value for transmission rights.",
        f"3. **Interconnector value.** A 1 MW PTR France -> IT-North has a fair "
        f"value of ~{it_fr['FTR_import_EUR/MW/y']/1000:.0f} "
        f"kEUR/MW/year; total congestion rent on the border is estimated at "
        f"~{it_fr['congestion_rent_MEUR/y']:.0f} MEUR/year at "
        f"{it_fr['NTC_MW']:.0f} MW NTC.",
        "4. **Solar cannibalisation shows up cross-border.** The hour x month "
        "heatmaps show spreads widening in summer midday hours as German/French "
        "solar depresses prices abroad faster than in Italy, and compressing "
        "in evening peaks when all zones tighten together.",
        "",
        "## Zone statistics (EUR/MWh)",
        "",
        zstats.to_markdown(),
        "",
        "## Border statistics",
        "",
        sstats.to_markdown(),
        "",
        "## Method notes",
        "",
        "- Spread convention: `P(zone A) - P(zone B)`; positive = import into A "
        "profitable.",
        "- PTR valuation: option-style payoff `E[max(spread, 0)]` per hour, "
        "summed over the year (use-it-or-lose-it physical rights).",
        "- Congestion rent: `sum(max(spread,0)) x NTC`, an upper bound assuming "
        "full ATC availability.",
        "- With an ENTSO-E API token (`ENTSOE_API_KEY`) the same pipeline runs "
        "on real data with zero code changes.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    df, source = load_prices()
    sp = spreads_frame(df)

    zstats = zone_statistics(df)
    sstats = spread_statistics(df)

    print("\n=== ZONE STATISTICS (EUR/MWh) ===")
    print(zstats.to_string())
    print("\n=== BORDER STATISTICS ===")
    print(sstats.to_string())

    fig_zone_overview(df, source, OUTPUT_DIR / "zone_price_overview.png")
    fig_spreads(sp, OUTPUT_DIR / "spread_analysis.png")
    fig_heatmaps(sp, OUTPUT_DIR / "coupling_heatmaps.png")
    fig_interconnector_value(df, sstats, OUTPUT_DIR / "interconnector_value.png")

    pd.concat({"zones": zstats, "borders": sstats}, axis=0).to_csv(
        OUTPUT_DIR / "summary_statistics.csv")
    write_report(zstats, sstats, source, len(df), OUTPUT_DIR / "report.md")

    print(f"\n[done] All outputs written to ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()

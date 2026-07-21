# Cross-Border European Power Market Analysis

### Day-ahead spreads, transmission-right valuation \& an ex-ante trading strategy on the France → Italy border

A self-contained Python research project on the economics of cross-border
electricity trading in Europe, built end-to-end on **real market data**:
hourly day-ahead prices from the **ENTSO-E Transparency Platform** and
long-term capacity auction results from the **JAO public API**.

> \*\*Headline result (Jul 2024 – Jun 2026, FR→IT-North border):\*\* monthly
> transmission rights cleared on average within \~1 EUR/MW/h of their realized
> option value — an almost efficient market — but with month-level mispricings
> of up to ±39 EUR/MW/h. A simple no-look-ahead seasonal signal captured part
> of that dispersion: it beat the buy-everything baseline (+10.9k vs +7.4k
> EUR/MW over 12 tradeable months) while avoiding all four of the largest
> monthly losses.

!\[Ex-ante strategy](docs/exante\_strategy.png)

!\[Auction price vs realized value](docs/jao\_comparison.png)

\---

## What the project does

**1. Spread analysis** (`cross\_border\_power\_analysis.py`)
Downloads two years of hourly day-ahead prices for IT-North, France,
Germany-Luxembourg and Switzerland; computes cross-border spreads, market
coupling efficiency (share of price-converged hours), hour×month congestion
heatmaps, and values transmission rights as options on the spread
(`E\[max(spread, 0)]`), plus the total congestion rent per border.

**2. Auction data pipeline** (`jao\_api\_fetch.py`)
Fetches long-term (monthly) capacity auction results — clearing price,
offered and requested MW — from the JAO public API, handling the 31-day
query-window limit, unsettled/cancelled auctions and timezone edge cases.

**3. Ex-post market efficiency test** (`jao\_comparison.py`)
For every monthly product: compares the price paid at auction with the value
subsequently realized, yielding the ex-post risk premium of holding
transmission rights and the P\&L of a systematic buyer.

**4. Ex-ante strategy backtest** (`jao\_exante\_strategy.py`)
A deliberately simple, fully legitimate trading rule with **no look-ahead
bias**: at auction time, use the realized value of the same calendar month
one year earlier as the estimate of fair value; buy only when it exceeds the
auction price by a margin. Includes a margin-sensitivity sweep and an honest
comparison against the buy-everything baseline on the identical window.

## Key findings on real data

* **IT-North trades at a structural premium** (avg spread vs France:
\~62 EUR/MWh, positive in 99% of hours in the last 12 months) — the
FR→IT interconnector is congested almost always (price convergence \~1%).
* **France flipped cheap**: negative prices in >6% of hours, driven by
recovered nuclear availability plus fast solar growth; the FR–DE spread is
now negative in \~83% of hours — a reversal of the historical order.
* **Auctions are calibrated in aggregate** (avg ex-post premium ≈ +1
EUR/MW/h) despite demand exceeding offered capacity by 6–23×.
* **Mispricing comes in waves**: rights sold at a discount through winter
2025/26 (premium up to +30 EUR/MW/h in Feb-26) and at a large premium in
spring 2026 (down to −39 in Jun-26), consistent with the market
extrapolating the previous season.
* **The seasonal signal's edge is loss avoidance**: it skipped Apr/May/Jun-26
(the three worst months, −50k EUR/MW combined) because auction prices had
detached from any historical anchor; its blind spot is year-over-year
regime change (it also skipped the very profitable winter months).

## Repository layout

```
cross\_border\_power\_analysis.py   # data layer (ENTSO-E or simulation) + spread analytics
jao\_api\_fetch.py                 # JAO public API client -> jao\_auction\_results.csv
jao\_comparison.py                # realized value vs auction price (ex-post)
jao\_exante\_strategy.py           # no-look-ahead strategy backtest + margin sweep
requirements.txt
docs/                            # figures used in this README
output/                          # generated charts, CSVs and reports (git-ignored)
```

## How to reproduce

```bash
pip install -r requirements.txt

# 1. ENTSO-E token (free): register at transparency.entsoe.eu, email
#    transparency@entsoe.eu with subject "Restful API access", then generate
#    the token in My Account Settings.
export ENTSOE\_API\_KEY="your-entsoe-token"        # PowerShell: $env:ENTSOE\_API\_KEY="..."

# 2. JAO token (free): request at https://www.jao.eu/get-token
export JAO\_API\_KEY="your-jao-token"

# 3. Run the pipeline
python cross\_border\_power\_analysis.py            # \~2 years of hourly prices, 4 zones
python jao\_api\_fetch.py --build-csv --corridor FR-IT --horizon Monthly
python jao\_comparison.py
python jao\_exante\_strategy.py
```

Without tokens, the price layer falls back to a clearly-labelled realistic
simulation and the auction layer to illustrative sample data, so the whole
pipeline runs out of the box for methodology review.

## Method notes \& honest caveats

* Spread convention: `P(A) − P(B)`; positive = import into A profitable.
* PTR/FTR-option valuation: hourly payoff `max(spread, 0)` (use-it-or-lose-it),
summed over the product period. An FTR-obligation would pay the raw spread.
* Congestion rent `Σ max(spread,0) × NTC` is an **upper bound** (assumes full
NTC availability; part of capacity is sold long-term; spreads are
endogenous to capacity).
* Zero-capacity (cancelled) auctions are excluded — price 0 with nothing on
offer is not a tradeable product.
* 12 tradeable months is a small sample: the strategy result is a
proof-of-method, not a statistically conclusive edge. The natural next
iteration is a fundamentals-based signal (TTF gas, French nuclear
availability, solar output) to capture regime changes the seasonal signal
is blind to.
* No auction fees, collateral costs or curtailment/compensation rules are
modelled.

## Data sources

* [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) — day-ahead
prices (via [`entsoe-py`](https://github.com/EnergieID/entsoe-py))
* [JAO — Joint Allocation Office](https://www.jao.eu) — long-term
transmission-rights auction results (public API)


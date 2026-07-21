#!/usr/bin/env python3
"""
=============================================================================
 JAO API FETCH - Long-term auction results via the public JAO web service
=============================================================================

Two-stage tool:

  STAGE 1 - PROBE (default): discovers the correct corridor code and shows
            the raw JSON structure of one auction, so we can map fields
            correctly. Safe to run with almost no setup.

  STAGE 2 - FETCH: once the corridor and field names are confirmed, fetches
            all auctions in the analysis period (looping in <=31-day
            windows, as required by the API) and writes
            jao_auction_results.csv in the format expected by
            jao_comparison.py.

Setup:
  1. Request an API token at https://www.jao.eu/get-token
     (separate from your ENTSO-E token).
  2. Set it as an environment variable:
        Windows (PowerShell):  $env:JAO_API_KEY = "your-token"
        macOS/Linux:           export JAO_API_KEY="your-token"
  3. Run in probe mode first:
        python jao_api_fetch.py --probe
     Inspect the output, then run:
        python jao_api_fetch.py --corridor IT-FR --horizon Monthly

Docs: https://www.jao.eu/page-api/market-data
=============================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests  # pip install requests

API_BASE = "https://api.jao.eu/OWSMP"
OUTPUT_DIR = Path("output")
ANALYSIS_START = "2024-07-01"
ANALYSIS_END = "2026-06-30"


def _headers() -> dict:
    token = os.environ.get("JAO_API_KEY")
    if not token:
        sys.exit(
            "[error] JAO_API_KEY environment variable not set.\n"
            "        Request a token at https://www.jao.eu/get-token\n"
            "        then: $env:JAO_API_KEY = \"your-token\"  (PowerShell)\n"
            "           or: export JAO_API_KEY=\"your-token\"  (macOS/Linux)"
        )
    return {"AUTH_API_KEY": token}


def _get(endpoint: str, params: dict) -> list | dict:
    url = f"{API_BASE}/{endpoint}"
    r = requests.get(url, headers=_headers(), params=params, timeout=30)
    if r.status_code != 200:
        print(f"[error] HTTP {r.status_code} on {r.url}")
        print(r.text[:500])
        r.raise_for_status()
    return r.json()


def probe(corridor: str | None = None, fromdate: str | None = None,
          todate: str | None = None, horizon: str | None = None):
    """Stage 1: discover corridor codes and inspect raw auction JSON."""
    print("[probe] Fetching available corridors (gethorizons/getcorridors) ...")
    try:
        corridors = _get("getcorridors", {})
        values = [c["value"] if isinstance(c, dict) else c for c in corridors]
        matches = [v for v in values if "IT" in v.upper() and "FR" in v.upper()]
        print(f"[probe] Corridors containing IT and FR: {matches}")
    except Exception as e:
        print(f"[probe] Could not list corridors: {e}")
        matches = []

    print("\n[probe] Fetching horizons ...")
    try:
        horizons = _get("gethorizons", {})
        print(f"[probe] Available horizons: {horizons}")
    except Exception as e:
        print(f"[probe] Could not list horizons: {e}")

    corridor_guess = corridor or (matches[0] if matches else "IT-FR")
    params = {"corridor": corridor_guess}
    if fromdate:
        params["fromdate"] = f"{fromdate}-00:00:00"
    if todate:
        params["todate"] = f"{todate}-23:59:59"
    if horizon:
        params["horizon"] = horizon

    print(f"\n[probe] Trying getauctions with params={params} ...")
    try:
        auctions = _get("getauctions", params)
        print(f"[probe] Got {len(auctions)} auction(s).")
        # Prefer showing a SETTLED auction (non-empty results) if available
        settled = [a for a in auctions if a.get("results")]
        sample = settled[0] if settled else (auctions[0] if auctions else None)
        if sample:
            print(f"\n[probe] Showing {'a SETTLED' if settled else 'an UNSETTLED'} "
                  f"auction record:")
            print(json.dumps(sample, indent=2)[:4000])
        else:
            print("[probe] No auctions found for these parameters.")
    except Exception as e:
        print(f"[probe] getauctions failed: {e}")

    print("\n[probe] NEXT STEP: paste this output back to Claude so field "
          "names can be mapped correctly before running --fetch.")


def daterange_windows(start: str, end: str, days: int = 31):
    d0 = datetime.strptime(start, "%Y-%m-%d")
    d1 = datetime.strptime(end, "%Y-%m-%d")
    cur = d0
    while cur < d1:
        nxt = min(cur + timedelta(days=days - 1), d1)
        yield cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        cur = nxt + timedelta(days=1)


def build_csv(corridor: str, horizon: str = "Monthly"):
    """
    Stage 3: fetch settled auctions for `corridor`/`horizon` covering
    deliveries within [ANALYSIS_START, ANALYSIS_END], and write
    jao_auction_results.csv in the format expected by jao_comparison.py.

    Note: fromdate/todate filter by the auction EXECUTION window (bid gate),
    not the delivery period, and monthly auctions run ~1 month before
    delivery - so we widen the query window accordingly.
    """
    import pandas as pd  # local import, only needed here

    query_start = (datetime.strptime(ANALYSIS_START, "%Y-%m-%d")
                   - timedelta(days=45)).strftime("%Y-%m-%d")
    query_end = ANALYSIS_END

    seen = {}
    for start, end in daterange_windows(query_start, query_end):
        params = {"corridor": corridor, "horizon": horizon,
                  "fromdate": f"{start}-00:00:00",
                  "todate": f"{end}-23:59:59"}
        print(f"[build-csv] {corridor} auctions executed {start} -> {end} ...")
        try:
            batch = _get("getauctions", params)
            for a in batch:
                seen[a["identification"]] = a  # de-dup across windows
            print(f"             got {len(batch)} auction(s)")
        except Exception as e:
            print(f"             [warn] failed: {e}")
        time.sleep(0.3)

    delivery_start = datetime.strptime(ANALYSIS_START, "%Y-%m-%d")
    delivery_end = datetime.strptime(ANALYSIS_END, "%Y-%m-%d")

    direction = f"{corridor.split('-')[0]}->{corridor.split('-')[1]}"
    # Map JAO's short zone codes to the zone names used in the main script
    zone_map = {"IT": "IT_NORD", "FR": "FR", "DE": "DE_LU", "CH": "CH"}
    parts = corridor.split("-")
    direction = "->".join(zone_map.get(p, p) for p in parts)

    rows = []
    skipped_unsettled = 0
    for auc in seen.values():
        if auc.get("cancelled"):
            continue
        mps = datetime.fromisoformat(auc["marketPeriodStart"].replace("Z", "+00:00"))
        mpe = datetime.fromisoformat(auc["marketPeriodStop"].replace("Z", "+00:00"))
        mps_naive = mps.replace(tzinfo=None)
        # Delivery periods start at 22:00/23:00 UTC the day before (CET/CEST
        # offset) - allow a buffer so e.g. "2025-06-30T22:00Z" (= Jul 1
        # local) still counts as within the July analysis window.
        if not (delivery_start - timedelta(hours=6) <= mps_naive
                <= delivery_end + timedelta(hours=6)):
            continue
        results = auc.get("results") or []
        if not results:
            skipped_unsettled += 1
            continue
        for r in results:
            rows.append({
                "product": auc["horizonName"].lower(),
                "period_start": mps.date().isoformat(),
                "period_end": mpe.date().isoformat(),
                "direction": direction,
                "clearing_price_eur_mwh": r.get("auctionPrice"),
                "offered_mw": r.get("offeredCapacity"),
                "requested_mw": r.get("requestedCapacity"),
            })

    df = pd.DataFrame(rows).sort_values("period_start").reset_index(drop=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = Path("jao_auction_results.csv")  # same folder jao_comparison.py reads
    df.to_csv(out_path, index=False)
    print(f"\n[build-csv] {len(df)} settled auction(s) written to {out_path}")
    if skipped_unsettled:
        print(f"[build-csv] {skipped_unsettled} auction(s) in range were not "
              f"yet settled (no results) and were skipped.")
    print(f"[build-csv] Direction label used: '{direction}' - make sure this "
          f"matches DIRECTION_LABEL in jao_comparison.py.")
    print(df.to_string(index=False))
    """Stage 2: full fetch across the analysis period, raw dump to JSON."""
    all_auctions = []
    for start, end in daterange_windows(ANALYSIS_START, ANALYSIS_END):
        params = {"corridor": corridor, "fromdate": f"{start}-00:00:00",
                  "todate": f"{end}-23:59:59"}
        if horizon:
            params["horizon"] = horizon
        print(f"[fetch] {corridor} {start} -> {end} ...")
        try:
            batch = _get("getauctions", params)
            print(f"        got {len(batch)} auction(s)")
            all_auctions.extend(batch)
        except Exception as e:
            print(f"        [warn] failed: {e}")
        time.sleep(0.3)  # be polite to the shared API

    OUTPUT_DIR.mkdir(exist_ok=True)
    raw_path = OUTPUT_DIR / "jao_auctions_raw.json"
    raw_path.write_text(json.dumps(all_auctions, indent=2), encoding="utf-8")
    print(f"\n[fetch] Saved {len(all_auctions)} raw auction records to "
          f"{raw_path}")
    print("[fetch] Inspect this file (or paste a sample back to Claude) to "
          "confirm field names before we build the final CSV mapper for "
          "jao_comparison.py.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true",
                    help="Discover corridor codes and inspect JSON structure")
    ap.add_argument("--fetch", action="store_true",
                    help="Fetch full year of auctions, dump raw JSON")
    ap.add_argument("--build-csv", action="store_true",
                    help="Fetch settled auctions and write jao_auction_results.csv")
    ap.add_argument("--corridor", default=None)
    ap.add_argument("--horizon", default=None)
    ap.add_argument("--fromdate", default=None)
    ap.add_argument("--todate", default=None)
    args = ap.parse_args()

    if args.build_csv:
        build_csv(args.corridor or "FR-IT", args.horizon or "Monthly")
    elif args.fetch:
        fetch(args.corridor or "FR-IT", args.horizon)
    else:
        probe(corridor=args.corridor, fromdate=args.fromdate,
              todate=args.todate, horizon=args.horizon)

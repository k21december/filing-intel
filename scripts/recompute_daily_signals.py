"""Independent pandas recompute of the daily_signals mart from results/dbt/filing_events.csv.

Re-derives the ET date from accepted_ts_utc, the prior-year 20/80% thresholds (linear
interpolation, same as Snowflake PERCENTILE_CONT), the eps stats over non-NULL rows, the dominant
event type (most filings, ties -> smallest event_type) and the signal. Then writes the result in
the export's CSV format and compares text: exit 0 only on an exact match.

  python scripts/recompute_daily_signals.py [--filing-events F] [--daily-signals D]
"""
import argparse
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def recompute(fe: pd.DataFrame) -> pd.DataFrame:
    fe = fe.copy()
    fe["d"] = (pd.to_datetime(fe.accepted_ts_utc).dt.tz_localize("UTC")
               .dt.tz_convert("America/New_York").dt.date)
    fe["yr"] = pd.to_datetime(fe.d).dt.year
    ep = fe.dropna(subset=["eps_up_prob"])
    thr = {y: (y - 1, g.eps_up_prob.quantile(0.2), g.eps_up_prob.quantile(0.8))
           for y, g in ((y, ep[ep.yr == y - 1]) for y in fe.yr.unique()) if len(g)}
    f = fe[fe.ticker.notna()]
    g = f.groupby(["d", "ticker"])
    out = g.agg(n_filings=("accession", "size"), max_eps_up_prob=("eps_up_prob", "max"),
                mean_eps_up_prob=("eps_up_prob", "mean")).reset_index()
    dom = (f.groupby(["d", "ticker", "event_type"]).size().rename("n").reset_index()
           .sort_values(["d", "ticker", "n", "event_type"], ascending=[True, True, False, True])
           .drop_duplicates(["d", "ticker"]))
    out = out.merge(dom[["d", "ticker", "event_type"]], on=["d", "ticker"])
    t = out.d.map(lambda d: thr.get(d.year, (None, None, None)))
    out["threshold_year"] = pd.array([x[0] for x in t], dtype="Int64")
    out["p20"] = [x[1] for x in t]
    out["p80"] = [x[2] for x in t]

    def sig(r):
        if pd.isna(r.mean_eps_up_prob) or pd.isna(r.p20):
            return 0
        return 1 if r.mean_eps_up_prob >= r.p80 else -1 if r.mean_eps_up_prob <= r.p20 else 0

    out["signal"] = out.apply(sig, axis=1)
    out = out.rename(columns={"d": "accepted_date_et", "event_type": "dominant_event_type"})
    cols = ["accepted_date_et", "ticker", "n_filings", "max_eps_up_prob", "mean_eps_up_prob",
            "dominant_event_type", "threshold_year", "p20", "p80", "signal"]
    return out[cols].sort_values(["accepted_date_et", "ticker"]).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filing-events", default=ROOT / "results/dbt/filing_events.csv")
    ap.add_argument("--daily-signals", default=ROOT / "results/dbt/daily_signals.csv")
    a = ap.parse_args()
    fe = pd.read_csv(a.filing_events, dtype={"cik": str, "ticker": str, "event_type": str})
    buf = io.StringIO()
    recompute(fe).to_csv(buf, index=False, float_format="%.6f")
    mine = buf.getvalue().splitlines()
    theirs = Path(a.daily_signals).read_text().splitlines()
    diff = [i for i, (x, y) in enumerate(zip(mine, theirs)) if x != y]
    if len(mine) != len(theirs) or diff:
        print(f"MISMATCH: recompute {len(mine) - 1} rows vs export {len(theirs) - 1}; "
              f"{len(diff)} differing lines")
        for i in diff[:3]:
            print(f"  line {i + 1}\n    recompute: {mine[i]}\n    export:    {theirs[i]}")
        return 1
    print(f"daily_signals recompute matches export exactly: {len(mine) - 1} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())

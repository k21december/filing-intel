"""Export dbt results: target/run_results.json, the two marts as sorted CSVs (floats 6 dp), credits.

  python scripts/export_dbt.py --credits-before 0.04
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.sf_credits import connect, suspend_wh, used_credits  # noqa: E402

OUT = ROOT / "results" / "dbt"
INT_COLS = {"eps_up_decile", "eps_up_label", "test_year", "threshold_year", "n_filings", "signal"}
MARTS = {"filing_events": ["accession"], "daily_signals": ["accepted_date_et", "ticker"]}


def fetch(cur, table):
    import pandas as pd
    cur.execute(f"SELECT * FROM FILING_INTEL.ANALYTICS.{table}")
    df = pd.DataFrame(cur.fetchall(), columns=[c[0].lower() for c in cur.description])
    for c in df.columns:
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, float)).any():
            df[c] = df[c].astype(float)
        if c in INT_COLS:
            df[c] = df[c].astype("Int64")  # NULLs would otherwise turn ints into floats
    return df.sort_values(MARTS[table]).reset_index(drop=True)


def main() -> int:
    before = float(sys.argv[sys.argv.index("--credits-before") + 1])
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "dbt" / "target" / "run_results.json", OUT / "run_results.json")
    with connect() as con, con.cursor() as cur:
        cur.execute("USE WAREHOUSE FI_WH")
        for t in MARTS:
            df = fetch(cur, t)
            df.to_csv(OUT / f"{t}.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d %H:%M:%S")
            print(f"{t}: {len(df)} rows -> {(OUT / f'{t}.csv').relative_to(ROOT)}")
        state = suspend_wh(cur)
    after, quota = used_credits()
    cred = {"credits_before": round(before, 6), "credits_after": round(after, 6),
            "credits_used_phase4_dbt": round(after - before, 6), "quota": quota, "limit": 8,
            "fi_wh_after": state,
            "note": "FI_MON used_credits; Snowflake updates it with a lag of up to a few hours"}
    (ROOT / "results" / "phase4").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "phase4" / "credits.json").write_text(json.dumps(cred, indent=1, sort_keys=True) + "\n")
    print(json.dumps(cred))
    return 0


if __name__ == "__main__":
    sys.exit(main())

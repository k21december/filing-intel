"""Snowflake spend guard: print FI_MON used credits, exit 2 above the limit.

`--suspend` suspends FI_WH (or, for an adaptive FI_WH, checks it is idle) and prints the state.

SHOW RESOURCE MONITORS is a metadata query (cloud services only), so this
never resumes FI_WH. Credentials come only from env vars + the key file.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)  # connector logout-default chatter

LIMIT = float(os.environ.get("SF_CREDIT_LIMIT", "8"))


def connect():
    import snowflake.connector  # heavy, imported lazily

    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ.get("SNOWFLAKE_USER", "FI_BOT"),
        authenticator="SNOWFLAKE_JWT",
        private_key_file=os.path.expanduser(
            os.environ.get("SNOWFLAKE_PRIVATE_KEY_PATH", "~/.snowflake/fi_bot_rsa_key.p8")),
        role="FI_ROLE",
        database="FILING_INTEL",
        login_timeout=30,
    )


def used_credits() -> tuple[float, float]:
    with connect() as con, con.cursor() as cur:
        cur.execute("SHOW RESOURCE MONITORS LIKE 'FI_MON'")
        cols = [c[0].lower() for c in cur.description]
        row = cur.fetchone()
        if row is None:
            # FI_ROLE needs MONITOR on the monitor; without it SHOW returns 0 rows.
            print("STOP: ping Krish. FI_MON is not visible to FI_ROLE, so credits can't be "
                  "checked. Fix (as ACCOUNTADMIN): GRANT MONITOR ON RESOURCE MONITOR FI_MON "
                  "TO ROLE FI_ROLE; and check FI_WH has RESOURCE_MONITOR = FI_MON.", file=sys.stderr)
            sys.exit(3)
        r = dict(zip(cols, row))
        return float(r["used_credits"]), float(r["credit_quota"])


def suspend_wh(cur) -> str:
    """Suspend FI_WH and return its idle state. FI_WH is an ADAPTIVE warehouse: Snowflake rejects
    SUSPEND for those (no SUSPENDED state, billed per query), so for them 'suspended' means
    0 running and 0 queued queries. Raises if FI_WH is still busy."""
    import snowflake.connector
    try:
        cur.execute("ALTER WAREHOUSE FI_WH SUSPEND")
    except snowflake.connector.errors.ProgrammingError as e:
        # 90064: already suspended; 002008 'not supported on an Adaptive Warehouse'
        if "Adaptive" not in str(e) and "suspended" not in str(e).lower():
            raise
    cur.execute("SHOW WAREHOUSES LIKE 'FI_WH'")
    r = dict(zip([c[0].lower() for c in cur.description], cur.fetchone()))
    if r["state"] == "SUSPENDED":
        return "SUSPENDED"
    if r.get("type") == "ADAPTIVE" and int(r["running"]) == 0 and int(r["queued"]) == 0:
        return "ADAPTIVE_IDLE"
    raise RuntimeError(f"FI_WH not suspended: state={r['state']} running={r['running']} queued={r['queued']}")


def main() -> int:
    if "--suspend" in sys.argv:
        with connect() as con, con.cursor() as cur:
            print(f"FI_WH {suspend_wh(cur)}")
        return 0
    used, quota = used_credits()
    print(f"Snowflake FI_MON used_credits={used:.6f} quota={quota:g} limit={LIMIT:g}")
    if used > LIMIT:
        print(f"STOP: ping Krish. Snowflake credits used {used:.6f} > {LIMIT:g}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

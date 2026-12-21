#!/usr/bin/env bash
# Phase 4 end to end: guards -> load RAW -> dbt build -> export marts + credits -> FI_WH idle.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
bash scripts/cost_guard.sh
before=$(timeout 120 $PY scripts/sf_credits.py | sed -n 's/.*used_credits=\([0-9.]*\).*/\1/p')
[ -n "$before" ] || { echo "credit check failed"; exit 2; }
[ "${SKIP_LOAD:-0}" = 1 ] || timeout 900 $PY ml/load_snowflake.py
timeout 120 $PY scripts/sf_credits.py  # credit check right before dbt build
DBT_PROFILES_DIR=dbt timeout 900 .venv/bin/dbt build --project-dir dbt
timeout 600 $PY scripts/export_dbt.py --credits-before "$before"

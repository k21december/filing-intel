#!/usr/bin/env bash
# Download 8-K text in resumable batches (~15 min each at 8 req/s); one BUILDLOG line per batch.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/logs
for i in $(seq 1 "${MAX_BATCHES:-15}"); do
  log=$(.venv/bin/python -m ml.fetch_8k download --limit "${BATCH:-7000}" 2>&1)
  echo "$log" >> data/logs/download.log
  echo "- $(date -u +%FT%TZ) fetch_8k batch $i: $(echo "$log" | head -1) -> $(echo "$log" | tail -1)" >> BUILDLOG.md
  grep -q "download: 0 to fetch" <<<"$log" && break
done

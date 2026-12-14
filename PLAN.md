# filing-intel: plan

Live SEC 8-K/10-Q stream → text models → Snowflake marts, built on a $0 budget. Planned 2026-12-14.

Context: the goal (a portfolio project Krishaan Somwanshi, "Krish", must be able to defend in interviews), the accounts, the IAM/Snowflake limits and the spend/approval rules are in [CLAUDE.md](CLAUDE.md); this plan doesn't repeat them. Labels and the XGBoost baseline for task (b) come from the sibling repo `/workspace/projects/sec-earnings-pipeline` (`results/predictions.csv`, `results/metrics.json`). An *engine* is the coding agent a phase is handed to: `claude` (Claude Code), `codex`, `free` (a free-tier agent) or `lovable` (a web-app builder). An *accession* is EDGAR's unique filing ID.

## Architecture

```
                       LOCAL (Docker, this machine)                         KAGGLE (free GPU)
 EDGAR current feed ──> producer (60 s poll, UA + ≤10 req/s)          8-K texts (private dataset)
   (atom, 8-K/10-Q)        │ publishes filing events                         │
                           v                                                  v
                    Redpanda topic filings.v1                    DistilBERT fine-tune x2
                           │                                     (a) 8-K event type
                           v                                     (b) YoY EPS up/down
                    consumer: fetch text, gzip ──> S3 raw/       -> int8 ONNX + embeddings.npy
                                                (30-day expiry)     + CUDA cosine top-k bench
                                                                          │
 AWS us-east-1 (Free plan: Lambda + S3 + ECR + CloudWatch only)           │ model files
   EventBridge rule (1/min, enabled only during the latency window)       v
     └─> Lambda container (ECR, ONNX Runtime CPU, both models) ──> S3 scored/*.json.gz
           polls the same feed, fetches text, scores,                     │
           stamps edgar_accepted_ts + scored_ts                           │ batch load (never per-minute)
 S3 raw/ ──> ml/score_raw.py (local, same ml/scoring.py) ────────────────>│
                                                                          v
                                        SNOWFLAKE (FI_WH XSMALL, FI_ROLE, FILING_INTEL)
                                        RAW.SCORED_FILINGS -> dbt staging -> marts
                                        filing_events, daily_signals (+ dbt tests)
                                        results exported to repo as CSV/JSON
```

Components, all in one repo `k21december/filing-intel` (private):

| Dir | What |
| --- | --- |
| `stream/` | producer, consumer, `docker-compose.yml` (Redpanda single node) |
| `infra/` | Terraform: S3 bucket `filing-intel-38d1bbd7` (lifecycle, tags), IAM role `filing-intel-lambda`, ECR `filing-intel`, Lambda `filing-intel-scorer`, EventBridge rule `filing-intel-schedule`, log group |
| `ml/` | label builder, EDGAR 8-K text fetcher, Kaggle kernel source, ONNX export, metrics |
| `cuda/` | `topk_cosine.cu`, torch extension wrapper, correctness test, benchmark |
| `dbt/` | dbt-snowflake project, `profiles.yml` reading env vars only |
| `lambda/` | handler + Dockerfile (python base, onnxruntime, tokenizers, no torch) |
| `scripts/` | `check_phaseN.sh` gates, `cost_guard.sh`, `sf_credits.py` |
| `results/` | every committed number lives here as JSON/CSV |

### Design decisions worth defending in an interview

- **Redpanda, not Kafka+ZooKeeper**: same Kafka API, one container, starts in seconds. Kafka only exists locally because MSK costs money and is always on.
- **Lambda polls the feed itself** in Phase 5 rather than reading from local Redpanda, because a laptop-hosted broker can't be reached from Lambda without a tunnel or an always-on host. The local stream (Phase 1) and the cloud scorer share one `edgar_feed.py` module so both parse the feed the same way.
- **Why the local stream exists**: the brief asks for a Kafka-API pipeline, and it is the live text source for Phase 4. `ml/score_raw.py` scores everything under `raw/` with the same `ml/scoring.py` the Lambda uses, and those rows load into Snowflake as `source = 'stream'`. The Lambda doesn't write `raw/`; it only writes scored rows.
- **What the scores mean on a live filing** (one module, `ml/scoring.py`, used locally and in Lambda):
  - 8-K: `event_type` from model (a).
  - 8-K with Item 2.02 (an earnings release): `eps_up_prob` from model (b) = P(the company's *next* reported quarter shows YoY diluted EPS up). That is exactly the training setup (input = last quarter's release, strictly before the cutoff), so live scoring can't leak: the quarter it forecasts hasn't been reported yet.
  - Other 8-Ks and all 10-Qs: `eps_up_prob` is NULL. 10-Qs get `event_type = '10-Q'` with no model, because neither model saw 10-Qs. They still count in the latency measurement.
  - `daily_signals` = per ET date × ticker, aggregates of non-NULL `eps_up_prob` plus a {-1,0,1} signal from the *prior* year's 20/80% thresholds.
- **What the CUDA kernel is for**: offline "which past 8-Ks read most like this one" retrieval over the fine-tuned model (a) embeddings (mean-pooled last hidden state, one row per 8-K). Phase 3 reports speed vs torch and a usefulness check: event-type agreement precision@10 vs the chance baseline. It isn't in the Lambda path (no GPU there), and the README says so.
- **Labels for (b) come from sec-earnings-pipeline's `results/predictions.csv`** (19,511 rows, test years 2015-2026, `label`, `test_year`, `cutoff_ts`). Walk-forward means: model for test year Y trains on rows with `test_year < Y` (and the 2014 history fold), then scores year Y. That is the same rule XGBoost's 0.651252 AUC came from.
- **Leakage trap on (b)**: for `cutoff_source == 8k`, `cutoff_ts` is the acceptance time of the earnings 8-K itself, and that press release prints the EPS that the label is computed from. Reading it would give a fake near-perfect AUC. So the text input for (b) is the company's most recent Item 2.02 8-K accepted **strictly before** `cutoff_ts` (last quarter's release only, up to 512 tokens, so training input matches live input), and a gate asserts every source accession is older than the cutoff. A "leaky ceiling" run on the release itself is reported separately and labelled as such, to show the trap is real.
- **Event-type labels (a)** come from EDGAR's own 8-K item codes (submissions JSON `items`), collapsed to the top ~8 items plus "other". The `Item x.xx` headers are masked from the text so the model can't read the answer. Metric: macro-F1 against a TF-IDF + logistic baseline.
- **DistilBERT over FinBERT**: 66M vs 110M params. It matters at inference time: Lambda cold start, ECR image size (int8 ONNX ≈ 65 MB per model) and per-filing latency. FinBERT's sentiment pre-tuning isn't obviously better for item classification. If GPU quota remains, FinBERT is run once on task (b) as a comparison row.
- **No torch in Lambda**: ONNX Runtime + `tokenizers` keeps the image small (one image, old versions deleted by an ECR lifecycle policy).
- **Snowflake gets batch loads only**. A per-minute insert from Lambda would keep FI_WH awake around the clock (≈24 credits/day, over the 10-credit monitor in under half a day). Scored rows land in S3; a one-shot loader pushes them with `write_pandas` and the warehouse auto-suspends after 60 s.
- **Latency definition**: `edgar_accepted_ts` = `ACCEPTANCE-DATETIME` from the filing header (ET, converted to UTC); `scored_ts` = UTC time the scored JSON is written to S3. Latency = difference. The 60 s poll interval puts a floor of 0-60 s on it, and the report says so.
- **State without a database**: the Lambda keeps its last-seen accession set in one small S3 object. No DynamoDB (not on the allowed list).

### Guards that run in every phase

- `scripts/cost_guard.sh`: calls `ce:GetCostAndUsage` at most once per UTC day (stamp file in `.state/`), aborts if month-to-date or total > $5 and tells Krish. Note each CE API call is billed $0.01, which is why it is daily.
- `scripts/sf_credits.py`: `SHOW RESOURCE MONITORS LIKE 'FI_MON'` (cloud-services only, no warehouse); abort above 8 credits. Run before Phases 2-6.
- Credentials are env vars only. `.gitignore` covers `.env`, `*.p8`, `.state/`, `data/`, `*.onnx`, `.terraform/`, `*.tfstate*`; each gate runs a secret scan (`git grep` for `AKIA`, `BEGIN PRIVATE KEY`, the Kaggle key value) and fails on a hit.
- Latency window (Phase 5): `DEADLINE_UTC` is set on the Lambda by the deploy script, so after it the handler returns immediately. A local `scripts/latency_window.sh` (setsid nohup on this box) disables the EventBridge rule at ≥100 scored filings, 24 h or the 72 h cap, whichever comes first. Either one alone stops the spend; the gate fails while the rule is ENABLED.
- Gate chain: `check_phaseN.sh` calls `check_phase(N-1).sh --offline` first, and every gate has `--self-test` that plants a broken input and confirms the gate fails.

### What each gate asserts (full lists live in plan.json)

| Gate | Done means |
| --- | --- |
| 1 | stream wrote gzip text to `raw/`; Terraform has no drift; resources tagged; rule DISABLED; `make destroy` log shows everything gone then recreated |
| 2 | metrics recompute from committed per-row predictions; 0 leakage violations; no fold trains on its own year; ONNX hashes recorded |
| 3 | `.cu` compiles; correctness passes on every config; results carry the current `.cu` hash; neighbours precision@10 reported |
| 4 | dbt build passes ≥10 tests; marts match an independent pandas recompute; scoring rules unit-tested; FI_WH suspended |
| 5 | ≥50 live latency rows; median/p95 recompute; rule DISABLED; one ECR image equal to the deployed digest |
| 6 | README numbers regenerate byte-identical from `results/`; every VERIFIED resume fact cites an existing key |

`--offline` skips live AWS/Snowflake/Kaggle calls and checks only committed artifacts and unit tests. `--self-test` copies inputs to a temp dir, plants the breaks listed per phase in plan.json, and passes only if the gate catches every one.

## Phases and engine choice

Rubric: a = capability fit, b = cost to Krishaan (5 = free), c = runs unattended on this Linux box, d = output testable here. Total = 2a + b + c + d.
Fixed scores: lovable gets a=1 on every phase (no web UI in scope), b=3 (credits), c=1, d=1, total 7. Codex b=3 because its plan cost is unknown. Free gets c=3 because it died twice with `UnknownError` on earlier builds and is rate-limited.

### Phase 1: Local stream, Terraform infra, tested `make destroy`

| Engine | a | b | c | d | Total |
| --- | --- | --- | --- | --- | --- |
| claude | 5 | 2 | 5 | 5 | **22** |
| codex | 4 | 3 | 4 | 5 | 20 |
| free | 3 | 5 | 3 | 4 | 18 |
| lovable | 1 | 3 | 1 | 1 | 7 |

**claude**: five moving parts (Docker, Kafka API, EDGAR, Terraform, live AWS under a tight IAM policy) where a mistake costs real money or deletes the bucket.

### Phase 2: 8-K text dataset + DistilBERT fine-tunes on Kaggle

| Engine | a | b | c | d | Total |
| --- | --- | --- | --- | --- | --- |
| claude | 5 | 2 | 5 | 4 | **21** |
| codex | 4 | 3 | 4 | 4 | 19 |
| free | 3 | 5 | 3 | 4 | 18 |
| lovable | 1 | 3 | 1 | 1 | 7 |

**claude**: the leakage trap and walk-forward bookkeeping need long reasoning; d=4 because training runs on Kaggle, but metrics are recomputed locally from downloaded predictions.

### Phase 3: CUDA cosine top-k kernel

| Engine | a | b | c | d | Total |
| --- | --- | --- | --- | --- | --- |
| claude | 5 | 2 | 5 | 3 | **20** |
| codex | 4 | 3 | 4 | 3 | 18 |
| free | 2 | 5 | 3 | 3 | 15 |
| lovable | 1 | 3 | 1 | 1 | 7 |

**claude**: CUDA top-k (shared-memory heaps, warp merges) is the case the facts call out as its strength; d=3 for everyone since no local GPU (compile locally, run on Kaggle).

### Phase 4: Snowflake load + dbt marts

| Engine | a | b | c | d | Total |
| --- | --- | --- | --- | --- | --- |
| claude | 5 | 2 | 5 | 5 | **22** |
| free | 4 | 5 | 3 | 5 | 21 |
| codex | 4 | 3 | 4 | 5 | 20 |
| lovable | 1 | 3 | 1 | 1 | 7 |

**claude**, by one point over free. dbt itself is routine, but the phase also owns credit discipline and key-pair auth, and a free-engine crash mid-load leaves a half-loaded table that costs credits to clean up. Close call: if plan credit runs short, free is the fallback here.

### Phase 5: Lambda scorer + latency measurement

| Engine | a | b | c | d | Total |
| --- | --- | --- | --- | --- | --- |
| claude | 5 | 2 | 5 | 4 | **21** |
| codex | 4 | 3 | 4 | 4 | 19 |
| free | 2 | 5 | 3 | 4 | 16 |
| lovable | 1 | 3 | 1 | 1 | 7 |

**claude**: container Lambda + schedule + guaranteed shutdown + an honest latency metric; the shutdown is the part that can't go wrong.

### Phase 6: README, architecture diagram, RESUME_FACTS, final gate

| Engine | a | b | c | d | Total |
| --- | --- | --- | --- | --- | --- |
| claude | 5 | 2 | 5 | 5 | **22** |
| codex | 4 | 3 | 4 | 5 | 20 |
| free | 3 | 5 | 3 | 5 | 19 |
| lovable | 1 | 3 | 1 | 1 | 7 |

**claude**: tying every number to a script needs a cross-file audit, not just prose.

## Risks

1. **Leakage on EPS direction** (above). Without the strictly-before rule the text model "beats" XGBoost for the wrong reason. Gate: assert on accession timestamps plus a planted-leak self-test.
2. **Docker needs sudo** (`box` isn't in the `docker` group; passwordless sudo works). Phase 1 runs `sudo usermod -aG docker box` and uses `sg docker -c` / `sudo docker` via a `DOCKER` make variable.
3. **Terraform isn't installed.** Phase 1 installs a pinned 1.9.x binary into `~/bin`.
4. **Bucket may already exist** (the IAM policy names it). Terraform imports it rather than recreating; `make destroy` is tested once in Phase 1 while the bucket holds only test objects, and stops if it finds objects the project didn't write. After Phase 1, `make destroy` is only run when Krish asks.
5. **Kaggle**: internet-enabled GPU kernels need a phone-verified account; weekly GPU quota is ~30 h. Phase 2 checks `kaggle kernels push` works with a tiny CPU kernel first and keeps runs under ~3 h.
6. **Latency window timing**: SEC filing volume is heavy only on weekday business hours ET. Phase 5 must run its window then (≥50 scored filings, hard cap 72 h, schedule disabled by a local watchdog *and* a deadline env var that makes the Lambda a no-op). If the engine runs at night, its check fails until the window completes; rerun the check afterwards.
7. **EDGAR from AWS IPs** may get throttled harder than from home. Lambda sends the required User-Agent, stays far under 10 req/s, and backs off on 403/429; misses are logged, not retried in a loop.
8. **Free plan limits**: ECR storage and Lambda GB-seconds are tiny at this scale (≈4,320 invocations over 3 days), but the daily cost guard is the backstop.
9. **Snowflake trial ends ~2027-01-13.** Phase 4 must finish before ~2026-12-31 so there's slack; dbt outputs are exported to `results/dbt/` so the repo survives the account.
10. **CUDA unverifiable locally**: results JSON records GPU name, the kernel source SHA-256 and the torch reference max error; the gate rejects results whose hash doesn't match the current `.cu` file.

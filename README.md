# filing-intel

filing-intel streams new SEC 8-K and 10-Q filings from EDGAR, stores their text, and scores each one with two small fine-tuned text models (8-K event type, and the chance that next quarter's EPS is up year over year). The models were trained on a free Kaggle GPU, served from a scale-to-zero AWS Lambda to measure EDGAR-to-scored-row latency, and the scores feed Snowflake dbt marts with daily per-ticker signals. A custom CUDA kernel finds the past 8-Ks that read most like a given one, and the whole build ran on a $0 budget.

The plan, the full design-decision list and the engine choices are in [PLAN.md](PLAN.md). Resume-ready claims, each marked VERIFIED or UNVERIFIED, are in [RESUME_FACTS.md](RESUME_FACTS.md).

Built by Krishaan Somwanshi. Planned Nov 2026, built from Dec 2026.

## Simulated vs real

Nothing here is simulated in the sense of made-up data: every input is a real SEC filing and every run used real services. What differs is live versus historical, and what was not tested at all.

- **Live, on real infrastructure**: a 5-minute run of the EDGAR stream through Redpanda into S3 (`results/phase1/stream_run.json`), and one weekday window of about 11 hours where the AWS Lambda scored new filings as EDGAR published them (`results/phase5/latency.json`). Spend readings are from the real AWS and Snowflake accounts (`results/phase6/final_spend.json`).
- **Historical (backtest)**: model training and the walk-forward EPS-direction test ran on past filings on Kaggle T4 GPUs (`results/phase2/`). Most rows in Snowflake come from this backtest; the counts by source are in the results table (`results/phase4/load.json`).
- **Measured on a GPU, but not in the live path**: the CUDA kernel was benchmarked on a Kaggle T4 (`results/phase3/`). The RAG eval ran its top-k on the kernel's CPU reference, and the logged calls were replayed through the kernel on a T4 afterwards (`results/phase7/rag_replay.json`).
- **Not tested**: whether `daily_signals` makes money. No returns backtest was run; only AUC was measured (see RESUME_FACTS.md, UNVERIFIED).

## Architecture

```mermaid
flowchart LR
  subgraph LOCAL["Local Docker (this machine)"]
    FEED1["EDGAR current feed (8-K, 10-Q)"] --> PROD["producer: 60 s poll, 8 req/s"]
    PROD --> RP["Redpanda topic filings.v1"]
    RP --> CONS["consumer: fetch text, gzip"]
    SR["ml/score_raw.py (same ml/scoring.py)"]
  end
  subgraph KAGGLE["Kaggle GPU (T4)"]
    TXT["8-K texts (private dataset)"] --> FT["DistilBERT x2: (a) event type, (b) YoY EPS up/down"]
    FT --> ONNX["int8 ONNX models + embeddings"]
    FT --> CUDA["CUDA cosine top-k kernel: correctness + benchmark"]
  end
  subgraph AWS["AWS us-east-1 (Free plan: Lambda, S3, ECR, CloudWatch)"]
    RULE["EventBridge rule (1/min, only in the latency window)"] --> LAM["Lambda container from ECR: polls EDGAR, scores with ONNX Runtime"]
    RAWS3["S3 raw/ (gzip text, 30-day expiry)"]
    SCS3["S3 scored/*.json.gz"]
  end
  subgraph SF["Snowflake (FI_WH, FI_ROLE, FILING_INTEL)"]
    RAWT["RAW.SCORED_FILINGS"] --> STG["dbt staging: stg_scored_filings"]
    STG --> M1["mart: filing_events"]
    STG --> M2["mart: daily_signals"]
  end
  CONS --> RAWS3
  ONNX -->|"model files (private HF repo)"| LAM
  ONNX --> SR
  LAM --> SCS3
  RAWS3 --> SR
  SR -->|"batch load"| RAWT
  SCS3 -->|"batch load (never per minute)"| RAWT
  M1 --> EXP["results/dbt/ (CSV + run_results.json)"]
  M2 --> EXP
```

Plain-text version:

```
                       LOCAL (Docker, this machine)                         KAGGLE (free GPU)
 EDGAR current feed ──> producer (60 s poll, UA + ≤10 req/s)          8-K texts (private dataset)
   (atom, 8-K/10-Q)        │ publishes filing events                         │
                           v                                                  v
                    Redpanda topic filings.v1                    DistilBERT fine-tune x2
                           │                                     (a) 8-K event type
                           v                                     (b) YoY EPS up/down
                    consumer: fetch text, gzip ──> S3 raw/       -> int8 ONNX + embeddings
                                                (30-day expiry)     + CUDA cosine top-k bench
                                                                          │
 AWS us-east-1 (Free plan: Lambda + S3 + ECR + CloudWatch only)           │ model files
   EventBridge rule (1/min, enabled only during the latency window)       v
     └─> Lambda container (ECR, ONNX Runtime CPU, both models) ──> S3 scored/*.json.gz
           polls the same feed, fetches text, scores,                     │
           stamps edgar_accepted_ts + scored_ts                           │ batch load (never per-minute)
 S3 raw/ ──> ml/score_raw.py (local, same ml/scoring.py) ────────────────>│
                                                                          v
                                        SNOWFLAKE (FI_WH, FI_ROLE, FILING_INTEL)
                                        RAW.SCORED_FILINGS -> dbt staging -> marts
                                        filing_events, daily_signals (+ dbt tests)
                                        exported to results/dbt/ as CSV/JSON
```

## Results

Every number in this table is generated by `scripts/readme_numbers.py` from committed `results/` JSON; footnotes name the file, key and the script that wrote it. `python scripts/readme_numbers.py --check` proves the table is current.

<!-- numbers:start -->
| Phase | Measure | Value |
| --- | --- | --- |
| 1 | filings seen in the 5-min live stream run | 139 [^n1] |
| 1 | gzip text objects written to S3 raw/ | 139 [^n2] |
| 1 | failed events | 0 [^n3] |
| 2 | (a) event type: DistilBERT macro-F1 (test) | 0.741066 [^n4] |
| 2 | (a) event type: TF-IDF + logistic macro-F1 (test) | 0.803311 [^n5] |
| 2 | (a) event type: DistilBERT accuracy (test) | 0.950707 [^n6] |
| 2 | (a) test filings | 2191 [^n7] |
| 2 | (b) EPS direction: text model AUC (walk-forward) | 0.612314 [^n8] |
| 2 | (b) XGBoost AUC on the same rows | 0.651506 [^n9] |
| 2 | (b) AUC difference, text minus XGBoost | -0.039191 [^n10] |
| 2 | (b) difference 95% CI low (DeLong) | -0.048462 [^n11] |
| 2 | (b) difference 95% CI high (DeLong) | -0.029921 [^n12] |
| 2 | (b) text + XGBoost fusion AUC | 0.653246 [^n13] |
| 2 | (b) leaky ceiling AUC (NOT a result: reads the labelled release) | 0.817154 [^n14] |
| 2 | (b) leakage violations | 0 [^n15] |
| 2 | (b) scored quarters | 19338 [^n16] |
| 2 | (b) int8 ONNX AUC on a 1000-row check | 0.629112 [^n17] |
| 2 | Kaggle T4 GPU hours, all runs | 1.182806 [^n18] |
| 3 | correctness cases vs torch (all pass) | 158 [^n19] |
| 3 | kernel ms, N=1M D=768 k=10, 1 query | 6.433712 [^n20] |
| 3 | torch ms, same config | 13.392032 [^n21] |
| 3 | kernel ms, N=1M D=768 k=10, 1024 queries | 1210.881531 [^n22] |
| 3 | torch ms, same config | 156.298042 [^n23] |
| 3 | neighbour event-type precision@10 | 0.928298 [^n24] |
| 3 | chance precision@10 | 0.334137 [^n25] |
| 4 | rows loaded into RAW.SCORED_FILINGS | 21328 [^n26] |
| 4 | rows from the backtest | 20925 [^n27] |
| 4 | rows from the live stream | 200 [^n28] |
| 4 | rows from the Lambda | 203 [^n29] |
| 5 | live filings scored in the window | 203 [^n30] |
| 5 | window length, hours | 10.916667 [^n31] |
| 5 | latency median, s (EDGAR accepted to scored) | 65.696656 [^n32] |
| 5 | latency p95, s | 96.14837 [^n33] |
| 5 | poll gap share of total latency | 0.974225 [^n34] |
| 5 | Lambda invocations | 655 [^n35] |
| 5 | cold starts | 7 [^n36] |
| 5 | Lambda GB-seconds | 4109.7585 [^n37] |
| 5 | image size in ECR, MB | 414.8 [^n38] |
| 5 | image vs local scoring, max abs diff | 0.0 [^n39] |
| 6 | AWS cost, month to date, USD | 0.0 [^n40] |
| 6 | AWS cost, last 12 months, USD | 0.0 [^n41] |
| 6 | Snowflake FI_MON credits used | 0.14 [^n42] |
| 6 | ECR images left | 1 [^n43] |

[^n1]: `results/phase1/stream_run.json` key `filings_seen`, written by `stream/run_live.py`
[^n2]: `results/phase1/stream_run.json` key `objects_written`, written by `stream/run_live.py`
[^n3]: `results/phase1/stream_run.json` key `failed_events`, written by `stream/run_live.py`
[^n4]: `results/phase2/metrics.json` key `task_a.macro_f1`, written by `ml/metrics.py`
[^n5]: `results/phase2/baselines.json` key `task_a_tfidf_logreg.test_macro_f1`, written by `ml/baselines.py`
[^n6]: `results/phase2/metrics.json` key `task_a.accuracy`, written by `ml/metrics.py`
[^n7]: `results/phase2/metrics.json` key `task_a.n_test`, written by `ml/metrics.py`
[^n8]: `results/phase2/metrics.json` key `task_b.auc`, written by `ml/metrics.py`
[^n9]: `results/phase2/metrics.json` key `task_b.xgb_auc_same_rows`, written by `ml/metrics.py`
[^n10]: `results/phase2/metrics.json` key `task_b.auc_diff`, written by `ml/metrics.py`
[^n11]: `results/phase2/metrics.json` key `task_b.auc_diff_ci.0`, written by `ml/metrics.py`
[^n12]: `results/phase2/metrics.json` key `task_b.auc_diff_ci.1`, written by `ml/metrics.py`
[^n13]: `results/phase2/metrics.json` key `task_b.fusion_auc`, written by `ml/metrics.py`
[^n14]: `results/phase2/metrics.json` key `task_b.leaky_ceiling_auc`, written by `ml/metrics.py`
[^n15]: `results/phase2/metrics.json` key `task_b.leakage_violations`, written by `ml/metrics.py`
[^n16]: `results/phase2/metrics.json` key `task_b.n_scored`, written by `ml/metrics.py`
[^n17]: `results/phase2/onnx_check.json` key `eps_dir_int8.auc_int8`, written by `ml/onnx_check.py`
[^n18]: `results/phase2/gpu_time.json` key `total_gpu_hours`, written by `ml/assemble.py`
[^n19]: `results/phase3/correctness.json` key `n_cases`, written by `cuda/kaggle/run_kaggle.py`
[^n20]: `results/phase3/bench.json` key `rows[N=1000000,D=768,k=10,M=1,dtype=float16].ours_median_ms`, written by `cuda/kaggle/run_kaggle.py`
[^n21]: `results/phase3/bench.json` key `rows[N=1000000,D=768,k=10,M=1,dtype=float16].torch_median_ms`, written by `cuda/kaggle/run_kaggle.py`
[^n22]: `results/phase3/bench.json` key `rows[N=1000000,D=768,k=10,M=1024,dtype=float16].ours_median_ms`, written by `cuda/kaggle/run_kaggle.py`
[^n23]: `results/phase3/bench.json` key `rows[N=1000000,D=768,k=10,M=1024,dtype=float16].torch_median_ms`, written by `cuda/kaggle/run_kaggle.py`
[^n24]: `results/phase3/neighbors.json` key `precision_at_10`, written by `scripts/neighbors.py`
[^n25]: `results/phase3/neighbors.json` key `baseline`, written by `scripts/neighbors.py`
[^n26]: `results/phase4/load.json` key `snowflake_rows`, written by `ml/load_snowflake.py`
[^n27]: `results/phase4/load.json` key `rows_by_source.backtest`, written by `ml/load_snowflake.py`
[^n28]: `results/phase4/load.json` key `rows_by_source.stream`, written by `ml/load_snowflake.py`
[^n29]: `results/phase4/load.json` key `rows_by_source.lambda`, written by `ml/load_snowflake.py`
[^n30]: `results/phase5/latency.json` key `n`, written by `scripts/latency_report.py`
[^n31]: `results/phase5/latency.json` key `window.hours`, written by `scripts/latency_report.py`
[^n32]: `results/phase5/latency.json` key `median_s`, written by `scripts/latency_report.py`
[^n33]: `results/phase5/latency.json` key `p95_s`, written by `scripts/latency_report.py`
[^n34]: `results/phase5/latency.json` key `poll_gap.share_of_total_latency`, written by `scripts/latency_report.py`
[^n35]: `results/phase5/latency.json` key `invocations`, written by `scripts/latency_report.py`
[^n36]: `results/phase5/latency.json` key `cold_starts`, written by `scripts/latency_report.py`
[^n37]: `results/phase5/latency.json` key `gb_seconds`, written by `scripts/latency_report.py`
[^n38]: `results/phase5/deploy.json` key `ecr_size_mb`, written by `scripts/lambda_deploy.sh`
[^n39]: `results/phase5/parity.json` key `max_abs_diff`, written by `scripts/lambda_local.py`
[^n40]: `results/phase6/final_spend.json` key `aws_cost_mtd_usd`, written by `scripts/final_spend.sh`
[^n41]: `results/phase6/final_spend.json` key `aws_cost_12mo_usd`, written by `scripts/final_spend.sh`
[^n42]: `results/phase6/final_spend.json` key `sf_used_credits`, written by `scripts/final_spend.sh`
[^n43]: `results/phase6/final_spend.json` key `ecr_image_count`, written by `scripts/final_spend.sh`
<!-- numbers:end -->

## Phase 1: local stream to S3

**What:** `stream/producer.py` polls the EDGAR current feed every 60 s and publishes one JSON event per new 8-K/10-Q (keyed by accession) to Redpanda topic `filings.v1`. `stream/consumer.py` fetches the filing text, gzips it and writes `s3://filing-intel-38d1bbd7/raw/{form}/{yyyy}/{mm}/{dd}/{accession}.txt.gz`. Terraform builds S3, IAM, ECR, Lambda and the schedule, all tagged `project=filing-intel`.

**Design choices, and why**
- **Redpanda, not Kafka + ZooKeeper.** Same Kafka API, one container, starts in seconds. Kafka runs only locally, because MSK costs money and is always on.
- **confluent-kafka with the idempotent producer** (`enable.idempotence`, `acks=all`), so broker retries can't write duplicates.
- **One shared EDGAR module** (`stream/edgar_feed.py`) used by the local producer and the Phase 5 Lambda, so the feed is parsed one way. It holds the SEC User-Agent and a token bucket at 8 req/s with burst 1 (worst one-second window is 9, under SEC's cap of 10), and backs off on 403/429/5xx.
- **Strict form allowlist** (8-K, 8-K/A, 10-Q, 10-Q/A), because EDGAR's `type=8-K` filter matches by prefix.
- **Dedup in the producer**: an LRU of the last 5,000 accessions, saved atomically, marked seen only after the broker acks.
- **At-least-once consumer**: auto-commit off, offset committed only after S3 accepts the object. A replay writes the same key, so the end state is identical.
- **Stored text** is the primary document plus EX-99 exhibits, HTML stripped. Earnings numbers live in the EX-99.1 press release. The full `.txt` submission was skipped because it is mostly uuencoded images and XBRL.
- **Acceptance time** comes from the filing's `.hdr.sgml` (US Eastern), converted to UTC with `zoneinfo`. Phase 5 latency starts from it.

**Deviations from the brief**
- Amendments go to `raw/8-K_A/...` (a `/` in the form name would add a fake path level). Date folders are UTC acceptance dates.
- Two Terraform roots: `infra/bucket` and `infra/app`. `make destroy` removes compute but keeps the bucket unless `DESTROY_BUCKET=1`, because the IAM policy is scoped to this one bucket name and the name might not come back.
- No reserved concurrency: the account's Lambda limit is 10 and AWS keeps 10 unreserved, so any reservation is rejected. Overlap stays small (1/min rule, 60 s timeout, 0 retries).
- The log group and the IAM role are created/deleted by scoped CLI calls, because the provider needs `logs:DescribeLogGroups` and `iam:ListInstanceProfilesForRole`, which the bot may not call. The first real destroy failed on the role for exactly this reason (attempt 1 in `results/phase1/destroy_test.log`).
- `make live` falls back to Apache Kafka 3.9.1 in KRaft mode if Docker is unavailable; the committed run used Redpanda.
- Each measured run starts with an empty dedupe file, so the first poll pushes the whole current feed through. The sandbox sometimes pauses all processes, so run length uses a monotonic clock and the JSON records `pause_s`.

**Gate:** `scripts/check_phase1.sh`. Offline: pytest, fixture feeds yield only allowed forms, `terraform validate` on both roots, `stream_run.json` has events and objects, the destroy log shows all resources present, absent, present again, and a secret scan. Online adds no Terraform drift, lifecycle rule, public-access block, tags, rule DISABLED, and sampled S3 objects decompress to filing text.

```
make venv && make test
make live                      # broker up, 5-min live run -> results/phase1/stream_run.json, broker down
make up                        # Terraform both roots
bash scripts/check_phase1.sh --offline   # or no flag (online), or --self-test
```

## Phase 2: 8-K text models vs XGBoost

**What:** two DistilBERT fine-tunes on 8-K text, trained on a Kaggle T4. (a) 8-K event type (top 8 item codes plus "other"), scored by macro-F1 against a TF-IDF + logistic baseline. (b) YoY EPS direction on the sec-earnings-pipeline labels and walk-forward split, scored by AUC against XGBoost on the same rows. Every metric is recomputed locally with sklearn (`ml/metrics.py`) from the committed per-row predictions; the source of truth is `results/phase2/metrics.json`. Results are in the results table.

**Design choices, and why**
- **DistilBERT over FinBERT:** 66M vs 110M parameters. That matters at inference: Lambda cold start, image size and per-filing latency. FinBERT's sentiment pre-tuning is not obviously better for item classification.
- **The leakage trap (task b).** For earnings 8-Ks, `cutoff_ts` is the acceptance time of the release that prints the EPS being predicted. Reading it gives a fake near-perfect AUC. So the input is the company's most recent Item 2.02 release accepted **strictly before** `cutoff_ts` (last quarter's), truncated to 512 tokens. The gate re-checks this on every row. A "leaky ceiling" run on the release itself is reported only to show how big the trap is, never as a result. This also matches live use: a new release forecasts the next quarter, whose EPS is not public yet.
- **Walk-forward:** a model scoring year Y trains only on rows with `test_year < Y`. `results/phase2/folds.json` lists every fold, and the gate asserts no fold trains on its scored year or later.
- **Header masking (task a):** `Item x.xx` headers and official item titles are masked (`ml/masking.py`), so the model can't read the label off the page.
- **int8 ONNX, exported locally.** Quantizing inside Kaggle with defaults agreed with the GPU on far too few predictions, so export moved local with MatMul-only, per-channel quantization (embeddings and LayerNorm stay fp32). `ml/onnx_check.py` compares 1,000 rows per task against the GPU (`results/phase2/onnx_check.json`).
- Models live in the private HF repo `k21december/filing-intel-models`; `results/phase2/models_manifest.json` holds their SHA-256s.

**Deviations from the brief**
- Task (a) trained on a smaller sample than planned (counts in `results/phase2/metrics.json`) to bound download and GPU time. More data would mostly help the rare classes, which is where DistilBERT lost.
- Retraining every 3 years instead of every year, to bound GPU time. This is a small handicap for text versus XGBoost's yearly retrain.
- FinBERT comparison row not run.

**Gate:** `scripts/check_phase2.sh`. Offline: Phase 1 offline gate, pytest, recompute `metrics.json` from per-row CSVs to 1e-6, re-hash inputs, leakage on every row, fold manifest, int8 agreement thresholds, secret scan. Online also checks the HF repo is private and its hashes match.

```
python -m ml.metrics            # recompute results/phase2/metrics.json
python -m ml.onnx_check         # int8 vs GPU agreement
python -m ml.upload_hf          # needs a write-scoped HF_TOKEN
bash scripts/check_phase2.sh --offline
```

## Phase 3: CUDA cosine top-k kernel

**What:** `filing_topk.cosine_topk(Q, X, k)` returns the top-k cosine neighbours of each query over L2-normalised filing embeddings (fp16 or fp32, k up to 64). It answers "which past 8-Ks read most like this one?" It is an offline tool, **not** on the Lambda path (Lambda has no GPU).

**Design choices, and why**
- Three kernels in `cuda/topk_cosine.cu`: row normalisation, a tiled kernel that keeps a small query group in shared memory, reads 4 corpus rows at a time with vector loads, reduces with warp shuffles and keeps a sorted top-k per tile, then a merge kernel. The point of fusing is that the N x M score matrix never touches global memory.
- Ties are ordered by smaller corpus index everywhere, so results are deterministic and comparable with the CPU reference.
- Usefulness check: precision@10 of event-type agreement for test 8-Ks against the train corpus, versus a chance baseline (`results/phase3/neighbors.json`). Caveat: the embeddings come from the task (a) classifier, so some agreement is built in.
- Honest benchmark result (`results/phase3/bench.json`, plot in `bench.png`): the kernel wins for a single query at small k, where the job is memory-bound. torch (cuBLAS tensor-core GEMM + `torch.topk`) wins for batches, and k=64 is the kernel's weak spot. A tensor-core GEMM with a fused top-k epilogue is the next step, not built.

Full benchmark (fp16 corpus, CUDA events, 10 warm-up + 50 timed runs; written by `python scripts/plot_bench.py` from `bench.json`):

<!-- phase3-bench-table:start -->
| N | D | M | k | ours median ms | ours p95 ms | torch median ms | torch p95 ms | faiss median ms | faiss p95 ms | torch / ours |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 384 | 1 | 1 | 0.097 | 0.110 | 0.231 | 0.261 | 0.312 | 0.386 | 2.38x |
| 1,000 | 384 | 1 | 10 | 0.174 | 0.233 | 0.261 | 0.303 | 0.320 | 0.365 | 1.50x |
| 1,000 | 384 | 1 | 64 | 0.826 | 0.849 | 0.282 | 0.333 | 0.340 | 0.393 | 0.34x |
| 1,000 | 384 | 64 | 1 | 0.160 | 0.179 | 0.281 | 0.356 | 0.334 | 0.371 | 1.76x |
| 1,000 | 384 | 64 | 10 | 0.277 | 0.293 | 0.316 | 0.355 | 0.373 | 0.425 | 1.14x |
| 1,000 | 384 | 64 | 64 | 1.718 | 1.751 | 0.273 | 0.302 | 0.355 | 0.402 | 0.16x |
| 1,000 | 384 | 1024 | 1 | 0.629 | 0.656 | 0.440 | 0.464 | 0.535 | 0.552 | 0.70x |
| 1,000 | 384 | 1024 | 10 | 0.931 | 0.958 | 0.382 | 0.429 | 0.539 | 0.564 | 0.41x |
| 1,000 | 384 | 1024 | 64 | 6.581 | 7.359 | 0.381 | 0.412 | 0.559 | 0.750 | 0.06x |
| 10,000 | 384 | 1 | 1 | 0.085 | 0.103 | 0.263 | 0.294 | 0.287 | 0.313 | 3.09x |
| 10,000 | 384 | 1 | 10 | 0.104 | 0.119 | 0.256 | 0.304 | 0.334 | 0.371 | 2.46x |
| 10,000 | 384 | 1 | 64 | 0.350 | 0.365 | 0.271 | 0.327 | 0.363 | 0.387 | 0.77x |
| 10,000 | 384 | 64 | 1 | 0.252 | 0.269 | 0.302 | 0.328 | 0.336 | 0.399 | 1.20x |
| 10,000 | 384 | 64 | 10 | 0.370 | 0.386 | 0.322 | 0.349 | 0.397 | 0.436 | 0.87x |
| 10,000 | 384 | 64 | 64 | 4.356 | 4.387 | 0.317 | 0.347 | 0.427 | 0.460 | 0.07x |
| 10,000 | 384 | 1024 | 1 | 4.541 | 4.898 | 1.332 | 1.416 | 2.158 | 2.232 | 0.29x |
| 10,000 | 384 | 1024 | 10 | 4.884 | 4.976 | 1.281 | 1.369 | 2.407 | 2.447 | 0.26x |
| 10,000 | 384 | 1024 | 64 | 18.463 | 18.599 | 1.321 | 1.359 | 2.908 | 3.253 | 0.07x |
| 100,000 | 384 | 1 | 1 | 0.362 | 0.372 | 0.636 | 0.698 | 0.691 | 0.747 | 1.76x |
| 100,000 | 384 | 1 | 10 | 0.381 | 0.422 | 0.644 | 0.689 | 1.025 | 1.126 | 1.69x |
| 100,000 | 384 | 1 | 64 | 0.955 | 1.029 | 0.632 | 0.749 | 1.033 | 1.114 | 0.66x |
| 100,000 | 384 | 64 | 1 | 3.834 | 4.380 | 1.200 | 1.352 | 1.535 | 1.702 | 0.31x |
| 100,000 | 384 | 64 | 10 | 4.006 | 4.113 | 1.199 | 1.324 | 1.853 | 1.908 | 0.30x |
| 100,000 | 384 | 64 | 64 | 13.788 | 13.909 | 1.166 | 1.222 | 1.961 | 2.003 | 0.08x |
| 100,000 | 384 | 1024 | 1 | 51.149 | 53.570 | 10.100 | 10.506 | 21.753 | 22.383 | 0.20x |
| 100,000 | 384 | 1024 | 10 | 51.921 | 55.097 | 10.208 | 10.543 | 22.809 | 23.466 | 0.20x |
| 100,000 | 384 | 1024 | 64 | 83.701 | 85.400 | 10.408 | 10.924 | 24.301 | 24.870 | 0.12x |
| 1,000,000 | 384 | 1 | 1 | 3.127 | 3.840 | 4.702 | 4.852 | 4.408 | 4.681 | 1.50x |
| 1,000,000 | 384 | 1 | 10 | 3.159 | 3.194 | 5.235 | 5.395 | 7.181 | 7.300 | 1.66x |
| 1,000,000 | 384 | 1 | 64 | 4.147 | 4.219 | 5.235 | 5.521 | 7.501 | 7.642 | 1.26x |
| 1,000,000 | 384 | 64 | 1 | 40.628 | 40.714 | 9.183 | 9.321 | 17.464 | 17.951 | 0.23x |
| 1,000,000 | 384 | 64 | 10 | 42.019 | 43.669 | 9.263 | 9.508 | 19.204 | 20.091 | 0.22x |
| 1,000,000 | 384 | 64 | 64 | 60.518 | 61.543 | 9.334 | 9.474 | 20.164 | 20.516 | 0.15x |
| 1,000,000 | 384 | 1024 | 1 | 648.519 | 676.961 | 121.511 | 122.023 | 273.274 | 276.722 | 0.19x |
| 1,000,000 | 384 | 1024 | 10 | 678.845 | 699.730 | 118.693 | 120.746 | 262.854 | 267.638 | 0.17x |
| 1,000,000 | 384 | 1024 | 64 | 799.489 | 806.750 | 121.409 | 122.007 | 273.430 | 275.532 | 0.15x |
| 1,000 | 768 | 1 | 1 | 0.141 | 0.154 | 0.221 | 0.261 | 0.328 | 0.395 | 1.57x |
| 1,000 | 768 | 1 | 10 | 0.135 | 0.150 | 0.252 | 0.299 | 0.320 | 0.352 | 1.87x |
| 1,000 | 768 | 1 | 64 | 0.350 | 0.368 | 0.249 | 0.271 | 0.340 | 0.439 | 0.71x |
| 1,000 | 768 | 64 | 1 | 0.111 | 0.126 | 0.229 | 0.260 | 0.313 | 0.351 | 2.06x |
| 1,000 | 768 | 64 | 10 | 0.154 | 0.185 | 0.256 | 0.283 | 0.331 | 0.359 | 1.66x |
| 1,000 | 768 | 64 | 64 | 0.686 | 0.698 | 0.251 | 0.286 | 0.327 | 0.384 | 0.37x |
| 1,000 | 768 | 1024 | 1 | 0.605 | 0.790 | 0.448 | 0.477 | 0.633 | 0.691 | 0.74x |
| 1,000 | 768 | 1024 | 10 | 1.092 | 1.121 | 0.431 | 0.503 | 0.733 | 0.810 | 0.39x |
| 1,000 | 768 | 1024 | 64 | 7.220 | 7.307 | 0.402 | 0.430 | 0.742 | 0.799 | 0.06x |
| 10,000 | 768 | 1 | 1 | 0.124 | 0.135 | 0.279 | 0.312 | 0.338 | 0.388 | 2.26x |
| 10,000 | 768 | 1 | 10 | 0.143 | 0.169 | 0.313 | 0.425 | 0.374 | 0.408 | 2.18x |
| 10,000 | 768 | 1 | 64 | 0.377 | 0.390 | 0.317 | 0.420 | 0.405 | 0.444 | 0.84x |
| 10,000 | 768 | 64 | 1 | 0.489 | 0.614 | 0.382 | 0.412 | 0.484 | 0.519 | 0.78x |
| 10,000 | 768 | 64 | 10 | 0.726 | 0.848 | 0.416 | 0.442 | 0.551 | 0.625 | 0.57x |
| 10,000 | 768 | 64 | 64 | 4.895 | 4.970 | 0.352 | 0.394 | 0.551 | 0.795 | 0.07x |
| 10,000 | 768 | 1024 | 1 | 8.192 | 8.406 | 1.639 | 1.673 | 4.874 | 5.038 | 0.20x |
| 10,000 | 768 | 1024 | 10 | 8.807 | 8.974 | 1.655 | 1.690 | 5.256 | 5.520 | 0.19x |
| 10,000 | 768 | 1024 | 64 | 29.591 | 29.918 | 1.745 | 1.831 | 5.716 | 5.969 | 0.06x |
| 100,000 | 768 | 1 | 1 | 0.691 | 0.710 | 1.007 | 1.054 | 1.099 | 1.171 | 1.46x |
| 100,000 | 768 | 1 | 10 | 0.711 | 0.764 | 0.976 | 1.014 | 1.413 | 1.465 | 1.37x |
| 100,000 | 768 | 1 | 64 | 1.293 | 1.370 | 0.975 | 1.002 | 1.461 | 1.552 | 0.75x |
| 100,000 | 768 | 64 | 1 | 8.534 | 9.064 | 1.757 | 1.989 | 3.779 | 3.827 | 0.21x |
| 100,000 | 768 | 64 | 10 | 8.843 | 9.031 | 1.766 | 1.938 | 3.901 | 4.204 | 0.20x |
| 100,000 | 768 | 64 | 64 | 23.074 | 23.318 | 1.676 | 1.735 | 3.996 | 4.147 | 0.07x |
| 100,000 | 768 | 1024 | 1 | 91.202 | 96.850 | 15.445 | 16.342 | 49.385 | 50.283 | 0.17x |
| 100,000 | 768 | 1024 | 10 | 94.637 | 98.835 | 15.400 | 16.270 | 50.480 | 51.233 | 0.16x |
| 100,000 | 768 | 1024 | 64 | 179.747 | 182.267 | 15.451 | 16.174 | 51.373 | 52.252 | 0.09x |
| 1,000,000 | 768 | 1 | 1 | 6.349 | 6.433 | 13.467 | 13.773 | 13.078 | 13.676 | 2.12x |
| 1,000,000 | 768 | 1 | 10 | 6.434 | 6.510 | 13.392 | 13.771 | 11.734 | 11.940 | 2.08x |
| 1,000,000 | 768 | 1 | 64 | 7.668 | 7.958 | 13.390 | 13.813 | 11.873 | 12.047 | 1.75x |
| 1,000,000 | 768 | 64 | 1 | 87.083 | 88.302 | 15.423 | 15.832 | 39.690 | 40.050 | 0.18x |
| 1,000,000 | 768 | 64 | 10 | 88.422 | 89.271 | 15.473 | 15.908 | 40.321 | 40.672 | 0.17x |
| 1,000,000 | 768 | 64 | 64 | 123.240 | 124.150 | 15.601 | 16.070 | 40.223 | 40.779 | 0.13x |
| 1,000,000 | 768 | 1024 | 1 | 1197.968 | 1241.500 | 154.281 | 155.529 | 494.941 | 498.183 | 0.13x |
| 1,000,000 | 768 | 1024 | 10 | 1210.882 | 1240.714 | 156.298 | 157.732 | 504.195 | 505.345 | 0.13x |
| 1,000,000 | 768 | 1024 | 64 | 1415.214 | 1428.729 | 155.017 | 156.550 | 507.176 | 508.919 | 0.11x |
<!-- phase3-bench-table:end -->

**Deviations from the brief**
- No local GPU, so the kernel is compiled locally to PTX/cubin for sm_75 and sm_80 and run only on Kaggle. The `nvidia-cuda-nvcc-cu12` wheel has no `nvcc` driver and CUDA 12 headers fail on this box's glibc, so `scripts/install_nvcc.sh` unpacks pinned, hash-checked CUDA 13.2 packages instead. The gate needs `g++`.

**Gate:** `scripts/check_phase3.sh`. Phase 2 offline gate, compile for sm_75 and sm_80, pytest (CPU reference, argument checks), all correctness cases pass on the full grid, every result JSON carries the SHA-256 of the current `.cu`, the benchmark table matches `bench.json`, precision@10 present, secret scan.

```
bash scripts/compile_cuda.sh
bash cuda/kaggle/push.sh kernel && bash cuda/kaggle/push.sh wait && bash cuda/kaggle/push.sh output
python scripts/plot_bench.py
bash scripts/check_phase3.sh --offline
```

## Phase 4: Snowflake load and dbt marts

**What:** `ml/load_snowflake.py` loads one table, `RAW.SCORED_FILINGS`, from three sources: Phase 2 backtest predictions, the scored local stream (`ml/score_raw.py` over S3 `raw/`), and the Lambda's `scored/` rows. dbt builds `stg_scored_filings` (view), then the marts `filing_events`, `signal_thresholds` and `daily_signals`, with dbt tests. Marts are exported to `results/dbt/`. Row counts are in `results/phase4/load.json`.

**Design choices, and why**
- **Batch loads only.** A per-minute insert from Lambda would keep the warehouse awake around the clock and burn the credit monitor in under a day. Scored rows land in S3 and one `write_pandas` overwrite pushes them; reruns are idempotent.
- **One scoring module** (`ml/scoring.py`) used locally and in Lambda. 8-Ks get `event_type` from model (a); only 8-Ks with Item 2.02 get `eps_up_prob` from model (b); 10-Qs get `event_type='10-Q'` and NULL `eps_up_prob`, because neither model saw 10-Qs. Unit-tested in `tests/test_scoring.py`.
- **No in-sample rows:** task (a) train predictions are left out of RAW, because they would look better than the model really is.
- **No look-ahead in signals:** `signal_thresholds` for year Y uses only filings accepted in year Y-1. `daily_signals` gives +1/-1/0 per ET date and ticker from those prior-year 20th/80th percentiles. A dbt test enforces prior-year-only.
- **Independent recompute:** `scripts/recompute_daily_signals.py` rebuilds `daily_signals` in pandas from `filing_events.csv` and must match the export byte for byte.
- `dbt/profiles.yml` uses only `env_var()` and key-pair auth; the gate rejects literals.

**Deviations from the brief**
- FI_WH is an ADAPTIVE warehouse, not a standard XSMALL. It can't be suspended, so `scripts/sf_credits.py --suspend` accepts `ADAPTIVE_IDLE` (0 running, 0 queued). FI_MON is still attached. Credit readings are in `results/phase4/credits.json` and the results table.

**Gate:** `scripts/check_phase4.sh`. Phase 3 offline gate, pytest (scoring rules), `run_results.json` with 0 failures and at least 10 tests, `filing_events.csv` rows equal `load.json` after dedupe, pandas recompute equals `daily_signals.csv`, no literals in `profiles.yml`, credits at most 8, secret scan. Online also runs the credit check, `dbt test`, and confirms FI_WH idle.

```
bash scripts/phase4_build.sh            # cost guard, credits, load, dbt build, export (SKIP_LOAD=1 reuses RAW)
python scripts/recompute_daily_signals.py
bash scripts/check_phase4.sh --offline
```

## Phase 5: Lambda scorer and latency

**What:** a container Lambda `filing-intel-scorer` (1536 MB, 60 s timeout), fired once a minute by EventBridge rule `filing-intel-schedule` only during one bounded window. Each run polls the EDGAR feed, fetches header and text, scores with the int8 ONNX models and writes one gzip JSON row per filing to `s3://filing-intel-38d1bbd7/scored/`. Latency per filing is `scored_ts - edgar_accepted_ts`; median and p95 are in the results table (`results/phase5/latency.json`, rows in `latency_rows.csv`).

**Design choices, and why**
- **The Lambda polls EDGAR itself.** Redpanda runs on this laptop and Lambda can't reach it without a tunnel or an always-on host. Both use the same `stream/edgar_feed.py`.
- **No torch in Lambda.** ONNX Runtime + `tokenizers` only, same `ml/scoring.py` as Phase 4. `scripts/lambda_local.py parity` runs the image under the Lambda runtime emulator and compares 3 fixture filings with local scoring (`results/phase5/parity.json`).
- **Models baked into the image**, downloaded at build time with `HF_TOKEN` as a BuildKit secret mount (never in a layer or the Lambda env) and hash-checked against the Phase 2 manifest. Downloading at cold start would add seconds and put the token in the env.
- **1536 MB from a local benchmark** (`results/phase5/memory_bench.json`): it buys most of the speedup; 2048 MB costs a third more GB-seconds for little gain. ONNX Runtime pinned to 1 thread.
- **Immutable image tags** (git SHA + build-context hash); the deploy deletes every other image and checks the Lambda runs the pushed digest (`results/phase5/deploy.json`).
- **Caps per invocation** (25 filings, no new filing with under 20 s left), **overlap-safe writes** (`IfNoneMatch='*'`), and state in one S3 object (no DynamoDB).
- **AWS-bounded window.** The rule's cron has a year field and covers one weekday (2026-12-22, 13:00-23:59 UTC), and the Lambda's `DEADLINE_UTC` makes it disable its own rule. Nothing on this box has to stay alive for the spend to stop.

**What latency includes:** EDGAR's delay before the feed lists the filing, up to 60 s waiting for the next tick (the poll gap, `fetched_ts - feed_updated_ts`), queueing inside the invocation, any cold start, SEC fetches and scoring. It excludes the S3 PUT, the batch Snowflake load, and filings accepted before the window started (counted as `excluded_accepted_outside_window`).

**Deviations from the brief**
- The image is 415 MB in ECR, over the 400 MB target, because the int8 models keep fp32 embeddings for accuracy. Fixing it means re-quantizing and redoing the Phase 2 checks for 15 MB that change neither cost nor cold start much.
- The window is bounded in AWS (dated cron + `DEADLINE_UTC`), not by the local watchdog `scripts/latency_window.sh`, and runs a fixed window instead of "until 100 filings or 24 h". The first watchdog was killed by the build engine as a leftover process before the window began, so a local process can't be trusted to stop spend. `scripts/window_close.sh` disables the rule again, confirms DISABLED and records the window end.

**Gate:** `scripts/check_phase5.sh`. Phase 4 offline gate, pytest, at least 50 latency rows, median/p95 recomputed from `latency_rows.csv` to 1e-6, every row scored after acceptance and accepted inside the window, deploy/parity sanity, secret scan. Online also checks the rule is DISABLED, ECR holds exactly one image, and the Lambda runs that digest.

```
bash scripts/lambda_deploy.sh            # build, RIE parity, push, terraform apply, prune images
bash scripts/window_close.sh             # disable rule, confirm, write .state/window_done
export AWS_DEFAULT_REGION=$AWS_REGION    # pinned botocore reads only this
python scripts/latency_report.py
bash scripts/check_phase5.sh --offline
```

## Limitations

- **Latency is mostly the poll gap.** The Lambda polls every 60 s, so up to 60 s of every number is waiting for the next tick, and the poll gap is most of the median (see the results table). A push feed or a shorter poll would cut it; the model itself is fast.
- **The text model did not beat XGBoost on EPS direction.** Its AUC is lower than XGBoost's on the same rows and the DeLong 95% CI for the difference is entirely below zero. Late fusion of the two was not significantly better than XGBoost alone. See the results table and `results/phase2/metrics.json`.
- **Task (a) DistilBERT macro-F1 is below the TF-IDF baseline.** Accuracy is about the same; the gap comes from rare classes with only a handful of test rows.
- **GPU numbers are Kaggle T4 only.** There is no local GPU; nothing was measured on other cards.
- **Lambda latency comes from one weekday window of about 11 hours**, not weeks of traffic.
- **Snowflake trial ends around 2027-01-13.** The dbt results are exported to `results/dbt/` (`filing_events.csv`, `daily_signals.csv`, `run_results.json`), so the repo keeps its evidence after the account goes away.
- **ECR image is 415 MB**, over the 400 MB target (see Phase 5).

## Cost

The last readings are in `results/phase6/final_spend.json`, written by `scripts/final_spend.sh` (it runs `scripts/cost_guard.sh` and `scripts/sf_credits.py`, and confirms the rule is DISABLED and ECR holds one image), and are shown in the results table.

Guards: AWS stops at $5 total (`cost_guard.sh`, at most one Cost Explorer call per UTC day, since each call is billed); Snowflake stops above 8 credits (`sf_credits.py`, against the FI_MON monitor). AWS stays on the Free plan and uses only Lambda, S3, ECR, CloudWatch logs and EventBridge rules. Training, CUDA work and Kafka never touch AWS.

## Checks

```
bash scripts/check_all.sh      # or: make check-all
```

This runs `check_phase1.sh` through `check_phase5.sh` with `--offline`, then `check_phase6.sh`. Every gate also supports `--offline` (committed artifacts and unit tests only, no AWS/Snowflake/Kaggle calls) and `--self-test` (plants known breaks in a temp copy and passes only if each one is caught). Each gate calls the previous one with `--offline` first.

`check_phase6.sh` checks that:
- the README numbers block equals a fresh render by `scripts/readme_numbers.py`,
- every VERIFIED fact in `RESUME_FACTS.md` traces to its JSON key,
- the README has a mermaid diagram and no unfinished-work markers,
- a secret scan over the full git history is clean.

Design notes for Phase 6:
- **Numbers are generated, not typed.** `scripts/readme_numbers.py` holds one list of (label, file, key, writer script) and prints each value exactly as committed, so a rerun is byte-identical and a stale number fails the gate. List items are picked by their fields (`rows[N=1000000,k=10,...]`), not by position, so reordering a results file can't silently swap a number.
- **RESUME_FACTS.md is machine-checked.** Each VERIFIED line cites `file:key` pairs and a check command; every standalone number in the claim must equal one of the cited values rounded to the digits printed (`97%` means value x 100). Form names like 8-K and anything in backticks are treated as names, not claims.
- **`check_all.sh` is slow on purpose** (each gate re-runs its predecessors offline, so Phase 1 runs several times). It favours "each gate stands alone" over speed.

## Teardown

`make destroy` (`infra/destroy.sh`) removes the Lambda, schedule, ECR repo, log group and IAM role, empties `raw/` and `scored/`, and keeps the bucket unless `DESTROY_BUCKET=1`. It was tested once in Phase 1 (destroy, then recreate; `results/phase1/destroy_test.log`). It runs only when Krish asks, and was not run at the end of the project.

## Phase 7: RAG over filings, single-pass vs LangGraph

Ask a question about a company's 8-Ks or reported numbers; get an answer where every claim cites a filing section (`<accession>#<section>#<n>`) or an XBRL fact (`xbrl:<cik>:<concept>:<start>:<end>:<accn>`). Code in `rag/`.

```
START -> router -> retriever -> analyst -> fact_checker -> critic --(clean)--> END
                       ^            ^                         |
                       |            +------(rewrite)----------+   max 3 retries, then flagged claims are dropped
                       +---------------(widen to "both")------+   once, when the flags say "missing evidence"
```

- **router** (`rag/graph.py`): one LLM call picks `xbrl`, `text` or `both`. A question that names a filing ("in its 8-K filed on ...") goes to that filing's text.
- **retriever** (`rag/retriever.py`): stage 1 picks 3 filings for the named company near the named date using the **existing Phase 2 event-type embeddings** and the **Phase 3 cosine top-k contract**. Stage 2 ranks those filings' section chunks with `text-embedding-3-small` and the same top-k. XBRL facts come from the companyfacts lake (`rag/xbrl.py`). There's no GPU on the dev box, so the eval ran the kernel's bit-compatible CPU reference. Every top-k call the graph made is logged and replayed through the CUDA kernel on a Kaggle T4 (`cuda/kaggle/rag_replay.sh`, result in `results/phase7/rag_replay.json`).
- **analyst**: answers only from the retrieved context and splits the answer into claims, each with citation ids copied from the context. If the context lacks the answer, it says "not found".
- **fact_checker** (`rag/factcheck.py`): deterministic checks first (every citation must be a retrieved id, and every number must appear in a cited source or XBRL value), then one LLM entailment call.
- **critic**: no flags ends the run. Flags go back to the analyst with the objections, or to the retriever once (widened to `both`) when the evidence is missing. After 3 retries, claims that are still flagged are dropped.

**Eval** (`python -m rag.eval --system both && python -m rag.eval --compare`): the same frozen 50 questions (`results/phase7/questions.jsonl`, built by `rag/questions.py`: 20 XBRL, 20 text, 10 both). Gold answers come from data, not model opinion. XBRL gold is the fact value; text gold is a span copied verbatim from the source chunk. Both systems use `gpt-4.1-mini` with the same analyst prompt, so the difference is the architecture. Numeric answers are graded by parsing numbers; free-text answers by a `gpt-4.1` judge (its cost is reported separately and not added to the systems' cost). An answer's citations count as correct only if every claim has a citation, no cited id is outside what the system retrieved, and every gold source is cited (both the fact and the press release for `both` questions). Questions run one at a time, so latency is wall-clock per question. Results: `results/phase7/{single_pass,graph}_summary.json`, per-question rows in `*_results.jsonl`, deltas in `comparison.json`, and the numbers in RESUME_FACTS.md.

What it showed: the graph matched single-pass on answer accuracy and cited better, at about 2x the median latency and a somewhat higher cost per question. The fact-checker and critic catch citation mistakes; they don't find answers that retrieval missed. The first graph run scored lower (0.72 answer accuracy) because the router sent 13 of 20 text questions to XBRL only. The router prompt was fixed, and both systems were rerun from scratch for the committed numbers (BUILDLOG.md, 2026-12-23).

Gate: `bash scripts/check_phase7.sh` (`--offline` skips the AWS rule check). It recomputes both summaries from the per-question rows, checks the question-file hash, checks that comparison.json matches the summaries, and checks that RESUME_FACTS cites all four metrics for both systems. It also runs the RAG unit tests and a self-test with 4 planted breaks.

## Next

- Larger, harder question set (multi-filing comparisons) where the critic loop has more to do.
- Run the retriever on a GPU host so the CUDA kernel is in the timed path, not only replayed.

## Links

- [RESUME_FACTS.md](RESUME_FACTS.md): resume claims, VERIFIED or UNVERIFIED, each tied to a results key.
- [PLAN.md](PLAN.md): architecture and design decisions.

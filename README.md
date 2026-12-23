# filing-intel

Live SEC 8-K/10-Q stream → text models → Snowflake marts, on a $0 budget.
Architecture and the per-phase plan are in [PLAN.md](PLAN.md). This README covers what is built so far, why it was built that way, and where it differs from the plan.

## Status

| Phase | State |
| --- | --- |
| 1: local Redpanda stream → S3, Terraform, tested `make destroy` | Done. A 5-minute live run wrote 139/139 filings to S3 (`results/phase1/stream_run.json`); destroy-and-recreate log in `results/phase1/destroy_test.log`. |
| 2: 8-K text dataset, DistilBERT on Kaggle GPU vs XGBoost | Done. Models trained on Kaggle GPU (1.18 h), every metric recomputed locally, int8 ONNX models in the private HF repo `k21december/filing-intel-models` with matching SHA-256; `bash scripts/check_phase2.sh` passes. |
| 3: CUDA cosine top-k kernel, correctness vs torch, Kaggle T4 benchmark | Done. 158/158 correctness cases pass on a Tesla T4; kernel beats torch for one query (1.37-3.1x at k<=10) and loses for batches; neighbour precision@10 0.928 vs 0.334 chance. `bash scripts/check_phase3.sh` passes. |
| 4: Snowflake RAW load, dbt staging → marts with tests | Done. 21,125 rows (21,026 filings) in `RAW.SCORED_FILINGS`; `dbt build` 26/26 nodes pass, 22 of them tests (`results/dbt/run_results.json`); marts exported to `results/dbt/` and an independent pandas recompute of `daily_signals` matches exactly (20,979 rows); FI_MON at 0.06 of 8 credits. `bash scripts/check_phase4.sh` passes. |
| 5: Lambda scorer on a bounded schedule, EDGAR-to-scored-row latency | Done. Window 2026-12-22 13:00-23:55 UTC (10.9 h), rule now DISABLED. 203 live filings scored; latency median 65.7 s, p95 96.1 s (`results/phase5/latency.json`, rows in `latency_rows.csv`). 97% of it is the poll gap (fetched_ts - feed_updated_ts). 655 invocations, 7 cold starts (median 5.96 s incl. 0.51 s init), warm median 2.3 s, ~4110 GB-s. AWS cost $0.00. Gate: `bash scripts/check_phase5.sh`. |

## Phase 1: local stream to S3

```
EDGAR atom feed (8-K, 10-Q; every 60 s)
   │  stream/edgar_feed.py   (shared with the Phase 5 Lambda)
   v
stream/producer.py ── JSON keyed by accession ──> Redpanda topic filings.v1 (3 partitions)
                                                      │ consumer group filing-intel-s3
                                                      v
                                           stream/consumer.py: fetch text, gzip
                                                      │ commit offset after the put
                                                      v
                      s3://filing-intel-38d1bbd7/raw/{form}/{yyyy}/{mm}/{dd}/{accession}.txt.gz
                      (metadata accepted_ts; lifecycle deletes raw/ after 30 days)
```

### Design choices, and why

- **Redpanda instead of Kafka + ZooKeeper.** It speaks the same Kafka API, runs as one container and starts in seconds. It is pinned to `v26.3.2` in dev-container mode with 1 core and 1 GB. Kafka only runs locally, because MSK costs money and stays on all the time.
- **confluent-kafka (2.16.2) instead of kafka-python.** It wraps librdkafka, which is maintained and supports the idempotent producer (`enable.idempotence`, `acks=all`). That stops broker retries from writing duplicate messages.
- **One shared EDGAR module** (`stream/edgar_feed.py`). The local producer and the Phase 5 Lambda parse the feed the same way. It holds the SEC User-Agent constant and one token-bucket limiter per process at 8 req/s with burst 1, so the worst one-second window is 9 requests, under SEC's cap of 10. It backs off on 403, 429 and 5xx.
- **Feed parsing.** EDGAR's `type=8-K` filter matches by prefix and returns forms like 8-K12B, so a strict allowlist keeps only 8-K, 8-K/A, 10-Q and 10-Q/A. A filing shows up once per party (Filer, Subject...), and the parser keeps the first entry for each accession.
- **Dedup in the producer.** A bounded LRU of the last 5,000 accessions is saved atomically to `.state/producer_seen.json`, so a restart doesn't re-publish the ~200 filings the feed still lists. An accession is marked seen only after the broker acks it. A failed delivery gets retried on the next poll instead of being lost.
- **At-least-once consumer.** Auto-commit is off. The consumer commits the offset only after S3 accepts the object. If it crashes between the put and the commit, the event is processed again and writes the same S3 key, so the end state is identical (idempotent). An event that fails 3 times is written to `.state/consumer_failed.jsonl` and skipped, so one bad filing can't block its partition.
- **What text gets stored.** The primary document plus any EX-99 exhibits, with HTML stripped to text. 8-K earnings numbers usually sit in the EX-99.1 press release, not the 8-K cover page. The full `.txt` submission was not used because it carries uuencoded images and XBRL, which would mostly be noise. Inline-XBRL hidden headers (`ix:header`) are dropped.
- **Acceptance time.** `ACCEPTANCE-DATETIME` comes from the filing's `.hdr.sgml`. It is US Eastern, gets converted to UTC with `zoneinfo` (so daylight saving is handled), and is stored as S3 metadata `accepted_ts`. Phase 5 latency starts from this timestamp.

### Deviations from the brief (and why)

- **Amendment paths:** `8-K/A` goes to `raw/8-K_A/...`, not `raw/8-K/A/...`. A `/` in the form name would add a fake path level.
- **Date folders are UTC acceptance dates.** A filing accepted at 19:48 ET on Dec 14 lands under `2026/12/15`. UTC matches every other timestamp in the project.
- **Two Terraform roots instead of one:** `infra/bucket` (S3 bucket, public-access block, SSE-S3, lifecycle) and `infra/app` (ECR, IAM role, log group, Lambda, schedule). `make destroy` empties `raw/` and `scored/` and destroys `app` but keeps the bucket, unless you run `make destroy DESTROY_BUCKET=1`. The IAM policy is scoped to this one bucket name, so if the bucket were deleted and the name taken, or bucket creation weren't allowed, the bot would lose its only bucket. Compute can always be rebuilt; the bucket name might not come back.
- **Lambda bootstrap:** on a fresh account `make up` applies `infra/app` twice (the first pass is skipped once the image exists, so reruns never delete the Lambda). First with `create_lambda=false`, which creates the ECR repo. Then it builds and pushes the placeholder image (`infra/placeholder`, AWS Lambda Python 3.12 base pinned by date tag), and then it creates the Lambda, the EventBridge target and the invoke permission. A container Lambda can't be created before its image exists.

### Infra details

- Every resource gets `project=filing-intel` through the provider's `default_tags`. AWS provider is pinned to `= 6.27.0` and Terraform to `~> 1.9.0` (1.9.8 in `~/bin`). Lock files are committed; state stays local and git-ignored.
- ECR: scan on push. The lifecycle policy expires untagged images after 1 day and keeps only the newest image.
- Lambda `filing-intel-scorer`: 1536 MB since Phase 5 (512 MB with the placeholder), 60 s timeout, async retries 0, logs to `/aws/lambda/filing-intel-scorer` with 7-day retention. The role may only write logs to `/aws/lambda/filing-intel*` and get/put objects in the bucket.
- EventBridge rule `filing-intel-schedule` is `rate(1 minute)` and is created **DISABLED**. It only gets enabled for the Phase 5 latency window.
- **Deviation: no reserved concurrency.** PLAN.md asked for reserved concurrency 1. This account's Lambda concurrency limit is 10 and AWS always keeps 10 unreserved, so AWS rejects any reservation. Overlap stays small anyway, because the rule fires once a minute and the timeout is 60 s, and a failed run is not retried (`maximum_retry_attempts = 0`); the next tick covers it.
- **Deviation: log group via scoped CLI calls, not `aws_cloudwatch_log_group`.** The bot's IAM policy denies `logs:DescribeLogGroups` (an account-wide call that can't be scoped to a name), and the Terraform provider uses it to read a log group back. So `infra/app` creates and deletes the group in a `terraform_data` resource with create/destroy provisioners that only call `create-log-group`, `tag-log-group`, `put-retention-policy` and `delete-log-group` on that one name. Terraform still owns its lifecycle (`make destroy` removes it). The cost is that `terraform plan` can't spot drift on it, so the gate checks its `project` tag directly.
- **SSE-C blocked explicitly.** AWS now blocks SSE-C (customer-provided keys) on buckets by default. The config states `blocked_encryption_types = ["SSE-C"]` so `terraform plan` shows no drift.
- **Deviation: the IAM role is deleted by the CLI, not Terraform.** The provider's role delete first calls `iam:ListInstanceProfilesForRole`, which the bot may not call, so the first real `make destroy` failed on the role after removing everything else (see attempt 1 in `results/phase1/destroy_test.log`). `infra/destroy.sh` now drops the role from Terraform state, lets Terraform destroy the rest (including the role's inline policy), then runs `aws iam delete-role`. `infra/up.sh` re-imports the role if a half-finished destroy left it behind. For the same kind of reason the gate reads the role's tags with `iam:GetRole` (allowed) instead of `iam:ListRoleTags` (denied).
- **One command for the live run: `scripts/stream_run.sh` (`make live`).** It starts the broker, runs producer + consumer against the live EDGAR feed for 5 minutes (`MINUTES=`), writes `results/phase1/stream_run.json`, and stops everything (a trap tears the broker down even on Ctrl-C or `timeout`). Broker choice: Docker Redpanda if `docker info` works (plain or passwordless `sudo`), else Apache Kafka 3.9.1 in KRaft mode as a plain Java process (downloaded once to `~/tools`). Both speak the same Kafka API, so producer and consumer don't change. The JSON records which broker ran. The Kafka path was tested with a 1-minute run (28 filings to S3). The committed result is from Redpanda.
- **Each measured run starts with an empty dedupe file** (`PRODUCER_SEEN` points at a temp file). Without it, accessions saved by earlier runs are skipped, and a quiet 5-minute window publishes nothing (one run did exactly that). So the first poll pushes the whole current feed (about 139 filings) through Kafka to S3. Re-puts are harmless: the S3 key is the accession number, so a second put overwrites the same object. The everyday `make produce` still uses the persistent `.state/producer_seen.json`.
- **What the latency numbers in `stream_run.json` mean.** `median_publish_to_s3_s` is producer publish -> S3 put, measured on the host-wide monotonic clock. The consumer works serially, so in a run that opens with a 139-filing burst this number is mostly queueing (139 x ~0.5-0.7 s per EDGAR fetch). `median_latency_s` is EDGAR acceptance -> S3 put. It counts only filings accepted *during* the run, because older ones measure backlog rather than the pipeline. It is null when no new filing arrived in the 5 minutes (`latency_n` gives the count). The real acceptance-to-scored-row latency is Phase 5's job.
- **This sandbox sometimes pauses every process for minutes.** A plain `date` heartbeat loop showed a 226 s gap. One run took 25 wall-clock minutes for 5 monotonic minutes, and two Redpanda runs were killed by `timeout 9m` mid-pause. That's why run length uses `time.monotonic()` and the JSON has `pause_s` (wall minus monotonic). A run with `pause_s` well above 0 has wall-clock latencies inflated by the pause and shouldn't be quoted. The committed run has `pause_s` ≈ 0.
- `make destroy` refuses to run (exit 4, "STOP: ping Krish") if the bucket has any object outside `raw/` and `scored/`.

### Gate: `scripts/check_phase1.sh`

| Mode | Checks |
| --- | --- |
| `--offline` | pytest; every fixture feed yields only allowed forms (the gate keeps its own literal allowlist, so a code regression can't widen both); `terraform validate` on both roots; `stream_run.json` has ≥1 event and ≥1 object; the destroy log shows all 5 resources present → absent → present with both make commands exiting 0; secret scan; self-test |
| default (online) | the above, plus `terraform plan -detailed-exitcode` with no drift on both roots; lifecycle rule (raw/, 30 days); full public-access block; `project` tag on bucket, Lambda, ECR, log group, rule and role; rule DISABLED; sampled objects under `raw/8-K` and `raw/10-Q` are gzip and decompress to filing text |
| `--self-test` | copies the repo to a temp dir and plants 5 breaks: a 4/A fixture with the form filter regressed, a non-gzip object, `objects_written: 0`, a destroy log missing the ECR repo, and a fake AKIA key in a tracked file. It passes only if every break fails the gate with the expected reason. Current result: **5/5 caught**. |

Secret scan: `git grep` for `AKIA…`, private-key PEM headers, and the literal values of `KAGGLE_KEY`/`HF_TOKEN` when those are set.

### Commands

```
make venv            # .venv from requirements.txt (pinned)
make test            # pytest (fixtures only, no network)
make stream-up       # Redpanda + topic filings.v1 (sudo docker; DOCKER= to override)
make produce / make consume
make live            # = timeout 9m bash scripts/stream_run.sh: broker up, 5-min live run -> results/phase1/stream_run.json, broker down
make up / make destroy
bash scripts/check_phase1.sh [--offline|--self-test]
bash scripts/cost_guard.sh    # AWS cost, at most one CE call per UTC day
```

## Phase 2: 8-K text models vs XGBoost

Two DistilBERT fine-tunes on 8-K text, trained on a Kaggle T4 GPU. Every number below is recomputed locally with sklearn (`ml/metrics.py`) from the committed per-row predictions in `results/phase2/*.csv.gz`. The source of truth is `results/phase2/metrics.json`, and the gate re-derives it to 1e-6.

### Results

| Task | Text model (DistilBERT) | Comparison | Verdict |
| --- | --- | --- | --- |
| (a) 8-K event type, 9 classes, test 2024-2026, n=2,191 | macro-F1 **0.741**, accuracy 0.951 | TF-IDF + logistic regression: macro-F1 **0.803**, accuracy 0.950 | **Loses on macro-F1.** It ties on accuracy. The gap is entirely the two tiny classes, 2.03 (7 test rows, F1 0.00 vs 0.44) and 9.01-only (8 rows, 0.47 vs 0.67). |
| (b) YoY EPS direction, walk-forward 2015-2026, n=19,338 | AUC **0.612**, accuracy 0.615, F1 0.721 | XGBoost `p_model` on the *same* 19,338 rows: AUC **0.652**, accuracy 0.644, F1 0.739 | **Loses.** AUC difference −0.039, DeLong 95% CI [−0.048, −0.030]. |
| (b) late fusion: logistic on [XGBoost prob, text prob], fit walk-forward | AUC **0.653** (n=17,607) | XGBoost on those rows: 0.650 | **Tie.** +0.003, 95% CI [−0.001, +0.006] includes 0. |
| (b) *leaky ceiling* (NOT a result) | AUC 0.817 (n=8,597) | | This model is fed the release at `cutoff_ts`, which prints the EPS being predicted. It shows how big the leakage trap is. It is never used as a headline number. |

The honest summary: last quarter's earnings release alone predicts next quarter's YoY EPS direction better than chance (0.61), but worse than the XGBoost fundamentals model (0.65). Adding it to XGBoost doesn't measurably help. The leaky ceiling (0.82) is why the leakage rule matters: a careless join would have reported "text beats XGBoost by 0.17".

### How the data is built, and why

- **Labels and split** come from `sec-earnings-pipeline/results/predictions.csv`. It is copied to `data/`, and its SHA-256 is in `results/phase2/inputs_manifest.json`. The gate re-hashes it.
- **Fetching** (`ml/fetch_8k.py`) reads each CIK's EDGAR submissions JSON plus its older `files` pages. It downloads each filing's full-submission `.txt` (one request instead of three), takes the 8-K body and EX-99.1 from it, strips the HTML and caches gzip text with a resumable manifest. It runs at ≤8 req/s through a shared token bucket, with the SEC User-Agent. Failures are logged; each request is retried at most twice.
- **Leakage rule (task b).** The input is the company's most recent *earlier* Item 2.02 release (last quarter's), truncated to 512 tokens. Every row stores the source accession and `src_accepted_ts`. The gate re-checks `src_accepted_ts < cutoff_ts` on all 19,338 rows (0 violations). This also matches the live use in Phases 4-5: a new release is scored as a forecast of the *next* quarter, whose EPS isn't public yet.
- **Walk-forward (task b).** It retrains every 3 years to fit the GPU budget. The models are `text_2015`, `text_2018`, `text_2021` and `text_2024`, and each scores its own year plus the next two. A model scoring year Y trains only on rows with `test_year < Y` (labels before Jan 1 of Y). Rows with `period_end` before 2015 (`test_year` 2014, 1,382 rows) are used as history for training only. Validation is the last 15% of each training window by time, used for early stopping. `results/phase2/folds.json` lists every fold's train and scored years, and the gate asserts that no fold trains on its scored year or later. Retraining every 3 years means the later years in a block use a slightly staler model than XGBoost's yearly retrain did, a small handicap for text.
- **Task (a) labels.** The primary item is the first item in EDGAR's `items` field that isn't 9.01. A filing whose only item is 9.01 is "9.01-only". Item codes outside the top 8 by frequency become "other". `Item x.xx` headers and the official item titles are masked with a regex (`ml/masking.py`, unit-tested), so the model can't just read the answer off the header. The gate checks 200 sampled training texts for unmasked headers.
- **Task (a) split** is by acceptance year: train ≤2022, val 2023, test 2024-2026.

### Training (Kaggle)

- distilbert-base-uncased, max_len 512, fp16, lr 3e-5, up to 3 epochs with early stopping on validation. The kernels are in `ml/kaggle/`, and the data goes up as a private Kaggle dataset holding only text and labels.
- GPU time: **1.18 h** total, including the superseded and failed runs (`results/phase2/gpu_time.json`), well under the 6 h cap. Training never runs locally. The kernel refuses to start without a GPU.
- Embeddings for Phase 3: the mean-pooled last hidden state of the task (a) model, float16 `[N, 768]` plus an index CSV. They are in `data/kaggle_out/a/` (git-ignored).

### int8 ONNX models

The models are exported locally from the fine-tuned fp16 weights (`ml/export_onnx.py`), then quantized with onnxruntime `quantize_dynamic`: MatMul weights only, per output channel, full 8-bit range. Embeddings and LayerNorm stay fp32.

- The first attempt quantized inside Kaggle with defaults (per-tensor, every op). That model agreed with the GPU on only 43% of event-type predictions, so the export moved local and the settings were compared on real test rows.
- `ml/onnx_check.py` scores 1,000 test rows per task on CPU against the GPU predictions (`results/phase2/onnx_check.json`). Event type: argmax agrees on 94.8% of rows, accuracy 0.888 vs 0.917 on GPU. EPS direction: the probabilities correlate with GPU at 0.946, AUC 0.629 vs 0.631. The gate requires agreement ≥ 0.90, an accuracy drop ≤ 0.05, correlation ≥ 0.90 and |ΔAUC| ≤ 0.02.
- An earlier 80-row check gave AUC 0.695 and then 0.632 on the same file. At 80 rows the AUC noise is about ±0.06, so the check now uses 1,000 rows (about 2 minutes on an idle 8-core CPU).

### Deviations from the brief (and why)

- **Task (a) size: 11,511 filings, not ~60k.** The sample was cut to 30k to halve download and GPU time. Training ran on the 11,511 sampled filings whose text had finished downloading by then (8,582 train / 738 val / 2,191 test). More data would mostly help the rare classes (2.03, 9.01-only), which is exactly where DistilBERT lost to TF-IDF.
- **Retraining every 3 years**, not every year (the brief allows 2 or 3), to keep GPU time bounded.
- **The ONNX export runs locally from Kaggle-trained weights**, not inside the kernel, for the int8 accuracy reason above. Training itself stays on the GPU.

### Phase 2: model upload

The two int8 models and the tokenizer live in the private HF repo `k21december/filing-intel-models`, uploaded with `python -m ml.upload_hf` (HF API, not git). `results/phase2/models_manifest.json` records each file's SHA-256 and size and sets `hf_uploaded: true`. The online gate re-reads the remote LFS hashes and checks that the repo is still private. The first attempt failed with a 403 because the token was read-only; a write-scoped token fixed it, with no retraining.

### Gate: `scripts/check_phase2.sh`

`--offline` runs the Phase 1 gate (offline) and pytest. It then recomputes `metrics.json` from the committed per-row CSVs (tolerance 1e-6, including XGBoost on the same rows from `p_model`), re-hashes the inputs and re-checks leakage on every row. It also checks the fold manifest, that all task (a) classes are present and that the int8 agreement thresholds hold, and runs a secret scan. The default (online) mode also verifies the private HF repo. `--self-test` plants four breaks: a source release at exactly `cutoff_ts`, a fold that trains on its own year, the AUC nudged by 1e-4, and an unmasked `Item 2.02`. It passes only if all four are caught.

```
python -m ml.metrics            # recompute results/phase2/metrics.json from per-row predictions
python -m ml.onnx_check         # int8 vs GPU agreement, 1,000 rows/task
python -m ml.upload_hf          # needs a write-scoped HF_TOKEN
bash scripts/check_phase2.sh --offline   # or no flag for the online check
```

## Phase 3: CUDA cosine top-k kernel

The question it answers: *which past 8-Ks read most like this one?* Given L2-normalised filing embeddings `X [N, D]` (fp16 or fp32) and queries `Q [M, D]`, `filing_topk.cosine_topk(Q, X, k)` returns the top-k scores and corpus indices per query (k <= 64). It is an offline retrieval tool. It is **not** on the Lambda path: Lambda has no GPU, and the Phase 5 latency number does not include retrieval.

### Kernel design (`cuda/topk_cosine.cu`)

Three kernels, launched by `cuda/binding.cpp` (a `torch.utils.cpp_extension` wrapper):

1. **`l2_normalize_kernel`**: one warp per row, fp32 math, same `max(norm, 1e-12)` eps as `torch.nn.functional.normalize`. Queries are normalised on every call; the corpus is expected to be normalised once up front.
2. **`tile_topk_kernel`**: grid = (corpus tile, query group). A block keeps a small group of queries (QB = 8/4/2/1, picked to fit 48 KB of shared memory) in shared memory. Each of the 4 warps takes 4 consecutive corpus rows at a time and reads them with 4-wide vector loads (`2 x half2` for fp16, `float4` for fp32), so each query value read from shared memory is reused for 4 rows. The QB x 4 partial dot products are reduced with `__shfl_xor_sync`. Lane `qb` then inserts the 4 scores into a sorted top-k list in shared memory owned by (warp, query). At the end of the tile the 4 warp lists for each query are merged into one list per tile.
3. **`merge_topk_kernel`**: one block per query, k rounds of block-wide argmax over the heads of the per-tile lists (each already sorted), giving the final top-k.

The point of fusing: the N x M score matrix never goes to global memory. Only `tiles x k` candidates per query do.

Edge cases: N not a multiple of the tile size (the last tile is ragged and bounds-checked); `k > N` (clamped, returns `min(k, N)` columns, where `torch.topk` would raise); D not a multiple of 4 or a misaligned X (falls back to scalar loads); bad shapes/dtypes/devices raise `ValueError` in `cuda/filing_topk.py` before anything launches. **Tie order:** equal scores are ordered by smaller corpus index first, everywhere (warp insertion is strict and rows arrive in ascending order; both merges compare `(score desc, index asc)`). The numpy CPU reference in the same file uses the same order.

### Local compile (no GPU here)

`scripts/compile_cuda.sh` compiles the `.cu` to PTX and cubin for `sm_75` (T4) and `sm_80` (A100) with `-Xptxas -v`. **Deviation from the plan:** the plan said to pip-install `nvidia-cuda-nvcc-cu12`. That wheel ships `ptxas` but not the `nvcc` driver, so it cannot compile a `.cu`. And CUDA 12.x headers fail against this box's glibc 2.41 (Debian 13). `scripts/install_nvcc.sh` therefore downloads pinned CUDA 13.2 `.deb`s from NVIDIA's debian13 repo, checks each SHA-256 against the repo's `Packages` index, and unpacks them into `~/tools/cuda-13.2` with `dpkg -x` (no root, no apt sources changed). CUDA 13 still targets sm_75 and sm_80.

### Kaggle run (`cuda/kaggle/`)

`cuda/kaggle/push.sh kernel` renders `run_kaggle.py` with the exact bytes of the kernel sources embedded, so the SHA-256 the run reports is the hash of what it compiled, and pushes a private GPU kernel. That kernel mounts the Phase 2 embeddings, builds the extension with `load_inline` and writes three JSONs. `push.sh wait` polls with a time limit and `push.sh output` downloads them into `results/phase3/`. Every JSON carries `cu_sha256`, the GPU name and the torch/CUDA versions. The gate rejects results whose hash does not match the current `.cu`.

**Correctness** (`results/phase3/correctness.json`): every combination of N in {1e3, 1e4, 1e5, 1e6}, D in {384, 768}, k in {1, 10, 64}, M in {1, 64, 1024}, in fp16 and fp32, plus the real embeddings (8,582 train rows x 2,191 test queries) and planted-tie cases: 158 cases, all pass on a Tesla T4. The reference is torch `normalize(Q) @ X.T` then `torch.topk`. A row passes if the index sets match exactly, or if they differ only among scores within 1e-3 (fp16) / 1e-5 (fp32) of the k-th score. Max abs score error is recorded per case; the worst over all 158 is 2.7e-7.

**Benchmark** (`results/phase3/bench.json`, rendered by `python scripts/plot_bench.py` into `results/phase3/bench.png` and the table below): fp16 corpus, CUDA events, 10 warm-up + 50 timed runs, median and p95 ms. All three methods include query normalisation. Baselines are torch (fp16 cuBLAS GEMM + `torch.topk`) and faiss-gpu 1.14.1 `GpuIndexFlatIP` with fp16 storage (it installed on Kaggle).

Where each one wins, honestly:
- **One query (M=1), k<=10: the kernel wins**, 1.37x to 3.1x faster than torch at every N, e.g. 6.4 ms vs 13.4 ms over 1M x 768. With one query the job is memory-bound. The kernel streams X once and keeps the top-k on chip; torch writes an N-length score vector and then runs a separate top-k pass over it.
- **Batches (M=64, M=1024): torch wins, by 4-9x at N >= 100k.** cuBLAS turns a batch into a tensor-core GEMM. My kernel does dot products on CUDA cores with shuffle reductions, so at large M it is compute-bound and far behind. A tiled tensor-core (WMMA) GEMM with a fused top-k epilogue would be the next step; I did not build it.
- **k=64 is the kernel's weak spot.** Insertion into a sorted list costs O(k) per accepted candidate, and with 64 slots most candidates get accepted early in each tile. torch's top-k does not care much about k.
- faiss sits between the two for batches and is close to torch for M=1.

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

### Neighbours (`scripts/neighbors.py`, `results/phase3/neighbors.json`)

Run in the same Kaggle kernel: every task (a) test 8-K (2,191) is a query against the train-split corpus (8,582), k=10, using the kernel. **Precision@10** (share of the 10 neighbours with the query's event type) is **0.928**, against a chance baseline of **0.334** (the sum of squared class shares on the train split, the expected agreement for random neighbours). Torch gives the same 0.928, and 99.86% of neighbour sets are identical to torch's; the rest differ only on ties. Weak classes are 2.03 (0.157) and 9.01-only (0.363), the same small classes that hurt the Phase 2 classifier. Caveat: the embeddings come from the task (a) classifier fine-tuned on these train labels, so high event-type agreement is partly built in. This shows the kernel retrieves sensible neighbours; it does not prove the embeddings are good general-purpose filing representations.

### Gate: `scripts/check_phase3.sh`

Runs `check_phase2.sh --offline` first, then: `compile_cuda.sh` for sm_75 and sm_80, pytest (CPU reference and argument validation, no GPU), all correctness cases pass and cover the full grid, `cu_sha256` in all three JSONs equals `sha256(cuda/topk_cosine.cu)`, bench rows have median and p95 and a GPU name, the README table above matches `bench.json` character for character, `neighbors.json` has precision@10 and baseline, and a secret scan. `--offline` skips the Kaggle status call. `--self-test` plants a `.cu` edit after the run, a correctness case with mismatched indices, a changed README table cell and a `.cu` with a syntax error, and passes only if all four are caught.

```
bash scripts/compile_cuda.sh               # PTX + cubin for sm_75/sm_80, no GPU needed
bash cuda/kaggle/push.sh kernel && bash cuda/kaggle/push.sh wait && bash cuda/kaggle/push.sh output
python scripts/plot_bench.py               # bench.png + README table from bench.json
bash scripts/check_phase3.sh --offline
```


## Phase 4: Snowflake load and dbt marts

### Pipeline

```
results/phase2 predictions ─┐
S3 raw/ (stream, 200 objs) ─┼─ ml/score_raw.py ─┐
S3 scored/ (Phase 5 Lambda) ┘                   ├─ ml/load_snowflake.py ─► RAW.SCORED_FILINGS
                                                 │   (one write_pandas, overwrite)
dbt (ANALYTICS): stg_scored_filings (view) ─► filing_events, signal_thresholds, daily_signals (tables)
                 └─ scripts/export_dbt.py ─► results/dbt/*.csv, run_results.json, results/phase4/credits.json
```

`bash scripts/phase4_build.sh` runs all of it: cost guard, credit check, load, credit check, `dbt build`, export, then FI_WH idle check.

### Scoring live filings (`ml/scoring.py`, `ml/score_raw.py`)

- `score(text, form, items)` runs the Phase 2 int8 ONNX models with onnxruntime + tokenizers (no torch). The item headers get masked exactly as in Phase 2, through the same `ml.masking` functions. Rules, unit-tested in `tests/test_scoring.py`: an 8-K/8-K/A gets `event_type` from model (a). It gets `eps_up_prob` from model (b) only if its items include 2.02, and the value means P(next reported quarter has YoY diluted EPS up). A 10-Q/10-Q/A gets `event_type='10-Q'` and a NULL `eps_up_prob`, because neither model was trained on 10-Qs.
- `score_raw.py` reads every object left under `s3://filing-intel-38d1bbd7/raw/`. There were **200** (155 8-K, 5 8-K/A, 40 10-Q), and 10 of them had Item 2.02. The stream stored only document text, so item codes come from each filing's EDGAR `.hdr.sgml` header, fetched through the shared 8 req/s limiter. Tickers come from SEC `company_tickers.json`, which costs one request. The output is committed as `results/phase4/stream_scored.csv.gz` because the raw objects expire after 30 days.
- Models load from `FI_MODEL_DIR` (default `data/models`, the local int8 export). Each file is checked against the SHA-256 in `results/phase2/models_manifest.json`, the same hashes the HF copies have. Without `FI_MODEL_DIR`, `scoring.py` downloads from the private HF repo.

### What goes into RAW (`ml/load_snowflake.py`, counts in `results/phase4/load.json`)

- **backtest (20,925 rows):** task (a) val/test predictions outer-joined on accession with task (b) predictions. Task (a) train rows are left out because their predictions are in-sample and would look better than the model really is. For (b), the accession is the source press release, not the cutoff filing. A release can feed two quarters when the company skipped one, so RAW holds 99 repeat accessions. Staging keeps the earliest `period_end`, which is the "next quarter" the model was actually asked about.
- **stream (200 rows):** from `stream_scored.csv.gz`. **lambda:** any `scored/*.jsonl.gz` in S3. There are none yet; Phase 5 writes them.
- `event_type` is model (a)'s prediction when one exists. Most (b) releases are outside the (a) sample, so for those it is the type the filing header's items give, and `EVENT_TYPE_SOURCE` says which. `EVENT_PROBS` is NULL for backtest rows because Phase 2 saved only the argmax.
- RAW keeps timestamps as ISO-8601 UTC strings, as delivered; staging does the typing. Overwrite makes reruns idempotent. The script checks `COUNT(*)` and `COUNT(DISTINCT accession)` in Snowflake against the frame it just wrote.

### dbt (`dbt/`, dbt-core 1.12.8 + dbt-snowflake 1.12.6)

- `profiles.yml` lives in the repo and uses only `env_var()` and `private_key_path`. The gate rejects any literal account or user.
- `stg_scored_filings` (view): casts types, parses UTC timestamps, normalizes form (`8-K_A` → `8-K/A`), derives the ET accepted date, and dedupes on accession.
- `filing_events` (table): one row per filing. `eps_up_decile` runs 1..10 within `test_year`, with ties broken by accession so reruns are stable. Label hit rate climbs from 0.436 in decile 1 to 0.764 in decile 10 (`filing_events.csv`, mean `eps_up_label` by decile).
- `signal_thresholds` (table): for each calendar year Y, the 20th/80th percentiles of `eps_up_prob` over filings accepted (ET) in year **Y-1 only**. Using the calendar year of acceptance, rather than `test_year`, guarantees no row's threshold saw anything from its own year. The first year (2014) has no thresholds, and its signal is 0.
- `daily_signals` (table): one row per ET accepted date × ticker. It has `n_filings`, max and mean `eps_up_prob` over non-NULL rows (NULL on days without a 2.02 release), and the dominant event type (most filings; ties go to the smallest code). `signal` is +1 if the mean ≥ prior-year p80, −1 if ≤ p20, otherwise 0. Result: 4,219 days at +1, 4,389 at −1, 12,371 at 0.
- 22 tests: unique/not_null on keys, `accepted_values` for form, event_type, decile and signal, `relationships` from daily_signals.ticker to filing_events, and 4 singular tests. Those check that thresholds use prior-year data only, that RAW distinct accessions = staging rows = mart rows, that (date, ticker) is unique, and that `eps_up_prob` appears only on 8-Ks with Item 2.02.
- `scripts/recompute_daily_signals.py` rebuilds `daily_signals` in pandas from `filing_events.csv` alone. It re-derives the ET dates and computes the percentiles with linear interpolation, which matches `PERCENTILE_CONT`. Its CSV text must equal the export byte for byte.

### Deviations from the brief (and why)

- **FI_WH is an ADAPTIVE warehouse**, not the XSMALL standard warehouse the brief describes. Snowflake rejects `ALTER WAREHOUSE FI_WH SUSPEND` on it ("Command not supported on an Adaptive Warehouse") because adaptive warehouses have no suspended state and bill per query. `scripts/sf_credits.py --suspend` still tries SUSPEND. For an adaptive warehouse it then checks `SHOW WAREHOUSES` for 0 running and 0 queued queries and reports `ADAPTIVE_IDLE`. The gate accepts SUSPENDED or ADAPTIVE_IDLE. FI_MON is still attached to it.
- **Credits:** FI_MON read 0.02 before Phase 4 and 0.06 after both builds (`results/phase4/credits.json`). Snowflake updates the monitor with a lag, so this number can creep up a little later.
- dbt is installed into the same `.venv`. Its pins resolve alongside snowflake-connector 5.4.0, so a second venv wasn't needed.

### Gate: `scripts/check_phase4.sh`

Runs `check_phase3.sh --offline` first, then: pytest, with the 10-Q and non-2.02 8-K scoring rules required to pass; `run_results.json` with 0 failures/errors and ≥ 10 tests; `filing_events.csv` rows = `load.json` rows after dedupe, unique accessions, and NULL `eps_up_prob` on every 10-Q; the pandas recompute equal to `daily_signals.csv`; `profiles.yml` free of literals; credits ≤ 8; and a secret scan. Online mode (the default) also runs the credit check, then `dbt test`, then confirms FI_WH is suspended or idle. `--offline` skips Snowflake. `--self-test` plants a 10-Q with an `eps_up_prob`, a duplicate accession, a `daily_signals` mean off by 1e-6, a `run_results.json` with one failed test and a hardcoded account in `profiles.yml`, and passes only if all five are caught.

```
bash scripts/phase4_build.sh            # load + dbt build + export (SKIP_LOAD=1 to reuse RAW)
python scripts/recompute_daily_signals.py
bash scripts/check_phase4.sh            # --offline / --self-test
```

## Phase 5: Lambda scorer and EDGAR-to-scored-row latency

```
EventBridge cron(* 13-23 22 12 ? 2026) ──► Lambda filing-intel-scorer (container, 1536 MB, 60 s timeout)
   (fires every minute, only  ├─ DEADLINE_UTC passed? -> disable own rule, return
    inside the window)        ├─ state/seen.json (S3)  ── accessions already handled
                             ├─ stream/edgar_feed.py  ── 8-K + 10-Q current feeds, 8 req/s bucket
                             ├─ .hdr.sgml + text      ── ACCEPTANCE-DATETIME ET -> UTC
                             ├─ ml/scoring.py         ── int8 ONNX, same rules as Phase 4
                             └─► s3://filing-intel-38d1bbd7/scored/yyyy/mm/dd/{accession}.json.gz
local box, after the window: scripts/window_close.sh confirms DISABLED, writes .state/window_done
```

**Reproducing it:** export `AWS_DEFAULT_REGION=$AWS_REGION` before running `scripts/latency_report.py`. The pinned botocore (1.45.5) reads only `AWS_DEFAULT_REGION` and fails with `NoRegionError` otherwise. The Phase 3 gate, which every later gate calls, also needs `g++` (Debian `g++-14` 14.2.0-19) so nvcc can compile the kernel.

### Design choices, and why

- **The Lambda polls EDGAR itself** (PLAN.md decision): Redpanda runs on this laptop, and Lambda can't reach it without a tunnel or an always-on host. Both paths use the same `stream/edgar_feed.py`, copied into the image at build time, so the feed is parsed one way.
- **Scored rows only.** The Lambda writes one gzip JSON row per filing to `scored/` and never writes `raw/`. The local stream owns `raw/`, and the Lambda needs only the score and its timestamps. Each row holds accession, cik, form, items, `edgar_accepted_ts`, `feed_updated_ts`, `fetched_ts`, `scored_ts`, event type and probabilities, `eps_up_prob`, and both model SHA-256s.
- **Same scoring code as Phase 4.** `ml/scoring.py` goes into the image unchanged. Model (b) runs only on 8-Ks with Item 2.02, 10-Qs get no model score, and there's no torch, only onnxruntime + tokenizers. `scripts/lambda_local.py parity` runs the built image under the Lambda runtime interface emulator and scores 3 fixture filings (an 8-K 2.02, an 8-K 1.01 and a 10-Q). It compares them with `ml/scoring.py` run locally. Max abs diff 0.0, tolerance 1e-6 (`results/phase5/parity.json`).
- **Models baked into the image.** A build stage downloads them from the private HF repo, and `HF_TOKEN` comes in as a BuildKit secret mount, so it never lands in a layer or an ENV. The SHA-256 of every file is checked against the Phase 2 manifest. The token-holding stage is never pushed. Downloading at cold start would add seconds and put the token in the Lambda env.
- **Immutable tags.** The tag is the git SHA plus a hash of the build context. The deploy script pushes it, points Terraform at it, deletes every other image in the repo, and checks that the Lambda's resolved digest equals the pushed one (`results/phase5/deploy.json`).
- **Memory 1536 MB, from a local benchmark** (`results/phase5/memory_bench.json`, RIE with `--cpus = memory/1769` to mimic Lambda's CPU share). Warm scoring of one 8-K 2.02 took 632 ms at 1024 MB, 404 ms at 1536 MB and 310 ms at 2048 MB, with peak memory about 480 MB. 1536 MB buys most of the speedup. 2048 MB would cost 33% more GB-seconds for 94 ms. ONNX Runtime is pinned to 1 thread because Lambda's fractional vCPU made extra threads slower.
- **Caps per invocation:** at most 25 filings, and no new filing is started with under 20 s left (timeout 60 s). The leftovers are picked up on the next tick, oldest first. A 403/429 that survives edgar_feed's 1+2+4 s backoff ends the invocation instead of retrying in a loop. A filing that keeps failing is marked seen after 3 tries, so it can't loop forever.
- **Overlap-safe writes.** Scored objects are written with `IfNoneMatch='*'`. If two invocations overlap and pick up the same filing, the second write is rejected, and the first `scored_ts` stands.
- **Off switches.** The rule's cron has a year field, so AWS stops firing it after 2026-12-22 23:59 UTC. That's the first switch, and it needs nothing on this box. (2) The Lambda's `DEADLINE_UTC` env var: past it, or when unset, the handler disables its own rule and returns. (3) `scripts/latency_window.sh` on this box: it enables the rule at the window start and disables it when ≥ 100 filings have been scored or the deadline passes, and also on SIGTERM, with the 72 h hard cap built in. It isn't used for the 2026-12-22 window; see the deviation below. The watchdog is tested under `env -i HOME=$HOME PATH=/usr/bin:/bin` with aws/terraform stubbed (`tests/test_latency_window.py`). Credentials come only from the environment it inherits, and nothing writes them anywhere.
- **The window runs on a weekday, 08:00-16:00 ET.** That's when 8-K volume is high. Phase 5 code was finished on Monday 2026-12-21 at 18:00 ET, outside that window, so the image went out with the rule DISABLED, and the watchdog was armed for Tuesday 2026-12-22 08:00 ET (13:00 UTC).

### What the latency number includes, and what it doesn't

`latency_s = scored_ts - edgar_accepted_ts` for each filing.

- **Includes:** the delay before EDGAR's current feed lists the filing, then up to 60 s waiting for the next EventBridge tick (the poll gap, `fetched_ts - feed_updated_ts`, is reported separately), then queueing behind other filings in the same invocation (up to 25), any cold start, the header and text fetch from SEC, tokenization and ONNX scoring.
- **Does not include:** the S3 PUT itself (`scored_ts` is taken just before it), the Snowflake load and dbt build, which run as batches (minutes to hours), and anything after EDGAR's acceptance stamp that EDGAR doesn't expose. The two clocks differ too: EDGAR stamps acceptance in whole seconds, ET; the Lambda stamps from AWS's NTP-synced clock.
- **Excluded filings:** any filing accepted before the window started. Its latency measures backlog, not the pipeline. The count is reported as `excluded_accepted_outside_window`.
- **Percentiles** use numpy's default linear interpolation. The gate recomputes median and p95 from `latency_rows.csv` in plain Python and requires them to match `latency.json` to 1e-6.

### Deviations from the brief (and why)

- **The image is 415 MB in ECR (compressed), over the 400 MB target.** The two int8 models are 139 MB each because Phase 2 kept the embeddings and LayerNorm in fp32 for accuracy (see the Phase 2 int8 notes). The Lambda base image is about 190 MB compressed, and our layers are pip packages (110 MB uncompressed, with onnxruntime's offline tooling and test suites stripped) plus the models. Getting under 400 MB would mean re-quantizing the embeddings and redoing the Phase 2 accuracy checks. That isn't worth it for 15 MB: it doesn't change cost, and the cold start is ~1 s of init.
- **The window is bounded in AWS, not by the local watchdog, and runs 08:00-18:55 ET instead of "until 100 filings or 24 h".** The first watchdog was armed at 18:19 ET on 2026-12-21 but never reached the window. The build engine killed it as a leftover process at 19:14 ET (BUILDLOG.md), and its SIGTERM trap switched the rule off, which is what it's meant to do. A window that depends on a local process this box may kill can't be trusted. So the rule now uses `cron(* 13-23 22 12 ? 2026)` (every minute, 13:00-23:59 UTC on that one day) and was enabled ahead of time. Nothing fires before 13:00 UTC. `DEADLINE_UTC=2026-12-22T23:55:00Z` makes the 23:56 tick disable the rule, and after 23:59 the cron can never match again. The cost is that the run doesn't stop early once it has 100 filings. It's about 660 invocations, well inside the free tier, and far below the 72 h cap. `scripts/window_close.sh` (tested under `env -i`) disables the rule once more, checks DISABLED, and writes `.state/window_done` with end = min(now, deadline) for `latency_report.py`.
- **No extra AWS services:** state lives in one S3 object (no DynamoDB) and there's no reserved concurrency (see Phase 1).

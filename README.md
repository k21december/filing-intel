# filing-intel

Live SEC 8-K/10-Q stream → text models → Snowflake marts, on a $0 budget.
Architecture and the per-phase plan are in [PLAN.md](PLAN.md). This README covers what is built so far, why it was built that way, and where it differs from the plan.

## Status

| Phase | State |
| --- | --- |
| 1: local Redpanda stream → S3, Terraform, tested `make destroy` | Done. A 5-minute live run wrote 139/139 filings to S3 (`results/phase1/stream_run.json`); destroy-and-recreate log in `results/phase1/destroy_test.log`. |
| 2: 8-K text dataset, DistilBERT on Kaggle GPU vs XGBoost | Models trained and every metric recomputed locally; gate passes except one item: the int8 models aren't on Hugging Face yet, because `HF_TOKEN` is read-only. See [Phase 2: what's left](#phase-2-whats-left). |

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
- Lambda `filing-intel-scorer`: 512 MB, 60 s timeout, async retries 0, logs to `/aws/lambda/filing-intel-scorer` with 7-day retention. The role may only write logs to `/aws/lambda/filing-intel*` and get/put objects in the bucket.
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

### Phase 2: what's left

- **Upload the int8 models to Hugging Face.** The `HF_TOKEN` in the environment is fine-grained with only `repo.content.read`, so creating `k21december/filing-intel-models` returns 403. `results/phase2/models_manifest.json` is already committed with the local SHA-256 hashes, file sizes and headline metrics of both int8 models (`python -m ml.upload_hf --manifest-only`, no retraining), with `hf_uploaded: false`. `bash scripts/check_phase2.sh --offline` passes. The online gate still fails, on purpose, until the files really are on HF: with a token that can create and write repos, run `python -m ml.upload_hf`. It uploads, sets `hf_uploaded: true`, and then the online gate compares the remote LFS hashes against the manifest.

### Gate: `scripts/check_phase2.sh`

`--offline` runs the Phase 1 gate (offline) and pytest. It then recomputes `metrics.json` from the committed per-row CSVs (tolerance 1e-6, including XGBoost on the same rows from `p_model`), re-hashes the inputs and re-checks leakage on every row. It also checks the fold manifest, that all task (a) classes are present and that the int8 agreement thresholds hold, and runs a secret scan. The default (online) mode also verifies the private HF repo. `--self-test` plants four breaks: a source release at exactly `cutoff_ts`, a fold that trains on its own year, the AUC nudged by 1e-4, and an unmasked `Item 2.02`. It passes only if all four are caught.

```
python -m ml.metrics            # recompute results/phase2/metrics.json from per-row predictions
python -m ml.onnx_check         # int8 vs GPU agreement, 1,000 rows/task
python -m ml.upload_hf          # needs a write-scoped HF_TOKEN
bash scripts/check_phase2.sh --offline   # or no flag for the online check
```

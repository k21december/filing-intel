# filing-intel

Live SEC 8-K/10-Q stream → text models → Snowflake marts, on a $0 budget.
Architecture and the per-phase plan are in [PLAN.md](PLAN.md). This README covers what is built so far, why it was built that way, and where it differs from the plan.

## Status

| Phase | State |
| --- | --- |
| 1: local Redpanda stream → S3, Terraform, tested `make destroy` | Code, tests and gate are done. The AWS steps (`make phase1-aws`) haven't run yet, because this build session had no AWS credentials in its environment. See [Phase 1: what's left](#phase-1-whats-left). |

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
make live            # 15-min producer+consumer run -> results/phase1/stream_run.json, then compose down
make up / make destroy
bash scripts/check_phase1.sh [--offline|--self-test]
bash scripts/cost_guard.sh    # AWS cost, at most one CE call per UTC day
```

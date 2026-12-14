# Stage 6 Comprehension Test: PLAN.md

Reviewer: `egm:egm-comprehension` (fresh context, read PLAN.md only, no document standard).
Target: FeatureRange 1..145 (whole file). DetailedRange N/A, since there's no implementation-plan header.

## What this proposes

The plan builds a free-budget pipeline, `filing-intel`, around SEC 8-K and 10-Q filings, and it is meant to be defended in job interviews. A local Docker setup polls the EDGAR current-filings feed every 60 s, publishes filing events to Redpanda, then fetches the filing text and stores it gzipped in S3 under `raw/`.

On Kaggle GPUs, two DistilBERT classifiers are fine-tuned and exported as int8 ONNX:
- (a) predicts the 8-K event type, using EDGAR item codes as labels.
- (b) predicts whether EPS goes up or down year over year. Its labels and its walk-forward split are borrowed from a sibling project, and its inputs are limited to 8-K text accepted strictly before the earnings cutoff, so the label cannot leak in.

A CUDA cosine top-k kernel is benchmarked against embeddings. During a time-boxed "latency window" of at most 72 h, a scheduled AWS Lambda polls the same feed, scores new filings with both models and writes the results to S3 `scored/`. Those results are batch-loaded into Snowflake, modeled with dbt into `filing_events` and `daily_signals`, and exported to the repo. Work is split into six phases, each with a gate script. Each phase is also assigned to an "engine" picked by a weighted rubric, and `claude` wins every phase.

## How the existing system works, per this document

Before the build, the document assumes:
- **Infrastructure:** an AWS account on a "Free plan" limited to Lambda, S3, ECR and CloudWatch. An IAM policy already names the S3 bucket, which may already exist. There is a Snowflake trial (ending about 2027-01-13) with a warehouse, role, database and a resource monitor `FI_MON`, plus a Kaggle account with GPU quota.
- **Local machine:** a Linux box where Docker needs sudo and Terraform is not installed.
- **Prior work:** a separate project, `sec-earnings-pipeline`, already produced `results/predictions.csv` (19,511 rows) and an XGBoost baseline with 0.651252 AUC on the same EPS-direction task.
- **People and tools:** a person named Krish or Krishaan pays and approves destructive actions. Several "engines" (claude, codex, free, lovable) are available to do the phase work, with different costs and reliability.

Beyond these facts, the document describes very little of how these pieces work. That gap drives several findings below.

## Findings

1. **Major: "engine" and the engine names are never defined** (lines 63-132). The whole second half of the document scores `claude`, `codex`, `free` and `lovable` without saying what they are. "free" died twice with `UnknownError` (line 66), which assumes the reader knows that history. "plan credit" (line 110), "credits" (line 66) and "the facts" (line 99) point to sources that are never named. Without this, nobody can judge whether the rubric scores hold up.

2. **Major: the project's goal and success criteria are never stated.** The purpose has to be pieced together from "worth defending in an interview" (line 43) and "RESUME_FACTS" (line 123). There are no metric thresholds for (a) or (b), no latency target, and it's unclear whether beating XGBoost (line 136) is a goal. RESUME_FACTS itself is undefined.

3. **Major: the local stream has no visible consumer** (diagram lines 9-16, line 46). Nothing reads S3 `raw/`. Training text comes from the `ml/` fetcher, Lambda polls the feed itself, and Snowflake loads only from `scored/`. Line 45 explains why Redpanda rather than Kafka, but not why the local stream exists at all. If it's a demo, the document should say so.

4. **Major: what model (b) does on live filings is unspecified** (lines 14, 20, 48). (b) is trained on a company's *prior* 8-K text to predict the upcoming YoY EPS direction, yet Lambda scores each incoming filing "with both models". That leaves three questions open:
   - What does a (b) score mean on an arbitrary new 8-K?
   - Is a new earnings 8-K exactly the leaky input the plan warns about?
   - What happens to 10-Qs, which neither model was trained on?

   The meaning of `daily_signals` (line 26) depends on these answers and isn't defined either.

5. **Major: the CUDA phase has no stated purpose or consumer** (line 15, lines 90-99, risk 10). The document never says which embeddings `embeddings.npy` holds, what top-k similarity search is for, or whether anything in the pipeline uses it.

6. **Major: the sibling project `sec-earnings-pipeline` is referenced without a link or description** (line 47). Label (b) depends on it entirely. Several of its terms go unexplained:
   - the columns `label`, `test_year`, `cutoff_ts` and `cutoff_source`, and which values `cutoff_source` can take;
   - "the 2014 history fold";
   - how `label` is computed.

   The 0.651252 AUC baseline is also cited without a source.

7. **Major: the "latency window" is used before it is explained** (line 19, line 53, risk 6, lines 112-121). The document never says why latency is measured, what result is expected, how the "local watchdog" works and where it runs, or who sets the deadline env var. "Guaranteed shutdown" (line 121) is called critical, yet its mechanism appears only in a single risk bullet.

8. **Major: the gate system is described only by its plumbing** (lines 40, 61). The document never says what each `check_phaseN.sh` asserts. Only the secret scan, the leakage assert and the CUDA hash check are named. It also never explains what `--offline` skips or what "plants a broken input" means per gate. A newcomer can't tell when a phase is done.

9. **Major: the existing account setup is assumed but not described** (lines 18, 24, 52, 59, 139). Pre-existing setup goes undescribed:
   - the IAM policy, and whether the bucket already exists;
   - the "allowed list" of AWS services;
   - the Snowflake objects `FI_WH`, `FI_ROLE`, `FILING_INTEL` and `FI_MON`;
   - key-pair auth and the Kaggle private dataset.

   It's also unclear whether the "10-credit monitor" (line 52) is `FI_MON`, and why the abort limit is 8 when the monitor is at 10.

10. **Nit: one person appears under two names** (lines 58, 65, 139). The document uses both "Krish" and "Krishaan" and never states this person's role. It also doesn't say how `cost_guard.sh` "tells Krish".

11. **Nit: rubric scores are unexplained in places** (lines 65-66, 72). There's no reason given for claude's b=2, or for free's a-score moving from 2 to 4 between phases.

12. **Nit: "accession" is assumed** (lines 48, 54, 136). A one-line definition of the SEC filing ID would help readers new to EDGAR.

## Elephant notes (main context, not the reviewer)

A few findings look like a fresh-context reader missing what CLAUDE.md already says. That's still a fair hit on PLAN.md being self-contained, but the fix there is a link and a sentence, not a redesign:
- #2, #9 and #10: the goal, account setup, spend guards and Krish's approval role are all in CLAUDE.md. PLAN.md could link it.
- #6: `/workspace/projects/sec-earnings-pipeline` is named in CLAUDE.md, not in PLAN.md.

#3, #4 and #5 are real design questions that the project brief doesn't settle either. #4 matters most: it decides what `daily_signals` contains and whether live (b) scoring is leak-free. I'd fix it before Phase 4.

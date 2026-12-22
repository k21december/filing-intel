# Goal

Build filing-intel in a PRIVATE GitHub repo k21december/filing-intel. Accounts are set up; credentials are ONLY env vars, never commit or print them: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION (us-east-1, IAM user filing-intel-bot, its policy only allows S3 bucket filing-intel-38d1bbd7, Lambda/EventBridge rules/ECR repos/log groups named filing-intel*, IAM roles filing-intel-* passed to Lambda, ce:GetCostAndUsage); SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER (FI_BOT, key-pair auth, private key file at SNOWFLAKE_PRIVATE_KEY_PATH=~/.snowflake/fi_bot_rsa_key.p8, role FI_ROLE, warehouse FI_WH XSMALL auto-suspend 60 with resource monitor FI_MON 10 credits, database FILING_INTEL, account in AWS ca-central-1); HF_TOKEN; KAGGLE_USERNAME, KAGGLE_KEY. AWS CLI at ~/bin/aws. SEC EDGAR: User-Agent 'Krishaan Somwanshi krishaansomwanshi@gmail.com', max 10 requests/s.
$0 BUDGET. AWS stays on the Free plan: never upgrade the plan, use only Lambda + S3 + ECR + CloudWatch (logs, scheduled rules). No MSK, SageMaker, EC2/GPU, NAT gateways, ECS/Fargate or anything always-on. Training, CUDA work and Kafka never touch AWS (Kaggle GPU and local Docker only).
AWS MINIMUM USE: run the live EDGAR -> Lambda pipeline only long enough to measure latency (max 3 days), then disable the schedule; re-enable only if Krish asks. Store only 8-K/10-Q text, gzip-compressed. S3 lifecycle rule deletes raw objects after 30 days. One small Lambda container image in ECR; delete old image versions. All resources tagged project=filing-intel.
SPEND GUARDS: check AWS cost (ce:GetCostAndUsage) once a day, not per phase; if it passes $5 total, stop and ping Krish. Before each phase check Snowflake credits used; if over 8 credits, stop and ping Krish. Snowflake trial ends ~Jan 13 2027: finish Phase 4 well before then and export dbt results to the repo. When the project is done, ask Krish before running make destroy; never run it unasked.
Phase 1: Redpanda (Kafka API) in local Docker. Producer polls EDGAR current-filings feed every 60s and publishes 8-K/10-Q events; consumer writes raw filings (gzip text) to S3. Terraform for S3/IAM/ECR/Lambda, all tagged, plus a tested `make destroy`.
Phase 2: fine-tune FinBERT or DistilBERT on 8-K text for (a) event type and (b) YoY EPS direction, using sec-earnings-pipeline labels (/workspace/projects/sec-earnings-pipeline) on its walk-forward split. Train on a Kaggle GPU via the Kaggle API. Report F1/AUC vs XGBoost 0.651 AUC.
Phase 3: custom CUDA kernel for cosine top-k over filing embeddings, with a correctness test vs torch and a speed benchmark on the Kaggle GPU.
Phase 4: load scored filings into Snowflake (FI_WH only). dbt staging -> marts (filing_events, daily_signals) with dbt tests.
Phase 5: inference on AWS Lambda (scheduled, scale to zero). Measure median and p95 EDGAR-publish-to-scored-row latency.
Phase 6: README with architecture diagram, every number tied to the committed script/result that produced it, plus RESUME_FACTS.md (VERIFIED / UNVERIFIED).
Every phase needs a check command.


Krishaan must be able to explain every design choice in an interview.

STANDING BUILD RULES FROM KRISH (Dec 22, 2026):
1. PREFLIGHT: before starting a phase, check every token, permission and quota it needs (HF write access, Snowflake grants, AWS budget access, API keys). If anything's missing, ping Krish before starting, with exactly what to do.
2. CLASSIFY every failed check before fixing:
 - Code bug: fix it (up to 2 attempts).
 - Needs Krish (credentials, permissions, payment, account setup): ping him right away. Don't use a fix attempt.
 - Broken check (the check itself is wrong): ping him with the reason. Don't change it yourself.
3. NEVER edit a phase's check or test files to make it pass without Krish's approval. If a check needs changing, tell him why and wait.
4. If a fix attempt changes no files, stop and ping Krish. That means you're stuck.
5. Every failure ping must include: the exact failing check line, its type (code bug, needs me, broken check), what you tried, and the one thing you need from Krish.
6. Exclude BUILDLOG.md and other log files from clean-tree checks in every project.

## CHANGED PLAN FROM KRISH (Dec 22, 2026, 5:13 AM IST): filing-intel RAG after Phase 6

Do not start this during Phase 5 or Phase 6. Build it only after Phase 6 has finished.

Build the "ask questions about SEC filings" RAG piece in LangGraph as a multi-agent graph.
Nodes:
- router: picks XBRL numbers, filing text, or both
- retriever: existing embeddings + CUDA top-k
- analyst: answers with a citation for every claim
- fact-checker: verifies each claim and number against the retrieved chunks and XBRL data
- critic: sends flagged answers back, max 3 retries

Answers only from retrieved chunks, with filing and section citations.

Eval: the same 50-question set, run two ways: single-pass RAG vs the LangGraph graph. Report answer accuracy, citation accuracy, latency and cost per question for both.

Rules: push to GitHub after each phase, with a secret scan first. Ping Krish after each phase with what got done and the total cost so far. End with real measured numbers in RESUME_FACTS.md, no made-up results. If this would cost more than $10 in API usage, stop and ask first. AWS stays on the Free plan, under the $5 budget, and only Lambda, S3, ECR and CloudWatch. Snowflake: stop if more than 8 credits are used. Ask before make destroy. The Dec 22 standing build rules above still apply, including preflight, classifying failed checks, and never editing check or test files without approval.

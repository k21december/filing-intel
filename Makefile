DOCKER ?= sudo docker
COMPOSE = $(DOCKER) compose -f stream/docker-compose.yml
PY = .venv/bin/python
TF = $(HOME)/bin/terraform
export PATH := $(HOME)/bin:$(PATH)

.PHONY: phase1-aws destroy-test venv test stream-up topic stream-down produce consume live up destroy check check-offline self-test

venv:
	python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt

test:
	.venv/bin/pytest -q

stream-up:
	$(COMPOSE) up -d --wait
	$(MAKE) topic

topic:
	$(COMPOSE) exec -T redpanda rpk topic create filings.v1 -p 3 -r 1 2>&1 | grep -vq TOPIC_ALREADY_EXISTS || true
	$(COMPOSE) exec -T redpanda rpk topic describe filings.v1 -p

stream-down:
	$(COMPOSE) down

produce:
	$(PY) stream/producer.py

consume:
	$(PY) stream/consumer.py

# 15-minute producer+consumer run; writes results/phase1/stream_run.json
live: stream-up
	$(PY) stream/run_live.py --minutes $${MINUTES:-15}
	$(MAKE) stream-down

up:
	bash infra/up.sh

destroy:
	bash infra/destroy.sh

check:
	bash scripts/check_phase1.sh

check-offline:
	bash scripts/check_phase1.sh --offline

self-test:
	bash scripts/check_phase1.sh --self-test

# One-time real destroy -> up test; writes results/phase1/destroy_test.log
destroy-test:
	bash scripts/destroy_test.sh

# Everything in Phase 1 that needs AWS credentials, in the order that keeps data:
# destroy test first (it empties raw/), then the live run fills raw/ again.
phase1-aws:
	bash scripts/cost_guard.sh
	$(MAKE) up
	$(MAKE) destroy-test
	$(MAKE) live
	bash scripts/check_phase1.sh

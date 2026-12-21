#!/usr/bin/env bash
# One command for the Phase 1 live run: start a broker, run producer + consumer
# against the live EDGAR feed for MINUTES (default 5), write
# results/phase1/stream_run.json, stop everything.
# Broker: Docker Redpanda if docker works (plain or passwordless sudo), else
# Apache Kafka in KRaft mode as a plain Java process. Force with BROKER=redpanda|kafka.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
MINUTES=${MINUTES:-5}
KAFKA_VER=3.9.1
KAFKA_HOME="$HOME/tools/kafka_2.13-$KAFKA_VER"
mkdir -p .state/logs

for v in AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_REGION; do
  [[ -n ${!v:-} ]] || { echo "missing env $v" >&2; exit 2; }
done

if [[ -z ${BROKER:-} ]]; then
  if docker info >/dev/null 2>&1; then DOCKER=docker; BROKER=redpanda
  elif sudo -n docker info >/dev/null 2>&1; then DOCKER="sudo docker"; BROKER=redpanda
  else BROKER=kafka; fi
fi
export BROKER
DOCKER=${DOCKER:-sudo docker}
COMPOSE="$DOCKER compose -f stream/docker-compose.yml"
KPID=""

cleanup() {
  if [[ $BROKER == redpanda ]]; then $COMPOSE down >/dev/null 2>&1 || true
  elif [[ -n $KPID ]]; then kill "$KPID" 2>/dev/null || true; wait "$KPID" 2>/dev/null || true; fi
}
trap cleanup EXIT

echo "broker: $BROKER"
if [[ $BROKER == redpanda ]]; then
  make -s stream-up DOCKER="$DOCKER" >/dev/null
else
  if [[ ! -x $KAFKA_HOME/bin/kafka-server-start.sh ]]; then
    mkdir -p "$HOME/tools/dl"
    tgz="$HOME/tools/dl/kafka_2.13-$KAFKA_VER.tgz"
    curl -fsSL -o "$tgz" "https://archive.apache.org/dist/kafka/$KAFKA_VER/kafka_2.13-$KAFKA_VER.tgz"
    tar -xzf "$tgz" -C "$HOME/tools"
  fi
  data=$(mktemp -d)  # throwaway log dir: the run's events only need to live for the run
  cat >"$data/server.properties" <<EOF
process.roles=broker,controller
node.id=1
controller.quorum.voters=1@127.0.0.1:19093
listeners=PLAINTEXT://127.0.0.1:19092,CONTROLLER://127.0.0.1:19093
advertised.listeners=PLAINTEXT://127.0.0.1:19092
controller.listener.names=CONTROLLER
inter.broker.listener.name=PLAINTEXT
log.dirs=$data/logs
offsets.topic.replication.factor=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
EOF
  "$KAFKA_HOME/bin/kafka-storage.sh" format -t "$("$KAFKA_HOME/bin/kafka-storage.sh" random-uuid)" \
    -c "$data/server.properties" >/dev/null
  KAFKA_HEAP_OPTS="-Xmx512m -Xms256m" "$KAFKA_HOME/bin/kafka-server-start.sh" "$data/server.properties" \
    >.state/logs/kafka.log 2>&1 &
  KPID=$!
  for _ in $(seq 60); do
    "$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server 127.0.0.1:19092 --create --if-not-exists \
      --topic filings.v1 --partitions 3 --replication-factor 1 >/dev/null 2>&1 && break
    sleep 2
  done
  "$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server 127.0.0.1:19092 --describe --topic filings.v1
fi

# Fresh dedupe file per run: otherwise accessions seen by earlier runs are skipped and a
# quiet 5-minute window can publish nothing. Re-puts overwrite the same S3 key.
PRODUCER_SEEN=$(mktemp -d)/seen.json
export PRODUCER_SEEN
.venv/bin/python stream/run_live.py --minutes "$MINUTES"

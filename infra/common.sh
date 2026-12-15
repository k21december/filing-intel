# Shared by up.sh / destroy.sh / destroy_test.sh. Sourced, not run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/bin:$PATH"
export AWS_REGION="${AWS_REGION:-us-east-1}" AWS_DEFAULT_REGION="${AWS_REGION:-us-east-1}"
export TF_PLUGIN_CACHE_DIR="$HOME/.terraform.d/plugin-cache" TF_IN_AUTOMATION=1
mkdir -p "$TF_PLUGIN_CACHE_DIR"
DOCKER="${DOCKER:-sudo docker}"
BUCKET=filing-intel-38d1bbd7
tf() { local dir=$1; shift; terraform -chdir="$ROOT/infra/$dir" "$@"; }
need_creds() {
  [[ -n "${AWS_ACCESS_KEY_ID:-}" && -n "${AWS_SECRET_ACCESS_KEY:-}" ]] ||
    { echo "AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY not set in env" >&2; exit 3; }
}

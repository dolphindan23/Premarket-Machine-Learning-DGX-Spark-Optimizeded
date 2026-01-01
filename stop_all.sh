#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

COMPOSE_FILE="$ROOT_DIR/docker-compose.yml"

if docker compose version >/dev/null 2>&1; then
  DC="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  DC="docker-compose"
else
  echo "ERROR: Neither 'docker compose' nor 'docker-compose' is installed."
  exit 1
fi

echo "[stop_all] Using: $DC"
echo "[stop_all] Stopping + removing containers..."
$DC -f "$COMPOSE_FILE" down --remove-orphans || true

# Extra safety cleanup
docker rm -f premarketml_web premarketml_batch_worker premarketml_prediction_worker >/dev/null 2>&1 || true

echo "[stop_all] Done."

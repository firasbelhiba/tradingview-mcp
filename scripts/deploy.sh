#!/usr/bin/env bash
# Update the server to the branch's latest commit, and put the old version
# back by itself if the new one does not come up healthy.
#
# Run on the server, from anywhere:
#   COMPOSE_DIR=/path/to/compose/project scripts/deploy.sh          # deploy
#   COMPOSE_DIR=/path/to/compose/project scripts/deploy.sh rollback # undo
#
# Settings (environment):
#   COMPOSE_DIR  folder of the docker compose project that runs the server (required)
#   SERVICE      compose service name                  (default tradingview-mcp)
#   IMAGE        image the service runs                (default tradingview-mcp:local)
#   BRANCH       branch to deploy                      (default: the checkout's)
#   WAIT         seconds to wait for "healthy"         (default 120)
#
# Before switching, the running image is tagged <name>:previous, so
# "rollback" (or the automatic one) restarts exactly what ran before.
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
: "${COMPOSE_DIR:?set COMPOSE_DIR to the compose project folder}"
SERVICE="${SERVICE:-tradingview-mcp}"
IMAGE="${IMAGE:-tradingview-mcp:local}"
PREVIOUS="${IMAGE%%:*}:previous"
WAIT="${WAIT:-120}"

say() { printf '[deploy] %s\n' "$*"; }

container() { (cd "$COMPOSE_DIR" && docker compose ps -q "$SERVICE"); }

health() {
  local id; id="$(container)"
  [ -n "$id" ] || { echo missing; return; }
  docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$id"
}

restart() { (cd "$COMPOSE_DIR" && docker compose up -d "$SERVICE" >/dev/null 2>&1); }

wait_healthy() {
  local waited=0 s
  while [ "$waited" -lt "$WAIT" ]; do
    s="$(health)"
    # "running" is what a container without a health check reports.
    case "$s" in healthy|running) return 0 ;; unhealthy|exited|dead) return 1 ;; esac
    sleep 3; waited=$((waited + 3))
  done
  return 1
}

rollback() {
  docker image inspect "$PREVIOUS" >/dev/null 2>&1 || { say "no $PREVIOUS image to go back to"; exit 1; }
  docker tag "$PREVIOUS" "$IMAGE"
  restart
  if wait_healthy; then say "rolled back to the previous image: healthy"; else say "rolled back, but it is $(health)"; exit 1; fi
}

if [ "${1:-}" = rollback ]; then rollback; exit 0; fi

cd "$APP_DIR"
BRANCH="${BRANCH:-$(git rev-parse --abbrev-ref HEAD)}"
before="$(git rev-parse --short HEAD)"
git fetch -q origin "$BRANCH"
git merge -q --ff-only "origin/$BRANCH"
after="$(git rev-parse --short HEAD)"
say "code: $before -> $after ($BRANCH)"

if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker tag "$IMAGE" "$PREVIOUS"
  say "kept the running image as $PREVIOUS"
fi

say "building"
docker build -q -t "$IMAGE" . >/dev/null
restart
if wait_healthy; then
  say "healthy on $after"
  (cd "$COMPOSE_DIR" && docker compose logs --since 2m "$SERVICE" 2>&1 | grep -E "Traceback|ERROR" | head -5) || true
else
  say "new version is $(health); putting the previous one back"
  rollback
  exit 1
fi

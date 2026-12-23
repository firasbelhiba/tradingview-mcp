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
#   DATA_DIR     host folder with the server's data    (default: the folder the
#                running container has mounted at DATA_MOUNT, /data by default)
#   BACKUP_DIR   folder of the nightly backups         (default: backups/tradingview-mcp
#                beside DATA_DIR); pre-deploy copies go in its pre-deploy/ folder
#   KEEP_BACKUPS pre-deploy copies kept                (default 5)
#
# Before building, the data folder is copied (SQLite's backup API, checked)
# to BACKUP_DIR/pre-deploy/<date>, so a deploy that goes wrong between two
# nightly backups loses nothing. If that copy fails, nothing is deployed.
#
# Before switching, the running image is tagged <name>:previous, so
# "rollback" (or the automatic one) restarts exactly what ran before.
# After a healthy deploy, this project's other images are removed: those
# labelled app=tradingview-mcp or named <name>, other than :local and
# :previous. An image any other repository names stays (a second instance's
# :previous is its rollback). Other projects' images and the build cache
# are never touched.
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
: "${COMPOSE_DIR:?set COMPOSE_DIR to the compose project folder}"
SERVICE="${SERVICE:-tradingview-mcp}"
IMAGE="${IMAGE:-tradingview-mcp:local}"
PREVIOUS="${IMAGE%%:*}:previous"
WAIT="${WAIT:-120}"
DATA_MOUNT="${DATA_MOUNT:-/data}"
KEEP_BACKUPS="${KEEP_BACKUPS:-5}"
LABEL="app=tradingview-mcp"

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

# The host folder behind the container's data mount, or DATA_DIR if set.
data_dir() {
  if [ -n "${DATA_DIR:-}" ]; then echo "$DATA_DIR"; return; fi
  local id; id="$(container 2>/dev/null || true)"
  [ -n "$id" ] || return 0
  docker inspect -f "{{range .Mounts}}{{if eq .Destination \"$DATA_MOUNT\"}}{{.Source}}{{end}}{{end}}" "$id" 2>/dev/null || true
}

backup_data() {
  local data dest
  data="$(data_dir)"
  if [ -z "$data" ] || [ ! -d "$data" ]; then
    say "no data folder found (set DATA_DIR): no pre-deploy backup"
    return 0
  fi
  if [ -z "$(find "$data" -type f -print -quit)" ]; then
    say "data folder $data is empty: nothing to back up"
    return 0
  fi
  if ! command -v python3 >/dev/null 2>&1; then
    say "python3 is not installed here: no pre-deploy backup"
    return 0
  fi
  dest="${BACKUP_DIR:-$(dirname "$data")/backups/tradingview-mcp}/pre-deploy"
  # Its own folder, so the nightly job's --keep never counts these copies
  # and these never push out a nightly one.
  if ! python3 "$APP_DIR/scripts/backup_data.py" "$data" "$dest" --keep "$KEEP_BACKUPS" >/dev/null; then
    say "pre-deploy backup of $data failed: nothing was deployed"
    exit 1
  fi
  say "data backed up to $dest (newest $KEEP_BACKUPS kept)"
}

# True when every tag of image $1 is in repository $2, or it has none. The
# label is on every image built from this Dockerfile, in any repository: an
# image another repository names (a second instance's :previous, which no
# container uses) is that instance's rollback, and docker would delete it.
only_ours() {
  local tags tag
  tags="$(docker image inspect -f '{{range .RepoTags}}{{println .}}{{end}}' "$1" 2>/dev/null)" || return 1
  while IFS= read -r tag; do
    [ -n "$tag" ] || continue
    case "$tag" in "$2":*) ;; *) return 1 ;; esac
  done <<< "$tags"
  return 0
}

# This project's images other than :local and :previous, and only those no
# other repository names. Each is removed without force: one a container
# still uses is refused by docker and stays.
cleanup_images() {
  local keep repo
  keep="$(docker image inspect -f '{{.Id}}' "$IMAGE" "$PREVIOUS" 2>/dev/null || true)"
  # The repository without its tag; a registry port ("host:5000/name") is
  # not a tag, so another repository's images are never listed by mistake.
  repo="${IMAGE%:*}"
  case "${IMAGE##*:}" in */*) repo="$IMAGE" ;; esac
  {
    docker image ls -q --no-trunc --filter "label=$LABEL"
    docker image ls -q --no-trunc "$repo"
    # Untagged builds from before the label existed, known by this
    # project's entrypoint.
    docker image ls -q --no-trunc --filter dangling=true | while read -r id; do
      if [ "$(docker image inspect -f '{{json .Config.Entrypoint}}' "$id" 2>/dev/null)" = '["tradingview-mcp"]' ]; then
        echo "$id"
      fi
    done
  } | sort -u | {
    removed=0   # a subshell of its own: nothing leaks out
    while read -r id; do
      [ -n "$id" ] || continue
      if printf '%s\n' "$keep" | grep -qxF "$id"; then continue; fi
      only_ours "$id" "$repo" || continue
      if docker image rm "$id" >/dev/null 2>&1; then removed=$((removed + 1)); fi
    done
    say "removed $removed old image(s) of this project"
  }
}

if [ "${1:-}" = rollback ]; then rollback; exit 0; fi

backup_data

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
docker build -q --build-arg GIT_SHA="$after" -t "$IMAGE" . >/dev/null
restart
if wait_healthy; then
  say "healthy on $after"
  (cd "$COMPOSE_DIR" && docker compose logs --since 2m "$SERVICE" 2>&1 | grep -E "Traceback|ERROR" | head -5) || true
  cleanup_images || say "old images were not cleaned up this time"
else
  say "new version is $(health); putting the previous one back"
  rollback
  exit 1
fi

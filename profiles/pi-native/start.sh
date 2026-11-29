#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."

usage() {
  echo "Usage: sh profiles/pi-native/start.sh MODEL_DIRECTORY [--search] [--] [PI_ARGUMENTS...]" >&2
  exit 2
}

[ "$#" -ge 1 ] || usage
snapshot=$(cd "$1" && pwd -P)
shift
[ -f "$snapshot/config.json" ] || usage
[ -x .venv-omlx/bin/omlx ] && [ -x node_modules/.bin/pi ] || {
  echo "Install the repository's oMLX and npm dependencies first." >&2
  exit 1
}

search=false
if [ "${1:-}" = "--search" ]; then
  search=true
  shift
fi
if [ "${1:-}" = "--" ]; then shift; fi
mkdir -p runs
state=$(mktemp -d "$PWD/runs/tinta-pi.XXXXXX")
mkdir "$state/models" "$state/profile"
ln -s "$snapshot" "$state/models/inkling-local"
port=${TINTA_PORT:-17483}
guard=${TINTA_MEMORY_GUARD:-safe}
adapter=${TINTA_LORA_DIR:-}
if [ -n "$adapter" ]; then
  adapter=$(cd "$adapter" && pwd -P)
  if [ ! -f "$adapter/adapter_config.json" ] || [ ! -f "$adapter/adapters.safetensors" ]; then
    echo "Expected an oMLX-format LoRA directory." >&2
    exit 2
  fi
fi
case "$guard" in safe|balanced) ;; *) usage ;; esac

cleanup() {
  if [ -n "${model_pid:-}" ]; then
    kill "$model_pid" 2>/dev/null || true
    wait "$model_pid" 2>/dev/null || true
  fi
  if [ "${search_started:-false}" = true ]; then
    docker compose -p "$search_project" -f "$compose" down >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if "$search"; then
  if ! curl -fsS "${PI_SEARXNG_URL:-http://127.0.0.1:8888}/" >/dev/null 2>&1; then
    if [ -n "${PI_SEARXNG_URL:-}" ]; then
      echo "The configured SearXNG instance is unavailable." >&2
      exit 1
    fi
    compose="$PWD/profiles/pi-native/search/compose.yml"
    search_project=$(basename "$state" | tr '.' '-')
    export SEARXNG_SECRET="$(openssl rand -hex 32)"
    search_started=true
    docker compose -p "$search_project" -f "$compose" up -d
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
      if curl -fsS http://127.0.0.1:8888/ >/dev/null 2>&1; then break; fi
      sleep 1
    done
    curl -fsS http://127.0.0.1:8888/ >/dev/null
  fi
fi

endpoint="http://127.0.0.1:$port/v1"
if curl -fsS "$endpoint/models" >/dev/null 2>&1; then
  echo "Port $port is in use. Set TINTA_PORT to a free port." >&2
  exit 1
fi

.venv-omlx/bin/python - "$state" "$endpoint" "$adapter" <<'PY'
import json
import sys
from pathlib import Path

profile = json.loads(Path("profiles/pi-native/models.json").read_text())
provider = profile["providers"]["inkling-local"]
provider["baseUrl"] = sys.argv[2]
provider["models"][0].update(id="inkling-local", name="Inkling 2 Mini (local)")
state = Path(sys.argv[1])
(state / "profile" / "models.json").write_text(json.dumps(profile, indent=2) + "\n")
settings = {"mtp_enabled": False}
if sys.argv[3]:
    settings["lora_adapter"] = sys.argv[3]
(state / "model_settings.json").write_text(json.dumps({
    "version": 2, "models": {"inkling-local": settings}
}, indent=2) + "\n")
PY

.venv-omlx/bin/omlx serve --host 127.0.0.1 --port "$port" --base-path "$state" \
  --model-dir "$state/models" --no-hf-cache --headless --memory-guard "$guard" \
  --max-concurrent-requests 1 --paged-ssd-cache-max-size 8GB >"$state/server.log" 2>&1 &
model_pid=$!
attempt=0
while ! curl -fsS "$endpoint/models" 2>/dev/null | .venv-omlx/bin/python -c \
  'import json, sys; sys.exit(not any(m["id"] == "inkling-local" for m in json.load(sys.stdin)["data"]))' 2>/dev/null; do
  attempt=$((attempt + 1))
  if [ "$attempt" -ge 60 ] || ! kill -0 "$model_pid" 2>/dev/null; then
    echo "The model server did not start. Log: $state/server.log" >&2
    exit 1
  fi
  sleep 0.5
done

if "$search"; then
  set -- --extension "$PWD/profiles/pi-native/search/web-search.ts" "$@"
fi

PI_CODING_AGENT_DIR="$state/profile" node_modules/.bin/pi \
  --provider inkling-local --model inkling-local --offline --no-mcp --no-extensions --no-skills --no-context-files "$@"

#!/bin/sh
# Launch Inkling 2 Mini Hybrid Uncensored + s034 in Pi using the native Zig+Metal
# runtime (patched justrach/nanoattention v0.3.4, MIT) with optional Q8 DFlash 2
# speculative decoding and optional SearXNG web search.
#
# Automatically adapts to Apple Silicon generation (M1/M2 vs M3/M4/M5) and
# unified memory size (32/48/64/128+ GiB).
set -eu
cd "$(dirname "$0")/../.."

NANO_RELEASE_TAG="v0.2.0"
NANO_ARCHIVE_NAME="nano-hybrid-v0.3.4-aarch64-macos.tar.gz"
NANO_ARCHIVE_URL="https://github.com/Yxonyx/inkling-2-mini-uncensored-pi/releases/download/${NANO_RELEASE_TAG}/${NANO_ARCHIVE_NAME}"
NANO_ARCHIVE_SHA256="7f5e74899134a8ba407a30ac45c3b7cbb6666b9c159a132dbefb7783ac065728"

usage() {
  cat >&2 <<'EOF'
Usage:
  sh profiles/pi-native/start-nano.sh MODEL_DIRECTORY [--draft DRAFT_DIRECTORY] [--search] [--context TOKENS] [--] [PI_ARGUMENTS...]

Environment overrides:
  TINTA_NANO_BIN        Path to a locally built patched `nano` binary (skips download)
  TINTA_NANO_KNOBS      Path to a knobs JSON preset (overrides M1/M2 vs M3/M4/M5 auto-detect)
  TINTA_NANO_DRAFT      Default DFlash 2 draft directory (same as --draft)
  TINTA_NANO_CONTEXT    Context window in tokens (default: 131072 on >=48 GiB, 16384 on <48 GiB)
  TINTA_NANO_BATCH      Prefill batch tile size (default: 4096 on >=128 GiB, 1024 on 48-127 GiB, 512 on <48 GiB)
  TINTA_NANO_MAX_TOKENS Max output tokens per turn (default: 8192)
  TINTA_NANO_PORT       Loopback HTTP port (default: 17485)
  TINTA_EFFORT          Default reasoning effort: none | low | medium | high (default: low)
  TINTA_PYTHON          Python interpreter with transformers installed
EOF
  exit 2
}

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "Native Metal inference requires macOS on Apple Silicon (arm64)." >&2
  exit 1
fi

[ "$#" -ge 1 ] || usage
model_dir=$(cd "${1#path=}" && pwd -P)
shift

if [ ! -f "$model_dir/config.json" ]; then
  echo "Expected a model snapshot directory containing config.json: $model_dir" >&2
  exit 2
fi

draft_dir="${TINTA_NANO_DRAFT:-}"
search=false
context_override=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --draft)
      [ "$#" -ge 2 ] || usage
      draft_dir="$2"
      shift 2
      ;;
    --search)
      search=true
      shift
      ;;
    --context)
      [ "$#" -ge 2 ] || usage
      context_override="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [ -n "$draft_dir" ]; then
  draft_dir=$(cd "${draft_dir#path=}" && pwd -P)
  if [ ! -f "$draft_dir/config.json" ]; then
    echo "Expected a DFlash 2 draft directory containing config.json: $draft_dir" >&2
    exit 2
  fi
fi

# Locate Python interpreter (lightweight .venv-nano or existing .venv-omlx)
if [ -n "${TINTA_PYTHON:-}" ]; then
  py_bin="$TINTA_PYTHON"
elif [ -x .venv-nano/bin/python ]; then
  py_bin="$PWD/.venv-nano/bin/python"
elif [ -x .venv-omlx/bin/python ]; then
  py_bin="$PWD/.venv-omlx/bin/python"
else
  cat >&2 <<'EOF'
Python environment not found. Create the lightweight native venv first:
  uv venv --python 3.12 .venv-nano
  uv pip install --python .venv-nano/bin/python -r profiles/pi-native/nano-requirements.txt
EOF
  exit 1
fi

if [ ! -x node_modules/.bin/pi ]; then
  echo "Pi is not installed. Run: npm ci --ignore-scripts" >&2
  exit 1
fi

# Guard against accidentally passing the MLX/oMLX checkpoint to the native Metal engine
"$py_bin" - "$model_dir" <<'PY'
import json, sys
from pathlib import Path

model_dir = Path(sys.argv[1])
cfg = json.loads((model_dir / "config.json").read_text())
idx_path = model_dir / "model.safetensors.index.json"
weight_map = {}
if idx_path.is_file():
    weight_map = json.loads(idx_path.read_text()).get("weight_map", {})

if "quantization" in cfg and "text_config" in cfg and not any(k.startswith("model.llm.") for k in weight_map):
    sys.stderr.write(
        "This looks like an MLX/oMLX checkpoint (not the native Metal checkpoint).\n"
        "For native Metal + DFlash 2, download:\n"
        "  MODEL=$(hf download kaisers/Inkling-2-Mini-Uncensored-Pi-Metal --quiet)\n"
        "Or run the MLX checkpoint with:\n"
        "  TINTA_MEMORY_GUARD=balanced TINTA_LORA_DIR=\"$MODEL/omlx\" sh profiles/pi-native/start.sh \"$MODEL\"\n"
    )
    sys.exit(2)
PY

# Obtain or verify the patched nanoattention binary
if [ -n "${TINTA_NANO_BIN:-}" ]; then
  nano_bin="$TINTA_NANO_BIN"
  if [ ! -x "$nano_bin" ]; then
    echo "TINTA_NANO_BIN is not executable: $nano_bin" >&2
    exit 1
  fi
else
  cache_dir="$PWD/.cache/nano-v0.3.4-hybrid"
  nano_bin="$cache_dir/nano"
  archive_path="$cache_dir/$NANO_ARCHIVE_NAME"
  if [ ! -x "$nano_bin" ]; then
    mkdir -p "$cache_dir"
    echo "Downloading prebuilt patched nanoattention v0.3.4 binary (${NANO_ARCHIVE_NAME})..." >&2
    tmp_archive="${archive_path}.tmp.$$"
    curl -fsSL "$NANO_ARCHIVE_URL" -o "$tmp_archive"
    actual_sha=$(shasum -a 256 "$tmp_archive" | awk '{print $1}')
    if [ "$actual_sha" != "$NANO_ARCHIVE_SHA256" ]; then
      rm -f "$tmp_archive"
      echo "SHA-256 mismatch for ${NANO_ARCHIVE_NAME}: expected ${NANO_ARCHIVE_SHA256}, got ${actual_sha}" >&2
      exit 1
    fi
    mv "$tmp_archive" "$archive_path"
    tar -xzf "$archive_path" -C "$cache_dir"
    chmod +x "$nano_bin"
  fi
fi

# Auto-detect Apple Silicon chip generation -> choose Metal compiler-safe preset
chip_brand=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")
if [ -n "${TINTA_NANO_KNOBS:-}" ]; then
  knobs_file="$TINTA_NANO_KNOBS"
else
  case "$chip_brand" in
    *"M3"*|*"M4"*|*"M5"*|*"M6"*)
      knobs_file="$PWD/profiles/pi-native/nano-presets/inkling.json"
      ;;
    *"M1"*|*"M2"*)
      knobs_file="$PWD/profiles/pi-native/nano-presets/inkling-m2.json"
      ;;
    *)
      knobs_file="$PWD/profiles/pi-native/nano-presets/inkling-m2.json"
      echo "Note: unrecognized Apple Silicon brand '$chip_brand'; using safe M1/M2 preset (override with TINTA_NANO_KNOBS)." >&2
      ;;
  esac
fi

if [ ! -f "$knobs_file" ]; then
  echo "Knobs preset not found: $knobs_file" >&2
  exit 1
fi

# Auto-detect unified memory (GiB) -> choose safe context, batch tile, and LSA
mem_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
mem_gib=$((mem_bytes / 1073741824))

if [ -n "$context_override" ]; then
  context="$context_override"
elif [ -n "${TINTA_NANO_CONTEXT:-}" ]; then
  context="$TINTA_NANO_CONTEXT"
elif [ "$mem_gib" -ge 48 ]; then
  context=131072
else
  context=16384
fi

if [ -n "${TINTA_NANO_BATCH:-}" ]; then
  batch="$TINTA_NANO_BATCH"
elif [ "$mem_gib" -ge 128 ]; then
  batch=4096
elif [ "$mem_gib" -ge 48 ]; then
  if [ "$context" -ge 65536 ]; then
    batch=1024
  else
    batch=4096
  fi
else
  batch=512
fi

if [ "$mem_gib" -gt 0 ] && [ "$mem_gib" -lt 36 ]; then
  echo "Warning: ${mem_gib} GiB unified memory detected. This 22.7 GB hybrid checkpoint is recommended for 48+ GiB Macs; close heavy apps or use the 16.9 GB 4-bit oQ4e + standalone s034 LoRA setup if macOS reports low GPU memory." >&2
fi

port="${TINTA_NANO_PORT:-17485}"
max_tokens="${TINTA_NANO_MAX_TOKENS:-8192}"
effort="${TINTA_EFFORT:-low}"

mkdir -p runs
state=$(mktemp -d "$PWD/runs/tinta-nano.XXXXXX")
mkdir -p "$state/profile"

cleanup() {
  if [ -n "${server_pid:-}" ]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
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

endpoint="http://127.0.0.1:${port}/v1"
if curl -fsS "$endpoint/models" >/dev/null 2>&1; then
  echo "Port $port is in use. Set TINTA_NANO_PORT to a free port." >&2
  exit 1
fi

model_label="Inkling 2 Mini Uncensored + s034 (Metal"
if [ -n "$draft_dir" ]; then
  model_label="${model_label} + DFlash 2"
fi
model_label="${model_label}, $((context / 1024))K)"

"$py_bin" - "$state/profile/models.json" "$endpoint" "$model_label" "$context" "$max_tokens" <<'PY'
import json, sys
from pathlib import Path

out_path, endpoint, label, ctx, max_tok = sys.argv[1:6]
profile = {
    "providers": {
        "inkling-nano": {
            "baseUrl": endpoint,
            "api": "openai-completions",
            "apiKey": "local",
            "compat": {
                "supportsDeveloperRole": False,
                "supportsStore": False,
            },
            "models": [
                {
                    "id": "flint",
                    "name": label,
                    "input": ["text"],
                    "reasoning": True,
                    "contextWindow": int(ctx),
                    "maxTokens": int(max_tok),
                }
            ],
        }
    }
}
Path(out_path).write_text(json.dumps(profile, indent=2) + "\n")
PY

adapter_py="$PWD/profiles/pi-native/nano-adapter/inkling_adapter.py"

start_adapter() {
  set -- "$adapter_py" "$model_dir" \
    --engine native \
    --binary "$nano_bin" \
    --knobs "$knobs_file" \
    --loop-passes 3 \
    --loopcd off \
    --context "$context" \
    --batch "$batch" \
    --max-tokens "$max_tokens" \
    --port "$port" \
    --record "$state/requests.jsonl"
  if [ "$context" -ge 32768 ]; then
    set -- "$@" --lsa
  fi
  if [ -n "$draft_dir" ]; then
    set -- "$@" --draft "$draft_dir"
  fi
  TINTA_EFFORT="$effort" NANOATTENTION_API_KEY=local "$py_bin" -B "$@" >"$state/server.log" 2>&1 &
  server_pid=$!
}

echo "Hardware: ${chip_brand} (${mem_gib} GiB) | preset=$(basename "$knobs_file") | context=${context} | batch=${batch} | effort=${effort}" >&2
echo "Starting native Metal server on 127.0.0.1:${port} (log: ${state}/server.log)..." >&2

start_adapter

attempt=0
while ! grep -q '"event": "ready"' "$state/server.log" 2>/dev/null; do
  attempt=$((attempt + 1))
  if [ "$attempt" -ge 180 ] || ! kill -0 "$server_pid" 2>/dev/null; then
    echo "The native Metal server did not become ready. Log: $state/server.log" >&2
    tail -n 30 "$state/server.log" >&2 || true
    exit 1
  fi
  sleep 0.5
done

if "$search"; then
  set -- --extension "$PWD/profiles/pi-native/search/web-search.ts" "$@"
fi

PI_CODING_AGENT_DIR="$state/profile" node_modules/.bin/pi \
  --provider inkling-nano --model flint --offline --no-mcp \
  --no-extensions --no-skills --no-prompt-templates --no-context-files "$@"

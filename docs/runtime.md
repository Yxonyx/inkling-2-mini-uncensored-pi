# Runtime setup and benchmarks

## Setup

For an interactive s034 session in Pi, use the [quick start](../README.md#quick-start). It launches Pi and its oMLX server together. The standalone oMLX setup below is for direct API checks and benchmarks. The [native MLX backend](#native-mlx-backend) is also available.

The recorded configuration uses Python 3.12, Pi 1.6.0, OpenCode 1.19.5, and oMLX 0.8.2. Use macOS on Apple Silicon, Node.js 22.19 or later, `uv`, and the Hugging Face `hf` CLI. OpenCode is required only for its agent smoke and matrix runs.

```sh
uv venv --python 3.12 .venv
uv venv --python 3.12 .venv-omlx
uv pip sync --python .venv/bin/python results/m2-max/mlx-requirements.txt
uv pip sync --python .venv-omlx/bin/python results/m2-max/omlx-requirements.txt
npm ci --ignore-scripts
```

Download the oQ4e model once, or set `OQ_MODEL` to an existing copy of the pinned snapshot. The download is about 16.9 GB.

```sh
OQ_MODEL=$(hf download mlx-community/Inkling-2-Mini-oQ4e-mtp \
  --revision 3eea042751cd296b7266628a8342c1749242e1fe)
OQ_MODEL=${OQ_MODEL#path=}
sh serve_omlx.sh "$OQ_MODEL" off
```

The server binds to `127.0.0.1:17481`. The arguments select DSpark state and, optionally, the `safe` or `balanced` memory guard. `safe` is the default. The recorded agent edit and matrix use `balanced` under controlled conditions.

## Verify and benchmark

In another terminal, from this repository:

```sh
.venv/bin/python check_tool_calls.py http://127.0.0.1:17481/v1 inkling-mini
sh smoke_agents.sh read
.venv/bin/python bench_cache.py http://127.0.0.1:17481/v1 inkling-mini bench_mlx.py
```

For the verified edit, restart the server with `sh serve_omlx.sh "$OQ_MODEL" off balanced` and run `sh smoke_agents.sh edit`. The smoke tests use separate fixture directories and a verifier outside both working copies. See the [Pi](../profiles/pi/models.json) and [OpenCode](../profiles/opencode.json) profiles for model IDs and context limits.

Stop the standalone server before starting the agent matrix. The matrix starts and stops its own server for each cell and saves logs under `runs/`.

```sh
.venv/bin/python bench_agent_matrix.py "$OQ_MODEL"
```

The matrix exercises the same edit with all four combinations of reusable prefix cache and DSpark. Use `--cell on-off` for one cell. Cache-off disables oMLX's cross-request paged cache. It is an ablation and should be reported separately from a comparison against stock oMLX defaults.

For raw MLX-LM inference, download the independent baseline checkpoint, about 17.3 GB.

```sh
BASE_MODEL=$(hf download mlx-community/Inkling-2-Mini-4bit \
  --revision 9856dc53edead71405f8348930937c3638ff21a2)
BASE_MODEL=${BASE_MODEL#path=}
.venv/bin/python bench_mlx.py "$BASE_MODEL" bench_mlx.py \
  --contexts 4096 16384 32768 65536 --repeats 1 --max-tokens 64
```

Model weights remain in their original repositories. [oQ4e checkpoint](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp) · [4-bit MLX checkpoint](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit) · [MLX-LM implementation](https://github.com/ml-explore/mlx-lm/pull/2086)

## Native MLX backend

After the setup above, fetch the pinned official model and the community MLX-VLM wheel. The wheel is kept in an isolated import directory within the existing virtual environment.

```sh
NATIVE_MODEL=$(hf download thinkingmachines/Inkling-2-Mini \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 --exclude mtp.safetensors --quiet)
NATIVE_WHEEL=$(hf download nativ-community/Inkling-2-Mini-nvfp4 \
  runtime/mlx_vlm-0.8.0+inkling2mini-py3-none-any.whl \
  --revision 26f71eef259a1dd7fc476778d67020351e0dfb8c --quiet)
printf '%s  %s\n' d4a9c48a56719eae44879151f7c147776ee0dc3e593c8cb9206c9cc056e29745 "$NATIVE_WHEEL" | shasum -a 256 -c -
uv pip install --python .venv-omlx/bin/python --no-deps --target .venv-omlx/native-overlay "$NATIVE_WHEEL"
PYTHONPATH=.venv-omlx/native-overlay HF_HUB_OFFLINE=1 \
  .venv-omlx/bin/python -m adaptation.local_mlx "$NATIVE_MODEL"
```

The expected wheel SHA-256 is `d4a9c48a56719eae44879151f7c147776ee0dc3e593c8cb9206c9cc056e29745`. The server listens on loopback port 17681 and accepts token IDs. It serves the stock checkpoint by default, supports `--adapter DIRECTORY` for a compatible attention LoRA, and accepts `--no-prefix-cache` for an A/B comparison. The v0.1.0 release supplies a compatible adapter for this runtime.

Check prefix reuse and exact output parity with `python3 verify_native_prefix.py` while the server is running.

To serve Pi-compatible chat, prepare the pinned Tinker virtual environment using the [training setup](../adaptation/README.md#tinker-preflight-and-one-step-sft), then start the local protocol bridge in another terminal.

```sh
mkdir -p runs
HF_HUB_OFFLINE=1 .venv-tinker/bin/python -m adaptation.pi_proxy \
  --backend local --base-url http://127.0.0.1:17681/v1 --model inkling-native \
  --capture "runs/native-pi-$(date +%s).jsonl" --token-cap 10000000 --port 17682
```

Start Pi with the included native profile. The bridge formats Pi's messages and tools with the pinned Inkling renderer.

```sh
mkdir -p runs/native-pi-profile
cp profiles/pi-native/models.json runs/native-pi-profile/models.json
PI_CODING_AGENT_DIR="$PWD/runs/native-pi-profile" node_modules/.bin/pi \
  --provider inkling-local --model inkling-native --offline --no-mcp \
  --no-extensions --no-skills --no-prompt-templates --no-context-files \
  --no-session --no-approve
```

## Native Metal runtime (patched `nanoattention` v0.3.4)

`profiles/pi-native/start-nano.sh` runs the hybrid native checkpoint ([`kaisers/Inkling-2-Mini-Uncensored-Pi-Metal`](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Metal)) through a minimally patched build of [`justrach/nanoattention` v0.3.4](https://github.com/justrach/nanoattention) (MIT) with optional Q8 DFlash 2 speculative decoding ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), Apache 2.0).

### What the patch changes (`patches/nanoattention-v0.3.4-hybrid-m2max.patch`)

1. **Hybrid `MXFP8` `experts.w2` support** (`src/mega/packed.zig`, `src/mega/inkling2_loop.zig`): reads optional `text_config.hybrid_w2_mxfp8: true` so `experts.w2` loads as native 8-bit OCP `MXFP8` across all 24 layers while `experts.w13` remains `NVFP4` (layers 0–19) / `MXFP8` (layers 20–23). Standard upstream `NVFP4` checkpoints keep identical default behavior (`hybrid_w2_mxfp8 = false`).
2. **Cross-generation Apple Silicon safety** (`src/mega/dflash2.zig`): gates `df_attention_gqa4_mma_keys[_dyn]` on `target.knobs.relative_long_fast`. M3/M4/M5 presets (`inkling.json`, `relative_long_fast=true`) run the full upstream MMA fast path, while M1/M2 presets (`inkling-m2.json`, `relative_long_fast=false`, `d2_gate=false`) fall back cleanly to `df_attention_gqa4[_dyn]` and avoid Apple AGX Metal compiler crashes.
3. **Adapter ergonomics** (`tools/inkling_adapter.py`, `tools/codegraff_adapter.py`): forwards `reasoning_effort` (`none`/`low`/`medium`/`high`, mapping `off` → `none`) and exposes `--batch` (e.g. `1024` for 128K context inside 64 GiB unified memory).
4. **Fast Zig target** (`build.zig`): adds a `nano-only` build step that skips re-running Lean proofs.

### Building `nano` from source (optional)

By default, `start-nano.sh` downloads `nano-hybrid-v0.3.4-aarch64-macos.tar.gz` from GitHub Release `v0.2.0` and verifies its SHA-256 (`7f5e74899134a8ba407a30ac45c3b7cbb6666b9c159a132dbefb7783ac065728`). To build from upstream source instead (requires macOS Command Line Tools and Zig 0.17.0):

```sh
git clone --branch v0.3.4 --depth 1 https://github.com/justrach/nanoattention.git
cd nanoattention
git apply /path/to/inkling-2-mini-uncensored-pi/patches/nanoattention-v0.3.4-hybrid-m2max.patch
zig build nano-only -Doptimize=ReleaseFast
```

Then pass your compiled binary to `start-nano.sh`:

```sh
TINTA_NANO_BIN=/path/to/nanoattention/zig-out/bin/nano \
  sh profiles/pi-native/start-nano.sh "$MODEL" --draft "$DRAFT"
```

### Environment overrides

- `TINTA_NANO_KNOBS`: path to a custom knobs JSON preset (overrides M1/M2 vs M3/M4/M5 auto-detect).
- `TINTA_NANO_CONTEXT`: context window in tokens (defaults to `131072` on `>=48 GiB`, `16384` on `<48 GiB`).
- `TINTA_NANO_BATCH`: prefill batch tile size (defaults to `4096` on `>=128 GiB`, `1024` on `48–127 GiB` at `>=64K` context, `512` on `<48 GiB`).
- `TINTA_EFFORT`: default reasoning effort (`none`, `low`, `medium`, `high`; default `low`).
- `TINTA_NANO_PORT`: loopback HTTP port (default `17485`).

## License

The project code is available under [Apache 2.0](../LICENSE). Model weights and dependencies are distributed by their respective publishers.

## Using a standalone LoRA

Convert a compatible attention-only Inkling PEFT export to the oMLX fused attention layout. Use the same Inkling revision as the adapter.

```sh
.venv-omlx/bin/python -m adaptation.mlx_adapter convert PEFT_EXPORT OMLX_ADAPTER --model BASE_SNAPSHOT
TINTA_LORA_DIR=OMLX_ADAPTER sh profiles/pi-native/start.sh BASE_SNAPSHOT
```

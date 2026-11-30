<img src="assets/inkling-uncensored-cover.png" width="1200" alt="Inkling 2 Mini Uncensored + s034 Pi LoRA for Apple Silicon.">

# Inkling 2 Mini Uncensored + Pi LoRA (s034)

Run the full uncensored [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) checkpoint with **s034**, a rank-16 LoRA tuned for token-efficient coding in [Pi](https://github.com/earendil-works/pi). We recommend Pi because its tool format and workflow were used for both training and the SWE evaluation.

> **Experimental project.** The work so far has focused on experimentation and evaluation. Further fine-tuning is likely.

**[Native Metal model (recommended, 56–70 tok/s)](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Metal)** · **[MLX / oMLX model](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX)** · **[Quick start](#quick-start-native-metal--dflash-2)** · **[Web search](#web-search-for-factual-questions)** · **[Benchmark data](RESULTS.md)**

## What to download

Choose the package that fits your Mac and runtime:

| Component | Best for | Size | Download |
| --- | --- | ---: | --- |
| **Native Metal + DFlash 2 *(Recommended)*** | Fastest local coding in Pi (**56–70 tok/s** on M2 Max, **128K context**, live thinking toggle) on **M1–M5** Macs with **48+ GiB** unified memory. AtomicChat uncensored edit + `s034` merged; runs on patched [`justrach/nanoattention` v0.3.4](https://github.com/justrach/nanoattention) (MIT). | ~22.7 GB (+ 990 MB draft) | [`kaisers/Inkling-2-Mini-Uncensored-Pi-Metal`](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Metal) + [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) |
| **Full MLX / oMLX model + modular s034** | Users who prefer oMLX (`~25 tok/s` on M2 Max) or want to toggle/swap `s034` without re-merging weights (`48+ GiB` Macs). | ~23.7 GB | [`kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX`](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX) |
| **Standalone s034 Pi LoRA** | **24–32 GiB** Macs (pair with the 16.9 GB 4-bit `oQ4e` base) or custom Inkling 2 Mini bases. Includes oMLX and PEFT formats. | ~140 MB | [`kaisers/Inkling-2-Mini-Pi-Tuned-LoRA`](https://huggingface.co/kaisers/Inkling-2-Mini-Pi-Tuned-LoRA) |

## Quick start (Native Metal + DFlash 2)

Works across **M1, M2, M3, M4, and M5** Apple Silicon Macs running macOS 15+. You need Node.js 22.19+ and `uv` (no PyTorch, MLX, or oMLX required for the native Metal path).

```sh
git clone https://github.com/Yxonyx/inkling-2-mini-uncensored-pi.git
cd inkling-2-mini-uncensored-pi
uv venv --python 3.12 .venv-nano
uv pip install --python .venv-nano/bin/python -r profiles/pi-native/nano-requirements.txt
npm ci --ignore-scripts
```

Download the native Metal model and the Apache-2.0 DFlash 2 draft model, then launch Pi:

```sh
MODEL=$(.venv-nano/bin/hf download kaisers/Inkling-2-Mini-Uncensored-Pi-Metal --quiet)
DRAFT=$(.venv-nano/bin/hf download incoai/Inkling-2-Mini-DFlash2 --quiet)
sh profiles/pi-native/start-nano.sh "$MODEL" --draft "$DRAFT"
```

### How `start-nano.sh` adapts to your Mac automatically

- **Prebuilt binary with SHA-256 verification:** on first run, downloads `nano-hybrid-v0.3.4-aarch64-macos.tar.gz` (~903 KB) from [Release v0.2.0](https://github.com/Yxonyx/inkling-2-mini-uncensored-pi/releases/tag/v0.2.0) into `.cache/` and checks its pinned SHA-256 before running. You can also build it yourself from upstream [`justrach/nanoattention` v0.3.4](https://github.com/justrach/nanoattention) + [`patches/nanoattention-v0.3.4-hybrid-m2max.patch`](patches/nanoattention-v0.3.4-hybrid-m2max.patch) and point `TINTA_NANO_BIN` to your binary ([build instructions](docs/runtime.md#native-metal-runtime-patched-nanoattention-v034)).
- **Apple Silicon generation auto-detect (`sysctl machdep.cpu.brand_string`):**
  - **M3 / M4 / M5:** uses `profiles/pi-native/nano-presets/inkling.json` (full upstream MMA & `d2_gate` fast paths).
  - **M1 / M2:** uses `profiles/pi-native/nano-presets/inkling-m2.json` (`relative_long_fast=false`, `d2_gate=false`), which avoids Apple AGX Metal compiler crashes on M1/M2 while preserving full Q8 DFlash 2 speed.
- **Unified memory auto-detect (`sysctl hw.memsize`):**
  - **128+ GiB:** `131072` (128K) context, `--lsa`, `batch=4096`.
  - **48–127 GiB:** `131072` (128K) context, `--lsa`, `batch=1024` (~34 GB total GPU memory at 128K; fits comfortably inside 64 GiB).
  - **< 48 GiB:** `16384` (16K) context, `batch=512` (override any setting with `TINTA_NANO_CONTEXT`, `TINTA_NANO_BATCH`, `TINTA_NANO_KNOBS`).
- **Live thinking control:** Pi's reasoning toggle is enabled (`TINTA_EFFORT=none|low|medium|high`, default `low`). The launcher shuts down the local server automatically when Pi exits.

## Precision breakdown

Both full snapshots keep **48.5% of parameters** at 8-bit or full `BF16` precision (26.39B parameters total) rather than using a uniform 4-bit quant.

**Native Metal checkpoint (`kaisers/Inkling-2-Mini-Uncensored-Pi-Metal`, 22.71 GB of weights):**

| Precision | Parameters | Weight size | Layers |
| --- | ---: | ---: | --- |
| **4-bit (`nvfp4`)** | **51.5%** (13.59B) | **33.7%** (7.64 GB) | Routed `experts.w13` (layers 0–19) |
| **8-bit (`mxfp8`)** | **30.9%** (8.15B) | **37.0%** (8.41 GB) | Routed `experts.w2` (all 24 layers, merged AtomicChat uncensored edit) |
| **8-bit (`mxfp8`)** | **10.3%** (2.72B) | **12.3%** (2.80 GB) | Routed `experts.w13` (layers 20–23) |
| **Unquantized (`BF16` / `F32`)** | **7.3%** (1.93B) | **17.0%** (3.86 GB) | Attention (merged `s034` + uncensored `wo_ud`), embeddings (merged uncensored), `unembed`, vision, norms/routers |

In the separate **oMLX/MLX** snapshot ([`kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX`](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX), 23.55 GB of weights), `experts.w2` is stored as `8-bit affine` (39.0% / 9.17 GB) and `s034` stays unmerged in `omlx/`.

**Mac memory guide:** recommended for **48–64+ GiB** Apple Silicon Macs (~24–34 GB unified memory depending on context window). On **24–32 GiB** Macs, use the [standalone s034 LoRA](https://huggingface.co/kaisers/Inkling-2-Mini-Pi-Tuned-LoRA#run-s034-in-pi-on-apple-silicon) on the smaller 16.9 GB 4-bit `oQ4e` base.

## Measured results (M2 Max, 64 GiB, 400 GB/s)

| Track | Comparison / Setup | Measured Result |
| --- | --- | --- |
| **Native Metal + Q8 DFlash 2 (standalone)** | Hybrid Uncensored + `s034`, 4K ctx, 512 coding tokens | **36.3 tok/s** base → **70.1 tok/s** with Q8 DFlash 2 (`4.20 tok/step`) |
| **Native Metal + Q8 DFlash 2 (Pi 1.6.0)** | Live 5-turn tool-calling session (`read` + `bash`) | **56.1–59.2 tok/s** (`4.39–4.73 tok/step`), **0.079 s** warm prefill on 3,619/3,626 prefix reuse |
| **Native Metal 128K context (Pi 1.6.0)** | `131072` ctx + `--lsa` + `batch=1024` + reasoning on | `10.57 GB` KV cache (~34 GB total GPU memory), **45.1 tok/s** cold / **65.6 tok/s** warm decode |
| **oMLX / MLX (Pi 1.6.0)** | Hybrid Uncensored + `s034`, oMLX 0.8.2, up to 3.4K prompt | **~25 tok/s** steady warm decode (**24.6–25.3 tok/s**) and **0.63–0.91 s** warm TTFT |
| **Coding token use (SWE)** | Inkling 2 Mini stock vs. `s034` in Pi 1.6.0, 103 held-out SWE tasks (2 rollouts/task) | **47.1% pass rate in both arms**, **16.5% fewer output tokens per trial** for `s034` |
| **oMLX prefix reuse** | Three paired runs with an identical 4.8K-token prefix | **11.12 s → 0.65 s** median TTFT; **24.2 s → 14.3 s** end-to-end three-read Pi task |

Decode speed scales roughly with Apple Silicon memory bandwidth (faster on M3/M4/M5 Max & Ultra). The SWE token comparison was exploratory (7.4% fewer output tokens on passing trials). [SWE protocol](docs/evaluation.md) · [Runtime measurements](RESULTS.md)

## Alternative: oMLX / MLX runtime

If you prefer MLX through oMLX with modular LoRA loading:

```sh
uv venv --python 3.12 .venv-omlx
uv pip sync --python .venv-omlx/bin/python results/m2-max/omlx-requirements.txt
npm ci --ignore-scripts

MODEL=$(.venv-omlx/bin/hf download kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX --quiet)
TINTA_MEMORY_GUARD=balanced TINTA_LORA_DIR="$MODEL/omlx" \
  sh profiles/pi-native/start.sh "$MODEL"
```

[Full runtime guide (including building `nano` from source)](docs/runtime.md)

## Web search for factual questions

Use search for recent information, niche facts, and claims that need sources. Start Docker with Compose (or point `PI_SEARXNG_URL` at a SearXNG instance with JSON search enabled), then add `--search` to either launcher:

```sh
sh profiles/pi-native/start-nano.sh "$MODEL" --draft "$DRAFT" --search
```

[Search setup and examples](docs/pi-search.md)

## Training

`s034` learned from its own shortest verified solutions, followed by math GRPO and 34 SWE-GRPO updates in Pi. The public `s034` checkpoint predates separate Hungarian language fine-tuning. [Training and evaluation](docs/evaluation.md)

## Architecture

```mermaid
flowchart LR
    subgraph Client["Pi session"]
        U["User"] --> P["Tinta profile (128K, reasoning toggle)"]
        P --> T["Web search tools (--search)"]
    end
    subgraph Metal["Local native Metal host (patched nanoattention v0.3.4)"]
        A["Loopback OpenAI adapter"] --> C["Prefix reuse + LSA KV"] --> I["Inkling 2 Mini Hybrid Uncensored + s034"]
        D["Q8 DFlash 2 drafter"] -.->|"Speculative blocks"| I
    end
    P -->|"Prompt and tool schema"| A
    A -->|"Streamed tokens and tool calls"| P
    T -->|"Parallel queries"| X["SearXNG"]
    X --> W["Public sources"]
    W -.->|"Ranked snippets and passages"| T
    classDef anchor fill:#12483f,stroke:#32a58b,color:#fff,stroke-width:2px
    class P,I anchor
```

> **Responsible use.** An uncensored build may comply with requests the standard model refuses. Limit agent permissions and review proposed actions and generated commands. Search queries reach upstream providers through SearXNG.

## License & Attribution

Tinta is a community project. Pi is an independent coding agent.

- **This repository's code:** [Apache 2.0](LICENSE).
- **Native Metal runtime & adapter (`profiles/pi-native/nano-adapter/`, Release `v0.2.0` binary):** patched from [`justrach/nanoattention` v0.3.4](https://github.com/justrach/nanoattention) under the **MIT License** (see [`profiles/pi-native/nano-adapter/LICENSE`](profiles/pi-native/nano-adapter/LICENSE), [`THIRD_PARTY_NOTICES.md`](profiles/pi-native/nano-adapter/THIRD_PARTY_NOTICES.md), and [`patches/nanoattention-v0.3.4-hybrid-m2max.patch`](patches/nanoattention-v0.3.4-hybrid-m2max.patch)).
- **Model weights:** Thinking Machines Lab [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0), AtomicChat uncensored edit (Apache 2.0), and Inco AI [`Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (Apache 2.0) retain their publishers' terms.

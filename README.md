<img src="assets/inkling-uncensored-cover.png" width="1200" alt="Inkling 2 Mini Uncensored MLX, with the bundled s034 Pi LoRA for Apple Silicon.">

# Inkling 2 Mini Uncensored MLX + Pi LoRA

Run the full uncensored [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) checkpoint with **s034**, a rank-16 LoRA tuned for token-efficient coding in [Pi](https://github.com/earendil-works/pi). We recommend Pi because its tool format and workflow were used for both training and the SWE evaluation.

> **Experimental project.** The work so far has focused on experimentation and evaluation. Further fine-tuning is likely.

**[Download the full MLX model](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX)** · **[Quick start](#quick-start)** · **[Web search](#web-search-for-factual-questions)** · **[Benchmark data](RESULTS.md)**

## What to download

| Component | Use |
| --- | --- |
| **Full uncensored MLX model + s034** | The [complete snapshot](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX) includes the **hybrid 4-bit / 8-bit / BF16** model (48.5% of parameters at 8-bit or full precision; 67.6% of weight bytes), with the AtomicChat uncensored edit merged, and the s034 adapter in `omlx/`. About 23.7 GB. |
| **Standalone s034 Pi LoRA** | Download the [adapter](https://huggingface.co/kaisers/Inkling-2-Mini-Pi-Tuned-LoRA) in oMLX or PEFT format to use with a compatible base. |

### Precision breakdown

The full MLX snapshot is a **hybrid 4-bit / 8-bit / BF16** build (26.39B parameters, 23.55 GB of weights), not a uniform 4-bit quant:

| Precision | Parameters | Weight size | Layers |
| --- | ---: | ---: | --- |
| **4-bit (`nvfp4`)** | **51.5%** (13.59B) | **32.5%** (7.64 GB) | Routed `experts.w13` (layers 0–19) |
| **8-bit (`affine`)** | **30.9%** (8.15B) | **39.0%** (9.17 GB) | Routed `experts.w2` (all 24 layers, merged uncensored edit) |
| **8-bit (`mxfp8`)** | **10.3%** (2.72B) | **11.9%** (2.80 GB) | Routed `experts.w13` (layers 20–23) |
| **Unquantized (`BF16` / `F32`)** | **7.3%** (1.93B) | **16.7%** (3.92 GB) | Attention, embeddings, `lm_head`, vision, norms/routers |

Attention, embeddings, `lm_head`, and vision stay in full `BF16`, while the merged uncensored `experts.w2` weights are stored as `8-bit affine` instead of being re-quantized to 4-bit — preserving quality where 4-bit hurts most, while keeping `s034` modular in `omlx/`.

**Mac memory guide:** recommended for **48–64+ GiB** Apple Silicon Macs (~23–27 GB unified memory in use with active context). On **24–32 GiB** Macs, use the [standalone s034 LoRA](https://huggingface.co/kaisers/Inkling-2-Mini-Pi-Tuned-LoRA#run-s034-in-pi-on-apple-silicon) on the smaller 16.9 GB 4-bit `oQ4e` base.

## Measured on two separate tracks

| | Comparison | Result |
|---|---|---|
| **Coding token use** | Inkling 2 Mini stock vs. s034 in Pi 1.6.0, 103 held-out SWE tasks, two rollouts per task | **47.1% pass rate in both arms** and **16.5% fewer output tokens per trial** for s034 |
| **Repeated-request latency** | oMLX prefix reuse, three paired runs with an identical 4.8K-token prefix | **11.12 s → 0.65 s** median to the first streamed token |
| **Local end-to-end time** | Exact prefix reuse off vs. on, one three-read Pi task on an M2 Max with 64 GiB | **24.2 s → 14.3 s** |
| **Full hybrid uncensored + s034 in Pi** | Live Pi session on an actively used M2 Max (400 GB/s, 64 GiB), oMLX 0.8.2, up to 3.4K prompt tokens | **~25 tok/s** steady warm decode (**24.6–25.3 tok/s** across turns 4–9) and **0.63–0.91 s** warm TTFT on prefix-cache hits *(vs. **37.8–40.6 tok/s** on 4-bit `oQ4e`; scales with bandwidth on M3/M4/M5 Max & Ultra)* |

The SWE token comparison was exploratory. Its estimate on passing trials was 7.4% fewer output tokens. The local runtime figures use fixed weights. The native prefix test reproduced the same generated token IDs, sampled log probabilities, and stop reasons. [SWE protocol](docs/evaluation.md) · [Runtime measurements](RESULTS.md)

## Quick start

On Apple Silicon, use MLX through oMLX to keep inference on the Mac. Prompt-prefix caching reuses matching context across requests, which helps when Pi resends tool definitions and conversation history. You’ll need macOS 15 or later, Node.js 22.19 or later, `uv`, and the Hugging Face `hf` CLI.

```sh
git clone https://github.com/Yxonyx/inkling-2-mini-uncensored-pi.git
cd inkling-2-mini-uncensored-pi
uv venv --python 3.12 .venv-omlx
uv pip sync --python .venv-omlx/bin/python results/m2-max/omlx-requirements.txt
npm ci --ignore-scripts
```

Download the full MLX snapshot and launch Pi with the included s034 adapter. This setup was smoke-tested on an M2 Max with 64 GiB of unified memory.

```sh
MODEL=$(hf download kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX --quiet)
TINTA_MEMORY_GUARD=balanced TINTA_LORA_DIR="$MODEL/omlx" \
  sh profiles/pi-native/start.sh "$MODEL"
```

The launcher opens an isolated Pi profile and shuts down the services it started when Pi exits. [Runtime guide](docs/runtime.md)

## Web search for factual questions

Use search for recent information, niche facts, and claims that need sources. The Pi extension gives the compact model ranked links and short passages it can cite. Start Docker with Compose, or point `PI_SEARXNG_URL` at a SearXNG instance with JSON search enabled. Then rerun the launch command with `--search`.

```sh
TINTA_MEMORY_GUARD=balanced TINTA_LORA_DIR="$MODEL/omlx" \
  sh profiles/pi-native/start.sh "$MODEL" --search
```

Try asking Pi to look something up and cite its sources. Coding sessions can use the launch command above without search. [Search setup and examples](docs/pi-search.md)

## Use s034 on the original base

The standalone adapter card includes a quick start with a smaller MLX Community oQ4e snapshot of the original base. [Standalone s034 setup](https://huggingface.co/kaisers/Inkling-2-Mini-Pi-Tuned-LoRA#run-s034-in-pi-on-apple-silicon)

## Training

s034 learned from its own shortest verified solutions, followed by math GRPO and 34 SWE-GRPO updates in Pi. The public s034 checkpoint predates the separate Hungarian language fine-tuning. [Training and evaluation](docs/evaluation.md)

## Architecture

```mermaid
flowchart LR
    subgraph Client["Pi session"]
        U["User"] --> P["Tinta profile"]
        P --> T["Web search tools (--search)"]
    end
    subgraph MLX["Local MLX host"]
        A["Loopback API"] --> C["Exact prefix reuse"] --> I["Inkling 2 Mini with selected LoRA"]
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

## License

Tinta is a community project. Pi is an independent coding agent. This repository's code uses [Apache 2.0](LICENSE). Model weights and dependencies retain their publishers' terms.

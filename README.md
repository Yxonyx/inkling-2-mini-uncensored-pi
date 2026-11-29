<img src="assets/inkling-mlx-banner.png" width="1200" alt="Inkling 2 Mini Pi LoRA for Apple Silicon. Fast local inference with MLX. Tested on uncensored MLX.">

# Inkling 2 Mini Pi LoRA

**s034** is a rank-16 LoRA for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), tuned for token-efficient coding in [Pi](https://github.com/earendil-works/pi). We recommend Pi because its tool format and workflow were used for both training and the SWE evaluation.

> **Experimental project.** The work so far has focused on experimentation and evaluation. Further fine-tuning is likely.

**[Download s034 on Hugging Face](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-MLX-Pi-LoRA)** · **[Quick start](#quick-start)** · **[Web search](#web-search-for-factual-questions)** · **[Benchmark data](RESULTS.md)**

## What to download

| Component | Use |
| --- | --- |
| **s034 Pi LoRA** | Use the `omlx/` export on Apple Silicon. The [same download](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-MLX-Pi-LoRA) also contains PEFT weights for the pinned original Inkling checkpoint. |
| **Base model** | Start with the public [Inkling 2 Mini oQ4e snapshot](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp), pinned below. |
| **Uncensored MLX compatibility** | s034 loaded and responded in Pi with a local uncensored base. If you already have a compatible uncensored oMLX snapshot, pass its path to the same launcher. The public download contains the standalone s034 adapter. |

## Measured on two separate tracks

| | Comparison | Result |
|---|---|---|
| **Coding token use** | Inkling 2 Mini stock vs. s034 in Pi 1.6.0, 103 held-out SWE tasks, two rollouts per task | **47.1% pass rate in both arms** and **16.5% fewer output tokens per trial** for s034 |
| **Local end-to-end time** | Exact prefix reuse off vs. on, one three-read Pi task on an M2 Max with 64 GiB | **24.2 s → 14.3 s** |
| **Repeated-request latency** | oMLX prefix reuse, three paired runs with an identical 4.8K-token prefix | **11.12 s → 0.65 s** median to the first streamed token |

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

Download the public base (about 16.9 GB) and the oMLX adapter, then launch Pi.

```sh
MODEL=$(hf download mlx-community/Inkling-2-Mini-oQ4e-mtp \
  --revision 3eea042751cd296b7266628a8342c1749242e1fe --quiet)
ADAPTER=$(hf download kaisers/Inkling-2-Mini-Uncensored-MLX-Pi-LoRA --include 'omlx/*' --quiet)
TINTA_LORA_DIR="$ADAPTER/omlx" sh profiles/pi-native/start.sh "$MODEL"
```

The launcher opens an isolated Pi profile and shuts down the services it started when Pi exits. [Runtime guide](docs/runtime.md)

## Web search for factual questions

Use search for recent information, niche facts, and claims that need sources. The Pi extension gives the compact model ranked links and short passages it can cite. Start Docker with Compose, or point `PI_SEARXNG_URL` at a SearXNG instance with JSON search enabled. Then rerun the launch command with `--search`.

```sh
TINTA_LORA_DIR="$ADAPTER/omlx" sh profiles/pi-native/start.sh "$MODEL" --search
```

Try asking Pi to look something up and cite its sources. Coding sessions can use the launch command above without search. [Search setup and examples](docs/pi-search.md)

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

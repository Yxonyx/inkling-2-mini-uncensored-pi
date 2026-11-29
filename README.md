<img src="assets/tinta-banner.svg" width="1200" alt="Tinta for Pi. Inkling 2 Mini uncensored setup, optimized for Apple Silicon.">

# Inkling 2 Mini Uncensored for Pi

Tinta is a community project for running [Thinking Machines Lab’s Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with the [Pi coding agent](https://github.com/earendil-works/pi). It combines token-efficient Pi LoRAs with an optional uncensored setup and MLX inference optimized for Apple Silicon. MLX reuses the exact shared prompt prefix across turns. A separate Pi extension adds web search with ranked sources and short excerpts.

> **Experimental project.** The work so far has focused on experimentation and evaluation. Further fine-tuning is likely.

**[Quick start](#quick-start)** · **[Benchmark data](RESULTS.md)** · **[Download the published preview](https://github.com/Yxonyx/inkling-2-mini-uncensored-pi/releases/tag/v0.1.0)**

[Magyar nyelvű projektoldal](https://github.com/Yxonyx/inkling-2-mini-uncensored-pi-hu)

## Measured on two separate tracks

| | Comparison | Result |
|---|---|---|
| **Coding token use** | Inkling 2 Mini stock vs. s034 in Pi 1.6.0, 103 held-out SWE tasks, two rollouts per task | **47.1% pass rate in both arms** and **16.5% fewer output tokens per trial** for s034 |
| **Local end-to-end time** | Exact prefix reuse off vs. on, one three-read Pi task on an M2 Max with 64 GiB | **24.2 s → 14.3 s** |
| **Repeated-request latency** | oMLX prefix reuse, three paired runs with an identical 4.8K-token prefix | **11.12 s → 0.65 s** median to the first streamed token |

The SWE token comparison was exploratory. Its estimate on passing trials was 7.4% fewer output tokens. The local runtime figures use fixed weights. The native prefix test reproduced the same generated token IDs, sampled log probabilities, and stop reasons. [SWE protocol](docs/evaluation.md) · [Runtime measurements](RESULTS.md)

## Quick start

Install the [pinned dependencies](docs/runtime.md#setup) and download a compatible Inkling snapshot. Start Pi in its own profile, with a loopback model server:

```sh
sh profiles/pi-native/start.sh /path/to/inkling-snapshot
```

Add `--search` to enable the SearXNG extension. We recommend it for factual questions in both English and Hungarian. It gives the compact model sources to check current details and facts it may recall unreliably. The launcher stops its services when Pi exits. [Search setup](docs/pi-search.md) · [Native MLX and oMLX guides](docs/runtime.md)

## Models

| Variant | Use | Status |
|---|---|---|
| [Bilingual attention LoRA v0.1.0](results/adapter-v0.1.0.md) | Try the published MLX preview | [Download](https://github.com/Yxonyx/inkling-2-mini-uncensored-pi/releases/tag/v0.1.0) |
| [Inkling-2-Mini-Pi-LoRA](model-cards/Inkling-2-Mini-Pi-LoRA.md) | Coding in Pi | s034 release candidate |
| [Inkling-2-Mini-Pi-HU-LoRA](model-cards/Inkling-2-Mini-Pi-HU-LoRA.md) | Hungarian conversation and optional search | HU-R1 release candidate |

The Pi adapter learns from its own shortest verified solutions and then trains with on-policy math and SWE GRPO. The Hungarian variant builds on it with supervised fine-tuning on 2,591 DeepSeek responses. Both adapters work with the separate Pi search extension.

Both release candidates completed a local Pi smoke test on the same uncensored MLX checkpoint. In that configuration, the fine-tuning is intended to support task performance and token efficiency. The SWE figures above are from the original base. The published v0.1.0 preview is an earlier checkpoint.

## Architecture

```mermaid
flowchart LR
    subgraph Client["Pi session"]
        U["User"] --> P["Tinta profile"]
        P --> T["Optional search tools"]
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

[Training lineage and the evaluation plan](docs/evaluation.md)

> **Responsible use.** An uncensored build may comply with requests the standard model refuses. Limit agent permissions and review proposed actions and generated commands. Search queries reach upstream providers through SearXNG.

## License

Tinta is a community project. Pi is an independent coding agent. This repository's code uses [Apache 2.0](LICENSE). Model weights and dependencies retain their publishers' terms.

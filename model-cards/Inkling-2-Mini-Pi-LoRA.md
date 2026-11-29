# Inkling 2 Mini Pi LoRA · s034

A rank-16 community LoRA for Inkling 2 Mini, trained with self-distillation and on-policy GRPO for Pi. **In Pi 1.6.0, s034 matched the base model’s 47.1% SWE pass rate while using 16.5% fewer output tokens per trial.**

**[Download the standalone s034 adapter](https://huggingface.co/kaisers/Inkling-2-Mini-Pi-Tuned-LoRA)** · **[Full uncensored MLX model with s034](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX)**

## Training and results

The model first learned from its own shortest verified solutions. It then trained with math GRPO and 34 SWE-GRPO updates in Pi. Hidden tests scored the repository fixes. s034 predates the separate Hungarian language fine-tuning.

The paired SWE benchmark covered 103 held-out tasks across two attempts per task. Separate checks found modest gains in held-out math, science and HumanEval+. [Evaluation details](../docs/evaluation.md)

## Local use

We recommend Pi because its tool format and workflow were used for training and SWE evaluation. On Apple Silicon, the oMLX launcher reuses matching context across requests. For current information and factual questions, enable the Pi search extension to retrieve sources and short passages. [Quick start](../README.md#quick-start) · [Web search](../docs/pi-search.md)

s034 loaded and responded in a Pi smoke test on a local uncensored MLX base. The published SWE figures come from the original Inkling 2 Mini base. Review actions proposed by an uncensored agent before running them.

The base model is [Thinking Machines Lab’s Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), distributed under Apache 2.0.

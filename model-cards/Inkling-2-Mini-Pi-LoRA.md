# Inkling 2 Mini Pi LoRA

A rank-16 community LoRA for Inkling 2 Mini, trained with self-distillation and on-policy GRPO for Pi. **In Pi 1.6.0, s034 matched the base model’s 47.1% SWE pass rate while using 16.5% fewer output tokens per trial.**

**[Download weights on Hugging Face](https://huggingface.co/kaisers/Inkling-2-Mini-Pi-LoRA)**

## Training and results

The model first learned from its own shortest verified solutions. It then trained with math GRPO and 34 SWE-GRPO updates in Pi. Hidden tests scored the repository fixes.

The paired SWE benchmark covered 103 held-out tasks across two attempts per task. Separate checks found modest gains in held-out math, science and HumanEval+. [Evaluation details](../docs/evaluation.md)

## Local use

Tinta pairs the LoRA with exact prompt-prefix reuse in MLX on Apple Silicon. The optional [Pi search extension](../docs/pi-search.md) returns sources and short excerpts for fact checks.

The local uncensored configuration uses the LoRA to help preserve task performance after the weight edit and keep token use lean. The published SWE figures come from the original Inkling 2 Mini base. Both adapters completed a local Pi smoke test on the uncensored checkpoint. Review actions proposed by an uncensored agent before running them.

The base model is [Thinking Machines Lab’s Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), distributed under Apache 2.0.

# s034 training and evaluation

```mermaid
flowchart TB
    Base["Thinking Machines Inkling 2 Mini"] --> Short["Self-distillation with replay"] --> Math["Math GRPO"] --> SWE["Pi SWE warm-up and 34 GRPO updates"]
    SWE --> S034["Public Pi LoRA · s034"]
    S034 --> Eval["Paired SWE and token-use evaluation on original base"]
    S034 --> Smoke["Local Pi smoke test"]
    Base -->|"Separate third-party weight delta"| Merge["Local uncensored MLX base"] --> Smoke
    classDef focus fill:#12483f,stroke:#319880,color:#fff,stroke-width:2px
    class SWE,Eval focus
```

The SWE line uses Pi 1.6.0 and rank-16 attention LoRA. The s034 evaluation uses 103 held-out tasks, two rollouts per arm and the same graders.

The initial curriculum combined verified short solutions with 100 replay examples from the earlier bilingual preview, including material adapted from Aya and NVIDIA Open-SWE-Traces. s034 predates the separate DeepSeek-supervised Hungarian fine-tune. [Replay data credits](../results/adapter-v0.1.0.md)

| s034 vs. stock | Effect | Analysis |
| --- | ---: | --- |
| SWE pass rate | 47.09% in both arms | Prespecified paired test, one-sided p = 0.566 |
| Output tokens per trial | 0.835× | Exploratory, p = 0.0001, lower on 68/103 tasks |
| Output tokens on passing trials | 0.926× | Exploratory, p = 0.079, 47 comparable tasks |
| Tool calls per trial | −2.05 | Exploratory |

The exploratory output-token ratio against the preceding math-GRPO checkpoint was 0.981×. The 16.5% reduction describes the full line against stock. The math-GRPO checkpoint scored 129/150 vs. 122/150 in DAPO math at a 4K limit and 78/100 vs. 74/100 in science at an 8K limit. The separate combined 8K math/science comparison used 0.891× as many tokens as stock.

Separate single-turn checks on the original base show modest improvements.

| Check | Stock | s034 |
| --- | ---: | ---: |
| Held-out math | 93/100 | 95/100 |
| Held-out science | 74/100 | 77/100 |
| HumanEval+ pass@1 | 147/164 | 151/164 |

## Combined checkpoint validation

s034 loaded and responded in Pi with the uncensored MLX checkpoint. The SWE and token-use figures above were measured on the original base. [Full MLX snapshot and bundled s034](https://huggingface.co/kaisers/Inkling-2-Mini-Uncensored-Pi-Tuned-MLX)

For a full combined-checkpoint evaluation, run s034 with the original and reduced-refusal bases, each with the adapter off and on. Freeze the test tasks first. Keep the grader, Pi tools, sampling and limits identical. Report scores and output tokens across all trials and on passes. Include SWE on untouched repositories and held-out math and science. The comparison measures how much the fine-tune offsets any quality changes from the weight edit and whether token savings carry over.

Run the comparison at matching precision. Derive each GGUF quantization from the same validated higher-precision merge, then rerun the guards for each file. The reduced-refusal reference uses the [AtomicChat LoRA](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF). Preserve its source and license in release notices.

## Search evaluation

Compare the same model without search, with ranked snippets, and with selected passages. Track blinded answer correctness, citation support, network requests and elapsed time. Keep search disabled when reproducing the SWE comparison.

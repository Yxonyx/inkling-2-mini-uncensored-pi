# Inkling 2 Mini Pi LoRA

Community adaptation of Thinking Machines Lab's Inkling 2 Mini for the Pi coding agent. Release draft.

This rank-16 attention LoRA targets fewer tokens on coding tasks. The s034 checkpoint follows math GRPO, a SWE warm-up and 34 SWE-GRPO updates. SWE rewards came from the task graders.

In Pi 1.6.0, stock and s034 both scored 47.09% across 103 held-out tasks with two rollouts per task. Exploratory paired analysis found 16.5% fewer output tokens per trial and 7.4% fewer on passing trials. See the [evaluation protocol](../docs/evaluation.md). Other agents need their own evaluation.

The [Tinta Pi profile](../profiles/pi-native/models.json) and [optional search extension](../docs/pi-search.md) are separate from the model weights. The local uncensored Inkling variant can use this LoRA as a session-start option. The SWE and token figures above describe the original base. Evaluate the combined variant separately and supervise agent actions when using an uncensored build.

The base is [Thinking Machines Lab Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), distributed under Apache 2.0.

"""Convert an Inkling 2 Mini PEFT LoRA export to oMLX's fused attention layout and test it.

oMLX applies LoRA as base(x) + x @ A.T @ B on dense decoder projections and keeps the
quantized base untouched. Its Inkling loader fuses the original attention matrices:

  sliding layers  attn.in_proj = wq_du | wk_dv | wv_dv | wr_du | gate_attn | attn_sink_proj
  full layers     attn.q_proj  = wq_du | wr_du | gate_attn | attn_sink_proj
                  attn.k_proj  = wk_dv | k_sconv.weight_proj
                  attn.v_proj  = wv_dv | v_sconv.weight_proj
  all layers      attn.o_proj  = wo_ud

A fused projection gets the stacked A matrices and a block-diagonal B, with each part's
PEFT scale folded into its block. The result is exact: every output row receives the
same update it would get from its own unfused adapter. MoE experts, the router, the
loop controllers and the unembedding cannot be served by oMLX and are refused.

Run with the oMLX environment:
  .venv-omlx/bin/python -m adaptation.mlx_adapter convert EXPORT_DIR OUT_DIR --model SNAPSHOT
  .venv-omlx/bin/python -m adaptation.mlx_adapter check --model SNAPSHOT [--adapter EXPORT_DIR]
"""

import argparse
import json
import math
import re
import tempfile
from pathlib import Path

PEFT_KEY = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.llm\.|language_model\.)?"
    r"layers\.(\d+)\.(.+)\.lora_([AB])(?:\.default)?\.weight$"
)
SLIDING = {"attn.in_proj": ("attn.wq_du", "attn.wk_dv", "attn.wv_dv", "attn.wr_du", "attn.gate_attn", "attn.attn_sink_proj")}
FULL = {
    "attn.q_proj": ("attn.wq_du", "attn.wr_du", "attn.gate_attn", "attn.attn_sink_proj"),
    "attn.k_proj": ("attn.wk_dv", "attn.k_sconv.weight_proj"),
    "attn.v_proj": ("attn.wv_dv", "attn.v_sconv.weight_proj"),
}
SHARED = {"attn.o_proj": ("attn.wo_ud",)}
REFUSED = (
    ("mlp.experts", "MoE expert LoRA (train with train_mlp=False)"),
    ("mlp.gate", "the MoE router"),
    ("controllers", "the loop controllers"),
)


def text_config(snapshot):
    config = json.loads((Path(snapshot) / "config.json").read_text())
    return config.get("text_config", config)


def part_widths(text):
    heads, kv, head_dim = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    dq, dkv = heads * head_dim, kv * head_dim
    return {
        "attn.wq_du": dq, "attn.wk_dv": dkv, "attn.wv_dv": dkv, "attn.wr_du": heads * text["d_rel"],
        "attn.gate_attn": dq, "attn.attn_sink_proj": heads,
        "attn.k_sconv.weight_proj": kv * text["sconv_kernel_size"],
        "attn.v_sconv.weight_proj": kv * text["sconv_kernel_size"], "attn.wo_ud": text["hidden_size"],
    }


def layout(text, layer):
    if text.get("swa_num_attention_heads", text["num_attention_heads"]) != text["num_attention_heads"]:
        raise ValueError("Sliding and full attention widths differ; extend part_widths first")
    fused = SLIDING if layer in set(text["local_layer_ids"]) else FULL
    return {**fused, **SHARED}


def peft_scale(config, module, rank):
    alpha = float(config["lora_alpha"])
    for pattern, value in (config.get("alpha_pattern") or {}).items():
        if re.match(rf"(.*\.)?({pattern})$", module):
            alpha = float(value)
            break
    return alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)


def read_peft(directory):
    import mlx.core as mx

    directory = Path(directory)
    config = json.loads((directory / "adapter_config.json").read_text())
    if str(config.get("peft_type", "")).upper() != "LORA":
        raise ValueError("Expected a PEFT LoRA adapter")
    for key in ("use_dora", "modules_to_save", "target_parameters", "lora_bias", "fan_in_fan_out"):
        if config.get(key):
            raise ValueError(f"PEFT option {key} cannot be served by oMLX")
    if config.get("bias") not in (None, "none"):
        raise ValueError("Adapters that train biases cannot be served by oMLX")
    pairs, foreign = {}, []
    for key, value in mx.load(str(directory / "adapter_model.safetensors")).items():
        match = PEFT_KEY.match(key)
        if match is None:
            foreign.append(key)
            continue
        layer, part, side = int(match.group(1)), match.group(2), match.group(3)
        for prefix, label in REFUSED:
            if part.startswith(prefix):
                raise ValueError(f"{key} targets {label}, which oMLX cannot serve")
        pairs.setdefault((layer, part), {})[side] = value
    if foreign:
        raise ValueError(f"Unrecognized adapter tensors, e.g. {foreign[:3]}")
    if not pairs:
        raise ValueError("The adapter holds no LoRA tensors")
    return config, pairs


def fuse(config, pairs, text):
    """Return oMLX mlx-format tensors {model.layers.N.attn.X.lora_a|lora_b}."""
    import mlx.core as mx

    widths, hidden, out = part_widths(text), text["hidden_size"], {}
    used = set()
    for layer in range(text["num_hidden_layers"]):
        for target, parts in layout(text, layer).items():
            present = [part for part in parts if (layer, part) in pairs]
            if not present:
                continue
            a_blocks, b_rows, rank_total = [], [], sum(pairs[(layer, part)]["A"].shape[0] for part in present)
            col = 0
            for part in parts:
                width = widths[part]
                if part not in present:
                    b_rows.append(mx.zeros((width, rank_total), dtype=mx.float32))
                    continue
                pair = pairs[(layer, part)]
                if set(pair) != {"A", "B"}:
                    raise ValueError(f"layers.{layer}.{part} lacks its LoRA A or B")
                a, b = pair["A"].astype(mx.float32), pair["B"].astype(mx.float32)
                rank = a.shape[0]
                if a.shape != (rank, hidden if part != "attn.wo_ud" else text["num_attention_heads"] * text["head_dim"]) or b.shape != (width, rank):
                    raise ValueError(f"layers.{layer}.{part} has A {a.shape} and B {b.shape}")
                block = mx.zeros((width, rank_total), dtype=mx.float32)
                block[:, col:col + rank] = b * peft_scale(config, f"layers.{layer}.{part}", rank)
                b_rows.append(block)
                a_blocks.append(a)
                col += rank
                used.add((layer, part))
            name = f"model.layers.{layer}.{target}"
            out[f"{name}.lora_a"] = mx.concatenate(a_blocks, axis=0).T
            out[f"{name}.lora_b"] = mx.concatenate(b_rows, axis=0).T
    unused = sorted(set(pairs) - used)
    if unused:
        raise ValueError(f"Adapter tensors outside the attention layout: {unused[:3]}")
    return out


def convert(export, output, snapshot):
    import mlx.core as mx

    text = text_config(snapshot)
    config, pairs = read_peft(export)
    tensors = fuse(config, pairs, text)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    mx.save_safetensors(str(output / "adapters.safetensors"), tensors)
    (output / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "lora", "lora_parameters": {"scale": 1.0},
        "base_model": config.get("base_model_name_or_path"), "source": "peft-fused-for-omlx",
        "source_rank": config.get("r"), "fused_modules": len(tensors) // 2,
    }, indent=2) + "\n")
    return {"modules": len(tensors) // 2, "source_pairs": len(pairs), "output": str(output)}


def synthetic_peft(directory, text, rank=16, alpha=32, zero=False, seed=0):
    """Write a random attention-only PEFT adapter with original Inkling names."""
    import mlx.core as mx

    mx.random.seed(seed)
    widths, tensors = part_widths(text), {}
    in_width = {"attn.wo_ud": text["num_attention_heads"] * text["head_dim"]}
    for layer in range(text["num_hidden_layers"]):
        for parts in layout(text, layer).values():
            for part in parts:
                if "sconv" in part:
                    continue
                key = f"base_model.model.model.llm.layers.{layer}.{part}"
                tensors[f"{key}.lora_A.weight"] = (mx.random.normal((rank, in_width.get(part, text["hidden_size"]))) * 0.02).astype(mx.bfloat16)
                b = mx.zeros((widths[part], rank)) if zero else mx.random.normal((widths[part], rank)) * 0.02
                tensors[f"{key}.lora_B.weight"] = b.astype(mx.bfloat16)
    directory.mkdir(parents=True)
    mx.save_safetensors(str(directory / "adapter_model.safetensors"), tensors)
    (directory / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": rank, "lora_alpha": alpha, "bias": "none",
        "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini",
    }))


def load_model(snapshot):
    from omlx.patches.inkling2 import apply_inkling2_patch

    if not apply_inkling2_patch():
        raise RuntimeError("Could not register the oMLX Inkling model")
    from mlx_lm import load

    return load(str(snapshot))


def logits(model, tokens, vocab):
    import mlx.core as mx

    out = model(mx.array([tokens]))
    out = out.logits if hasattr(out, "logits") else out
    # Padded vocabulary rows are -inf in every arm; compare only real tokens.
    out = out[0, :, :vocab].astype(mx.float32)
    mx.eval(out)
    return out


def module_check(model, peft_dir, text):
    """Compare each wrapped projection's update to the unfused per-part LoRA."""
    import mlx.core as mx
    from omlx.lora_adapters import _decoder_layers

    config, pairs = read_peft(peft_dir)
    layers, widths, worst = _decoder_layers(model), part_widths(text), 0.0
    x = mx.random.normal((3, text["hidden_size"])).astype(mx.bfloat16)
    xo = mx.random.normal((3, text["num_attention_heads"] * text["head_dim"])).astype(mx.bfloat16)
    for layer in sorted({min(text["local_layer_ids"]), min(set(range(text["num_hidden_layers"])) - set(text["local_layer_ids"]))}):
        for target, parts in layout(text, layer).items():
            wrapped = dict(layers[layer].named_modules())[target]
            inp = xo if target == "attn.o_proj" else x
            got = (wrapped(inp) - wrapped.base(inp)).astype(mx.float32)
            want, row = [], 0
            for part in parts:
                pair = pairs.get((layer, part))
                if pair is None:
                    want.append(mx.zeros((inp.shape[0], widths[part])))
                else:
                    a, b = pair["A"].astype(mx.float32), pair["B"].astype(mx.float32)
                    want.append(inp.astype(mx.float32) @ a.T @ b.T * peft_scale(config, part, a.shape[0]))
            want = mx.concatenate(want, axis=1)
            error = (mx.abs(got - want).max() / (mx.abs(want).max() + 1e-6)).item()
            worst = max(worst, error)
    return worst


def check(snapshot, export=None, prompt="def add(a, b):\n    return"):
    import mlx.core as mx
    from omlx.lora_adapters import apply_adapter

    text = text_config(snapshot)
    report = {"model": str(snapshot)}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model, tokenizer = load_model(snapshot)
        tokens = tokenizer.encode(prompt)
        vocab = text.get("unpadded_vocab_size", text["vocab_size"])
        base = logits(model, tokens, vocab)
        cases = [("synthetic_zero", True), ("synthetic_random", False)] if export is None else [("export", None)]
        for label, zero in cases:
            if zero is None:
                peft = Path(export)
            else:
                peft = tmp / f"{label}-peft"
                synthetic_peft(peft, text, zero=zero)
            fused = tmp / f"{label}-omlx"
            converted = convert(peft, fused, snapshot)
            model, _ = load_model(snapshot)
            wrapped = apply_adapter(model, fused)
            adapted = logits(model, tokens, vocab)
            diff = mx.abs(adapted - base)
            entry = {
                "fused_modules": converted["modules"], "wrapped_projections": wrapped,
                "max_logit_delta": diff.max().item(), "mean_logit_delta": diff.mean().item(),
                "next_token_same": int(mx.argmax(adapted[-1]).item()) == int(mx.argmax(base[-1]).item()),
                "module_relative_error": module_check(model, peft, text),
            }
            report[label] = entry
            del model
            mx.clear_cache()
    if export is None:
        zero, rand = report["synthetic_zero"], report["synthetic_random"]
        report["passed"] = (zero["max_logit_delta"] == 0.0 and rand["max_logit_delta"] > 0
                            and rand["module_relative_error"] < 0.02
                            and zero["wrapped_projections"] == rand["wrapped_projections"] == rand["fused_modules"])
    else:
        entry = report["export"]
        report["passed"] = entry["max_logit_delta"] > 0 and entry["module_relative_error"] < 0.02
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("convert")
    one.add_argument("export", type=Path)
    one.add_argument("output", type=Path)
    one.add_argument("--model", type=Path, required=True)
    two = sub.add_parser("check")
    two.add_argument("--model", type=Path, required=True)
    two.add_argument("--adapter", type=Path, help="PEFT export to test instead of synthetic adapters")
    args = parser.parse_args()
    if args.command == "convert":
        result = convert(args.export, args.output, args.model)
    else:
        result = check(args.model, args.adapter)
    print(json.dumps(result, indent=2))
    if args.command == "check" and not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

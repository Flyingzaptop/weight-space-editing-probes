"""Find a failure direction, edit the weights that write it, measure before and after.

    python -m wsp --model <hub id or local dir> [options]

Steps (forward passes only, no gradients):
1. measure the test prompts and the reference loss on the unedited model;
2. answer the dev prompts, flag repetition loops, read every MLP's writes and activations at
   loop positions vs clean answers (or load a saved edit with ``--spec``);
3. per chosen layer, remove the failure direction from the write vectors of the top-k neurons
   (optionally also scale attention heads);
4. measure the test prompts and the reference loss again; print a JSON report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from wsp.arch import locate
from wsp.edit import (
    apply_record,
    choose_layers,
    layer_separation,
    load_record,
    make_spec,
    save_edit,
)
from wsp.probe import FORWARDS, collect, generate_all, reference_loss
from wsp.prompts import REFERENCE_TEXTS, loop_prompts, read_texts, split_texts

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def parse_layers(text: str, n_layers: int) -> tuple[str, list[int] | int]:
    """``auto:N`` -> ("auto", N); ``all`` -> every layer; ``3,5,7`` -> those layers."""
    text = text.strip()
    if text.startswith("auto"):
        n = int(text.split(":", 1)[1]) if ":" in text else 3
        return "auto", max(1, n)
    if text == "all":
        return "list", list(range(n_layers))
    layers = [int(x) for x in text.split(",") if x.strip()]
    bad = [x for x in layers if not 0 <= x < n_layers]
    if bad or not layers:
        raise SystemExit(f"--layers: invalid layer ids {bad or text!r} (model has {n_layers})")
    return "list", layers


def parse_heads(text: str) -> list[tuple[int, int]]:
    """``"4:1,6:3"`` -> [(4, 1), (6, 3)]."""
    heads = []
    for item in filter(None, (x.strip() for x in text.split(","))):
        layer, head = item.split(":")
        heads.append((int(layer), int(head)))
    return heads


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m wsp", description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="Hugging Face hub id or local directory")
    ap.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--prompts", type=Path, help="one prompt per line (.txt) or .jsonl with 'text'")
    ap.add_argument("--reference", type=Path, help="reference texts for the loss check")
    ap.add_argument("--template", default="{prompt}\n", help="prompt format when not --chat")
    ap.add_argument("--chat", action="store_true", help="use the tokenizer's chat template")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ban", default="", help="comma-separated token ids never sampled")
    ap.add_argument("--layers", default="auto:3", help="auto:N, all, or comma-separated ids")
    ap.add_argument("--k", type=int, default=16, help="neurons edited per layer (0 = no MLP edit)")
    ap.add_argument("--alpha", type=float, default=1.0, help="share of the direction removed")
    ap.add_argument("--max-pos", type=int, default=4000, help="positions kept per contrast side")
    ap.add_argument("--heads", default="", help="attention heads to scale, e.g. 4:1,6:3")
    ap.add_argument("--gamma", type=float, default=0.0, help="scale for --heads (0 = ablate)")
    ap.add_argument("--spec", type=Path, help="apply a saved wsp_edit.json instead of probing")
    ap.add_argument("--mlp-out", help="path of the MLP output projection inside a layer")
    ap.add_argument("--attn-out", help="path of the attention output projection inside a layer")
    ap.add_argument("--show", type=int, default=3, help="test answers printed before / after")
    ap.add_argument("--save", type=Path, help="write the edited checkpoint + edit record here")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.save is not None and args.save.exists():
        if not args.save.is_dir() or any(args.save.iterdir()):
            raise SystemExit(f"--save: {args.save} exists and is not an empty directory")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPES[args.dtype])
    model = model.to(args.device).eval()
    parts = locate(model, args.mlp_out, args.attn_out)

    if args.prompts:
        dev_q, test_q = split_texts(read_texts(args.prompts))
    else:
        dev_q, test_q = loop_prompts("dev"), loop_prompts("test")
    ref_texts = read_texts(args.reference) if args.reference else REFERENCE_TEXTS
    ban = [int(x) for x in args.ban.split(",") if x.strip()]
    gen_kw: dict[str, Any] = {
        "max_new": args.max_new,
        "temperature": args.temperature,
        "seed": args.seed,
        "template": args.template,
        "chat": args.chat,
        "ban": ban,
    }
    report: dict[str, Any] = {
        "model": args.model,
        "n_layers": len(parts.layers),
        "d_model": parts.d_model,
        "dev_prompts": len(dev_q),
        "test_prompts": len(test_q),
    }

    FORWARDS.reset()
    before_rows, before = generate_all(model, tok, test_q, **gen_kw)
    before["ref_loss"] = round(reference_loss(model, tok, ref_texts), 5)
    report["before"] = before
    measure = FORWARDS.n

    FORWARDS.reset()
    heads = parse_heads(args.heads)
    if args.spec:
        record = load_record(args.spec)
        if heads:
            record = {**record, "heads": heads, "gamma": args.gamma}
    else:
        spec: list[Any] = []
        if args.k > 0:
            dev_rows, report["dev"] = generate_all(model, tok, dev_q, **gen_kw)
            try:
                c = collect(model, parts, dev_rows, max_pos=args.max_pos)
            except ValueError as err:
                print(
                    f"{err}. The dev answers need both loops and clean answers: try more or "
                    "other prompts, a larger --max-new, or a --temperature above 0.",
                    file=sys.stderr,
                )
                return 2
            report["separation"] = [round(x, 4) for x in layer_separation(c)]
            mode, value = parse_layers(args.layers, len(parts.layers))
            layers = choose_layers(c, value) if mode == "auto" else value  # type: ignore[arg-type]
            spec = make_spec(c, parts, layers, args.k, args.alpha)  # type: ignore[arg-type]
        record = {"edit": spec, "heads": heads, "gamma": args.gamma}
    report["find_forwards"] = FORWARDS.n
    report["edit"] = [{k: e[k] for k in ("layer", "neurons", "alpha")} for e in record["edit"]]
    report["heads"] = record.get("heads", [])
    report["weights_touched"] = apply_record(parts, record)

    FORWARDS.reset()
    after_rows, after = generate_all(model, tok, test_q, **gen_kw)
    after["ref_loss"] = round(reference_loss(model, tok, ref_texts), 5)
    report["after"] = after
    report["measure_forwards"] = measure + FORWARDS.n
    report["examples"] = [
        {
            "prompt": b.prompt_text,
            "before": tok.decode(b.new, skip_special_tokens=True),
            "after": tok.decode(a.new, skip_special_tokens=True),
        }
        for b, a in list(zip(before_rows, after_rows, strict=True))[: args.show]
    ]
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if args.save is not None:
        notes = {k: report[k] for k in ("before", "after", "find_forwards", "weights_touched")}
        save_edit(model, tok, args.save, {**record, "base": args.model, "notes": notes})
        print(f"saved {args.save}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

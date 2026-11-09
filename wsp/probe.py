"""Forward-pass probes: sample answers, flag repetition loops, read what every MLP writes.

Everything here runs without gradients. Each call into the model is counted in a
:class:`ForwardBudget`, the unit the editing method is measured in.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from wsp.arch import ModelParts


@dataclass
class ForwardBudget:
    """Counts model calls: one batch through the network = one forward pass."""

    n: int = 0

    def add(self, k: int = 1) -> None:
        self.n += k

    def reset(self) -> None:
        self.n = 0


FORWARDS = ForwardBudget()
"""Default counter shared by every probe in this package."""


@dataclass
class Row:
    """One generated answer and its loop statistics."""

    prompt_text: str
    prompt: list[int]
    new: list[int]
    finished: bool
    rep: float = 0.0
    loop: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def max_positions(model: nn.Module) -> int | None:
    """Longest sequence the config allows, when it says so."""
    cfg = getattr(model, "config", None)
    for name in ("max_position_embeddings", "n_positions", "seq_length"):
        v = getattr(cfg, name, None)
        if isinstance(v, int) and v > 0:
            return v
    return None


def stop_ids(model: nn.Module, tokenizer: Any) -> frozenset[int]:
    """End-of-sequence ids from the tokenizer and the generation config."""
    ids: set[int] = set()
    sources = [getattr(tokenizer, "eos_token_id", None)]
    gen_cfg = getattr(model, "generation_config", None)
    sources.append(getattr(gen_cfg, "eos_token_id", None))
    for v in sources:
        if isinstance(v, int):
            ids.add(v)
        elif isinstance(v, (list, tuple)):
            ids.update(int(x) for x in v)
    return frozenset(ids)


def encode_prompt(tokenizer: Any, text: str, template: str = "{prompt}\n", chat: bool = False) -> list[int]:
    """Prompt ids: the tokenizer's chat template when ``chat``, else ``template`` filled in."""
    if chat:
        out = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True
        )
        if isinstance(out, Mapping) or hasattr(out, "input_ids"):
            out = out["input_ids"]
        if out and isinstance(out[0], (list, tuple)):
            out = out[0]
        return [int(x) for x in out]
    return list(tokenizer(template.format(prompt=text))["input_ids"])


def sample_next(logits: torch.Tensor, temperature: float, top_k: int, gen: torch.Generator) -> int:
    """Greedy when ``temperature <= 0``, else top-k sampling."""
    if temperature <= 0:
        return int(logits.argmax())
    k = min(top_k, logits.numel()) if top_k > 0 else logits.numel()
    top, idx = (logits / temperature).topk(k)
    return int(idx[torch.multinomial(top.softmax(-1), 1, generator=gen)])


@torch.inference_mode()
def generate(
    model: nn.Module,
    prompt: Sequence[int],
    max_new: int,
    temperature: float = 0.0,
    seed: int = 0,
    top_k: int = 40,
    stop: Iterable[int] = (),
    ban: Sequence[int] = (),
    budget: ForwardBudget = FORWARDS,
) -> tuple[list[int], bool]:
    """Sample up to ``max_new`` tokens with the KV cache. Returns (new ids, hit a stop id)."""
    limit = max_positions(model)
    if limit is not None:
        max_new = max(0, min(max_new, limit - len(prompt)))
    if max_new == 0:
        return [], False
    stop_set = frozenset(stop)
    ban_idx = list(ban)
    device = model_device(model)
    gen = torch.Generator().manual_seed(seed)
    out = model(input_ids=torch.tensor([list(prompt)], device=device), use_cache=True)
    budget.add()
    new: list[int] = []
    while True:
        logits = out.logits[0, -1].float().cpu()
        if ban_idx:
            logits[ban_idx] = float("-inf")
        nxt = sample_next(logits, temperature, top_k, gen)
        if nxt in stop_set:
            return new, True
        new.append(nxt)
        if len(new) >= max_new:
            return new, False
        out = model(
            input_ids=torch.tensor([[nxt]], device=device),
            past_key_values=out.past_key_values,
            use_cache=True,
        )
        budget.add()


def repetition(new: Sequence[int], n: int = 4) -> float:
    """Share of n-grams that already occurred earlier in the answer (0 = no repeats)."""
    grams = [tuple(new[i : i + n]) for i in range(len(new) - n + 1)]
    if not grams:
        return 0.0
    seen: set[tuple[int, ...]] = set()
    rep = 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / len(grams)


def is_loop(new: Sequence[int], finished: bool, threshold: float = 0.3, min_len: int = 64) -> bool:
    """A loop: many repeated n-grams and the answer either never ended or ran long."""
    return repetition(new) > threshold and (not finished or len(new) > min_len)


def loop_positions(new: Sequence[int], n: int = 4) -> list[int]:
    """Indices into ``new`` whose token completes an n-gram already seen: the loop running."""
    seen: set[tuple[int, ...]] = set()
    pos: list[int] = []
    for i in range(n - 1, len(new)):
        g = tuple(new[i - n + 1 : i + 1])
        if g in seen:
            pos.append(i)
        seen.add(g)
    return pos


def summarize(rows: Sequence[Row]) -> dict[str, float]:
    """Loop share, unfinished share, mean repetition and mean length of a set of answers."""
    n = max(len(rows), 1)
    return {
        "loop": round(sum(r.loop for r in rows) / n, 4),
        "unfinished": round(sum(not r.finished for r in rows) / n, 4),
        "rep": round(sum(r.rep for r in rows) / n, 4),
        "len": round(sum(len(r.new) for r in rows) / n, 1),
    }


def generate_all(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new: int = 200,
    temperature: float = 0.0,
    seed: int = 0,
    template: str = "{prompt}\n",
    chat: bool = False,
    ban: Sequence[int] = (),
    budget: ForwardBudget = FORWARDS,
) -> tuple[list[Row], dict[str, float]]:
    """Answer every prompt, flag loops, and summarize."""
    stop = stop_ids(model, tokenizer)
    rows: list[Row] = []
    for i, q in enumerate(prompts):
        ids = encode_prompt(tokenizer, q, template, chat)
        new, fin = generate(model, ids, max_new, temperature, seed + i, stop=stop, ban=ban, budget=budget)
        rows.append(Row(q, ids, new, fin, repetition(new), is_loop(new, fin)))
    return rows, summarize(rows)


SplitFn = Callable[[Row], list[int] | None]
"""Maps a row to failure positions (indices into ``row.new``), or None for a reference row."""


def loop_split(row: Row) -> list[int] | None:
    """Default contrast: positions that continue a loop vs every position of a clean answer."""
    return loop_positions(row.new) if row.loop else None


@torch.inference_mode()
def collect(
    model: nn.Module,
    parts: ModelParts,
    rows: Sequence[Row],
    max_pos: int = 4000,
    split: SplitFn = loop_split,
    budget: ForwardBudget = FORWARDS,
) -> dict[str, torch.Tensor]:
    """Per-layer MLP writes (``*_out``, d_model) and MLP hidden activations (``*_act``, ffn)
    at positions that PREDICT a failing token vs positions in reference answers.

    Teacher-forced, one forward pass per row. Returns tensors shaped (layers, positions, width)
    under ``fail_out``, ``ref_out``, ``fail_act``, ``ref_act``.
    """
    n_layers = len(parts.layers)
    keys = ("fail_out", "ref_out", "fail_act", "ref_act")
    store: dict[str, list[list[torch.Tensor]]] = {k: [[] for _ in range(n_layers)] for k in keys}
    counts = {"fail": 0, "ref": 0}
    cap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def hook(li: int) -> Callable[..., None]:
        def fn(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            act = inp[0].reshape(-1, inp[0].shape[-1])
            cap[li] = (act.float(), out.reshape(-1, out.shape[-1]).float())

        return fn

    handles = [w.module.register_forward_hook(hook(li)) for li, w in enumerate(parts.mlp_out)]
    limit = max_positions(model)
    device = model_device(model)
    try:
        for r in rows:
            ids = r.prompt + r.new
            if not r.new or (limit is not None and len(ids) > limit):
                continue
            fail = split(r)
            kind = "ref" if fail is None else "fail"
            if counts[kind] >= max_pos:
                continue
            off = len(r.prompt) - 1  # the hidden state at position t predicts token t + 1
            pos = [off + i for i in fail] if fail is not None else list(range(off, off + len(r.new)))
            pos = pos[: max_pos - counts[kind]]
            if not pos:
                continue
            cap.clear()
            model(input_ids=torch.tensor([ids], device=device))
            budget.add()
            idx = torch.tensor(pos, device=device)
            for li in range(n_layers):
                act, out = cap[li]
                store[f"{kind}_out"][li].append(out[idx].cpu())
                store[f"{kind}_act"][li].append(act[idx].cpu())
            counts[kind] += len(pos)
    finally:
        for h in handles:
            h.remove()
    for kind, n in counts.items():
        if n == 0:
            raise ValueError(f"no {kind} positions collected: nothing to contrast")
    return {k: torch.stack([torch.cat(x) for x in store[k]]) for k in keys}


@torch.inference_mode()
def reference_loss(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    max_len: int = 1024,
    budget: ForwardBudget = FORWARDS,
) -> float:
    """Mean next-token loss (nats) on reference texts: an edit must not break the model."""
    device = model_device(model)
    total, n = 0.0, 0
    for t in texts:
        ids = list(tokenizer(t)["input_ids"])[:max_len]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids], device=device)
        logits = model(input_ids=x).logits[0, :-1].float()
        budget.add()
        total += float(F.cross_entropy(logits, x[0, 1:], reduction="sum"))
        n += len(ids) - 1
    if n == 0:
        raise ValueError("reference texts are empty after tokenization")
    return total / n

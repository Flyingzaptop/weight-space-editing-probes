"""Gradient-free weight edits built from probe statistics.

- :func:`neuron_scores` / :func:`make_spec`: the failure direction of a layer and the MLP
  neurons that write it most.
- :func:`apply_edit`: remove that direction from those neurons' write vectors (rank-one update
  per neuron, nothing else changes).
- :func:`scale_heads`: scale what chosen attention heads write.
- :func:`save_edit` / :func:`load_record` / :func:`apply_record`: keep an edit as JSON next to
  the edited checkpoint and re-apply it to a fresh copy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

import torch
from torch import nn

from wsp.arch import ModelParts


class EditItem(TypedDict):
    """One layer of an edit: neurons of that layer stop writing along ``direction``."""

    layer: int
    neurons: list[int]
    direction: list[float]
    alpha: float


def layer_separation(c: dict[str, torch.Tensor]) -> list[float]:
    """Per layer: |mean failure write - mean reference write| / mean |reference write|.

    A large value marks a layer whose MLP writes something clearly different while failing.
    """
    diff = c["fail_out"].mean(1) - c["ref_out"].mean(1)  # (layers, d_model)
    scale = c["ref_out"].norm(dim=-1).mean(1).clamp_min(1e-8)  # (layers,)
    return (diff.norm(dim=-1) / scale).tolist()


def choose_layers(c: dict[str, torch.Tensor], n: int) -> list[int]:
    """The ``n`` layers with the largest :func:`layer_separation`, in layer order."""
    sep = layer_separation(c)
    top = sorted(range(len(sep)), key=lambda i: -sep[i])[: max(1, n)]
    return sorted(top)


def neuron_scores(
    c: dict[str, torch.Tensor], parts: ModelParts, layer: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit failure direction ``d`` of a layer and a score per MLP neuron.

    ``d = normalize(mean fail write - mean reference write)``;
    ``score_j = (mean fail act_j - mean reference act_j) * (d . w_j)``, where ``w_j`` is the
    write vector of neuron ``j``: how much more the neuron fires during the failure times how
    much of what it writes points along ``d``.
    """
    d = c["fail_out"][layer].mean(0) - c["ref_out"][layer].mean(0)
    d = d / d.norm().clamp_min(1e-12)
    da = c["fail_act"][layer].mean(0) - c["ref_act"][layer].mean(0)
    w = parts.mlp_out[layer].view().detach().float().cpu()  # (d_model, ffn)
    return d, da * (d @ w)


def make_spec(
    c: dict[str, torch.Tensor], parts: ModelParts, layers: list[int], k: int, alpha: float
) -> list[EditItem]:
    """Edit for ``layers``: the top-``k`` scoring neurons of each, direction ``d``, strength ``alpha``."""
    spec: list[EditItem] = []
    for li in layers:
        d, s = neuron_scores(c, parts, li)
        k_eff = min(k, s.numel())
        spec.append(
            {
                "layer": li,
                "neurons": s.topk(k_eff).indices.tolist(),
                "direction": d.tolist(),
                "alpha": float(alpha),
            }
        )
    return spec


def _check_item(parts: ModelParts, e: EditItem) -> None:
    if not 0 <= e["layer"] < len(parts.layers):
        raise ValueError(f"layer {e['layer']} out of range 0..{len(parts.layers) - 1}")
    w = parts.mlp_out[e["layer"]]
    if len(e["direction"]) != w.out_features:
        raise ValueError(f"direction has {len(e['direction'])} values, model width is {w.out_features}")
    bad = [j for j in e["neurons"] if not 0 <= j < w.in_features]
    if bad:
        raise ValueError(f"layer {e['layer']}: neuron ids out of range: {bad[:5]}")


@torch.no_grad()
def apply_edit(parts: ModelParts, spec: list[EditItem]) -> int:
    """In place, for each listed neuron ``j``: ``w_j -= alpha * (d . w_j) d`` with ``d`` a unit vector.

    With ``alpha = 1`` the neuron no longer writes anything along ``d``; ``alpha`` between 0 and
    1 removes part of it. Returns the number of weights touched.
    """
    touched = 0
    for e in spec:
        _check_item(parts, e)
        w = parts.mlp_out[e["layer"]].view()  # (d_model, ffn) view of the real storage
        d = torch.tensor(e["direction"], device=w.device, dtype=torch.float32)
        d = d / d.norm().clamp_min(1e-12)
        cols = torch.tensor(e["neurons"], device=w.device, dtype=torch.long)
        sub = w[:, cols].float()
        sub -= e["alpha"] * torch.outer(d, d @ sub)
        w[:, cols] = sub.to(w.dtype)
        touched += sub.numel()
    return touched


@torch.no_grad()
def scale_heads(parts: ModelParts, heads: list[tuple[int, int]], gamma: float) -> int:
    """Multiply what each ``(layer, head)`` writes by ``gamma`` (0 = ablate). Returns weights touched."""
    if parts.attn_out is None or parts.head_dim is None or parts.n_heads is None:
        raise ValueError("attention output projections or head geometry not found for this model")
    hd = parts.head_dim
    n = 0
    for li, h in heads:
        if not 0 <= li < len(parts.layers) or not 0 <= h < parts.n_heads:
            raise ValueError(f"head ({li}, {h}) out of range")
        w = parts.attn_out[li].view()  # (d_model, n_heads * head_dim)
        w[:, h * hd : (h + 1) * hd] *= gamma
        n += w.shape[0] * hd
    return n


def save_edit(model: nn.Module, tokenizer: Any, out: Path, record: dict[str, Any]) -> Path:
    """Write the edited checkpoint (``save_pretrained``) plus ``wsp_edit.json`` with the edit."""
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)  # type: ignore[attr-defined]
    tokenizer.save_pretrained(out)
    (out / "wsp_edit.json").write_text(json.dumps(record), encoding="utf-8")
    return out


def load_record(path: Path) -> dict[str, Any]:
    """Read an edit record written by :func:`save_edit` (keys ``edit``, ``heads``, ``gamma``)."""
    rec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rec, dict) or not isinstance(rec.get("edit", []), list):
        raise ValueError(f"{path} is not an edit record")
    return rec


def apply_record(parts: ModelParts, record: dict[str, Any]) -> int:
    """Re-apply a saved edit (MLP part and head scaling) to a fresh model."""
    touched = apply_edit(parts, record.get("edit", []))
    heads = [(int(a), int(b)) for a, b in record.get("heads", [])]
    if heads:
        touched += scale_heads(parts, heads, float(record.get("gamma", 1.0)))
    return touched

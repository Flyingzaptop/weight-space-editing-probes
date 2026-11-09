"""Locate the matrices an edit touches inside a Hugging Face causal LM.

Two matrices per decoder layer write into the residual stream:

- the MLP output projection: input feature ``j`` is MLP neuron ``j``; the weights it multiplies
  are the vector that neuron adds to the residual stream (its *write vector*);
- the attention output projection: input features ``h*hd .. (h+1)*hd`` carry head ``h``.

``nn.Linear`` stores the weight as ``(out, in)``; the ``Conv1D`` layer some checkpoints use stores
it as ``(in, out)``. :class:`WriteMatrix` hides that difference: :meth:`WriteMatrix.view` always
returns an ``(out, in)`` view of the same storage, so in-place edits on it change the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

MLP_OUT_NAMES = (
    "mlp.down_proj",
    "mlp.c_proj",
    "mlp.fc_out",
    "mlp.dense_4h_to_h",
    "mlp.fc2",
    "fc2",
    "mlp.w2",
    "feed_forward.w2",
)
"""Module paths (relative to one decoder layer) tried in order for the MLP output projection."""

ATTN_OUT_NAMES = (
    "self_attn.o_proj",
    "attn.c_proj",
    "attn.out_proj",
    "attention.dense",
    "self_attention.dense",
    "self_attn.dense",
    "self_attn.out_proj",
    "attention.wo",
)
"""Module paths tried in order for the attention output projection."""


@dataclass
class WriteMatrix:
    """One projection that writes into the residual stream."""

    module: nn.Module
    transposed: bool  # True when the weight is stored (in, out), as in Conv1D

    def view(self) -> torch.Tensor:
        """``(d_model, in_features)`` view of the weight; column ``j`` = what input ``j`` writes."""
        w = self.module.weight
        return w.t() if self.transposed else w

    @property
    def in_features(self) -> int:
        return int(self.view().shape[1])

    @property
    def out_features(self) -> int:
        return int(self.view().shape[0])


@dataclass
class ModelParts:
    """The decoder layers of a model and the write matrices of each layer."""

    layers: list[nn.Module]
    mlp_out: list[WriteMatrix]
    attn_out: list[WriteMatrix] | None
    n_heads: int | None
    head_dim: int | None

    @property
    def d_model(self) -> int:
        return self.mlp_out[0].out_features


def get_submodule(root: nn.Module, dotted: str) -> nn.Module | None:
    """``root.a.b.c`` for ``dotted == "a.b.c"``, or None when any part is missing."""
    mod: nn.Module | None = root
    for part in dotted.split("."):
        mod = getattr(mod, part, None)
        if not isinstance(mod, nn.Module):
            return None
    return mod


def wrap(module: nn.Module) -> WriteMatrix:
    """Wrap a Linear or Conv1D projection; anything else is rejected."""
    if isinstance(module, nn.Linear):
        return WriteMatrix(module, transposed=False)
    weight = getattr(module, "weight", None)
    if type(module).__name__ == "Conv1D" and isinstance(weight, torch.Tensor) and weight.dim() == 2:
        return WriteMatrix(module, transposed=True)
    raise TypeError(f"unsupported projection type {type(module).__name__}")


def find_layers(model: nn.Module) -> list[nn.Module]:
    """The decoder layer list: the ModuleList whose length equals ``config.num_hidden_layers``."""
    n = getattr(getattr(model, "config", None), "num_hidden_layers", None)
    cands = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.ModuleList) and len(mod) > 0 and (n is None or len(mod) == n)
    ]
    if not cands:
        raise ValueError("cannot find the decoder layer list (no ModuleList of num_hidden_layers)")
    # longest list first, then the outermost one (fewest dots in its path)
    _, layers = min(cands, key=lambda c: (-len(c[1]), c[0].count("."), c[0]))
    return list(layers)


def _pick(layer: nn.Module, names: tuple[str, ...], override: str | None) -> nn.Module | None:
    for name in (override,) if override else names:
        mod = get_submodule(layer, name)
        if mod is not None:
            return mod
    return None


def head_geometry(model: nn.Module) -> tuple[int | None, int | None]:
    """(number of query heads, head dim) from the model config, when it states them."""
    cfg = getattr(model, "config", None)
    n_heads = getattr(cfg, "num_attention_heads", None)
    if not n_heads:
        return None, None
    head_dim = getattr(cfg, "head_dim", None)
    if not head_dim:
        hidden = getattr(cfg, "hidden_size", None)
        head_dim = hidden // n_heads if hidden else None
    return int(n_heads), int(head_dim) if head_dim else None


def locate(model: nn.Module, mlp_out: str | None = None, attn_out: str | None = None) -> ModelParts:
    """Find layers and write matrices. ``mlp_out`` / ``attn_out`` override the module paths."""
    layers = find_layers(model)
    mlps: list[WriteMatrix] = []
    attns: list[WriteMatrix] = []
    for i, layer in enumerate(layers):
        m = _pick(layer, MLP_OUT_NAMES, mlp_out)
        if m is None:
            raise ValueError(
                f"layer {i}: no MLP output projection found; pass its path inside a layer "
                f"(one of {MLP_OUT_NAMES} or your own) with --mlp-out"
            )
        mlps.append(wrap(m))
        a = _pick(layer, ATTN_OUT_NAMES, attn_out)
        if a is not None:
            attns.append(wrap(a))
    n_heads, head_dim = head_geometry(model)
    attn_ok = len(attns) == len(layers)
    if attn_ok and n_heads and head_dim and attns[0].in_features != n_heads * head_dim:
        n_heads, head_dim = None, None  # geometry in the config does not match the projection
    return ModelParts(
        layers=layers,
        mlp_out=mlps,
        attn_out=attns if attn_ok else None,
        n_heads=n_heads,
        head_dim=head_dim,
    )

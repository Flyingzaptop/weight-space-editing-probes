"""Gradient-free weight-space edits and forward-pass probes for causal language models."""

from wsp.arch import ModelParts, WriteMatrix, locate
from wsp.edit import (
    EditItem,
    apply_edit,
    apply_record,
    choose_layers,
    layer_separation,
    load_record,
    make_spec,
    neuron_scores,
    save_edit,
    scale_heads,
)
from wsp.probe import (
    FORWARDS,
    ForwardBudget,
    Row,
    collect,
    generate,
    generate_all,
    is_loop,
    loop_positions,
    reference_loss,
    repetition,
)

__all__ = [
    "FORWARDS",
    "EditItem",
    "ForwardBudget",
    "ModelParts",
    "Row",
    "WriteMatrix",
    "apply_edit",
    "apply_record",
    "choose_layers",
    "collect",
    "generate",
    "generate_all",
    "is_loop",
    "layer_separation",
    "load_record",
    "locate",
    "loop_positions",
    "make_spec",
    "neuron_scores",
    "reference_loss",
    "repetition",
    "save_edit",
    "scale_heads",
]

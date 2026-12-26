"""Offline checks on tiny randomly initialised models (no download, CPU, a few seconds).

    python -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsp.arch import locate  # noqa: E402
from wsp.edit import apply_edit, make_spec, neuron_scores, scale_heads  # noqa: E402
from wsp.probe import (  # noqa: E402
    ForwardBudget,
    Row,
    collect,
    generate,
    is_loop,
    loop_positions,
    repetition,
)


def tiny_models() -> dict[str, torch.nn.Module]:
    """One model whose projections are Conv1D (weight stored (in, out)) and one with Linear."""
    from transformers import AutoModelForCausalLM, GPT2Config, GPTNeoXConfig

    torch.manual_seed(0)
    conv = GPT2Config(
        n_layer=2, n_embd=32, n_head=4, vocab_size=64, n_positions=128, bos_token_id=0, eos_token_id=0
    )
    lin = GPTNeoXConfig(
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        vocab_size=64,
        max_position_embeddings=128,
        bos_token_id=0,
        eos_token_id=0,
    )
    return {
        "conv1d": AutoModelForCausalLM.from_config(conv).eval(),
        "linear": AutoModelForCausalLM.from_config(lin).eval(),
    }


def synthetic_rows() -> list[Row]:
    """Two looping answers and two clean ones, built by hand from token ids."""
    loop = [5, 6, 7, 8] * 12
    clean_a = list(range(10, 50))
    clean_b = list(range(50, 63)) + list(range(20, 40))
    rows = []
    for new in (loop, loop[2:], clean_a, clean_b):
        fin = new is not loop
        rows.append(Row("p", [1, 2, 3], new, fin, repetition(new), is_loop(new, fin, min_len=8)))
    return rows


class ProbeMath(unittest.TestCase):
    def test_repetition_and_positions(self) -> None:
        self.assertEqual(repetition([1, 2, 3, 4, 5]), 0.0)
        seq = [1, 2, 3, 4] * 3
        self.assertGreater(repetition(seq), 0.5)
        self.assertEqual(loop_positions(seq)[0], 7)  # first repeat of (1, 2, 3, 4) ends at index 7
        self.assertTrue(is_loop(seq * 10, finished=False))
        self.assertFalse(is_loop(list(range(100)), finished=False))


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = tiny_models()

    def test_locate(self) -> None:
        for name, model in self.models.items():
            parts = locate(model)
            self.assertEqual(len(parts.layers), 2, name)
            self.assertEqual(parts.d_model, 32, name)
            self.assertEqual(parts.mlp_out[0].transposed, name == "conv1d")
            self.assertIsNotNone(parts.attn_out, name)
            self.assertEqual((parts.n_heads, parts.head_dim), (4, 8), name)

    def test_generate_counts_forwards(self) -> None:
        budget = ForwardBudget()
        new, fin = generate(self.models["linear"], [1, 2, 3], 10, budget=budget)
        self.assertLessEqual(len(new), 10)
        self.assertEqual(budget.n, len(new) + (1 if fin else 0))

    def test_edit_removes_direction(self) -> None:
        for name, model in self.models.items():
            parts = locate(model)
            rows = synthetic_rows()
            c = collect(model, parts, rows, budget=ForwardBudget())
            self.assertEqual(c["fail_out"].shape[0], 2)
            self.assertEqual(c["fail_out"].shape[-1], 32)
            d, score = neuron_scores(c, parts, 1)
            self.assertAlmostEqual(float(d.norm()), 1.0, places=4)
            spec = make_spec(c, parts, [1], k=5, alpha=1.0)
            w_before = parts.mlp_out[1].view().detach().clone()
            touched = apply_edit(parts, spec)
            w_after = parts.mlp_out[1].view().detach()
            self.assertEqual(touched, 5 * 32, name)
            edited = spec[0]["neurons"]
            proj = d @ w_after[:, edited]
            self.assertLess(float(proj.abs().max()), 1e-5, name)
            others = [j for j in range(w_after.shape[1]) if j not in edited]
            self.assertTrue(torch.equal(w_before[:, others], w_after[:, others]), name)

    def test_scale_heads(self) -> None:
        for name, model in self.models.items():
            parts = locate(model)
            w = parts.attn_out[0].view()
            before = w.detach().clone()
            scale_heads(parts, [(0, 2)], 0.0)
            self.assertTrue(torch.all(w[:, 16:24] == 0), name)
            self.assertTrue(torch.equal(w[:, :16], before[:, :16]), name)


if __name__ == "__main__":
    unittest.main()

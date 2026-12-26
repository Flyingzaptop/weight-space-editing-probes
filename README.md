# weight-space-editing-probes

Gradient-free edits of a trained causal language model's weights, plus the forward-pass probes
used to choose them. No training and no gradients: read activations, find the direction behind
a failure, edit the weights that write it, then measure the change with a fixed budget of
forward passes.

The built-in failure is a **repetition loop**: an answer that keeps repeating the same n-grams
until it runs out of tokens. The probe and the edit work the same for any failure you can mark
token by token (see [Your own failure](#your-own-failure)).

## The idea

Each decoder layer adds the output of its MLP to the residual stream. If a failure shows up as
something a few MLP neurons write while the failure is running, you can change what those
neurons write directly, edit the weights instead of training them, and check what else moved.

## How it works

Notation for one layer: the MLP hidden activation is `h ∈ R^F` (F = MLP width), the MLP output
is `m = W h` with `W ∈ R^{D×F}` (D = model width). Column `w_j` of `W` is the vector neuron `j`
adds to the residual stream, its *write vector*.

1. **Mark the failure.** Answer the dev prompts. The repetition of an answer is
   `r = (#4-grams already seen earlier in the answer) / (#4-grams)`. An answer is a loop when
   `r > 0.3` and it either never stopped or ran past 64 tokens. In a loop answer the *failure
   positions* are those whose next token completes a 4-gram already seen; in a clean answer
   every position is a *reference position*.
2. **Read the MLPs.** One teacher-forced forward pass per answer, with a hook on every MLP output
   projection, records `h` (its input) and `m` (its output) at those positions. The hidden state
   at position `t` predicts token `t+1`, so the positions are shifted by one.
3. **Failure direction per layer.**
   `d = normalize(E_fail[m] − E_ref[m])`.
4. **Neuron score.**
   `s_j = (E_fail[h_j] − E_ref[h_j]) · (d · w_j)`:
   how much more neuron `j` fires during the failure, times how much of what it writes points
   along `d`. The top-k neurons by `s_j` are edited.
5. **Layer choice** (`--layers auto:N`). Layers are ranked by
   `‖E_fail[m] − E_ref[m]‖ / E_ref[‖m‖]`, how strongly that MLP's output differs during the
   failure relative to its usual size.
6. **Edit.** For each chosen neuron:

   `w_j ← w_j − α (d · w_j) d`

   so `d · w_j` becomes `(1 − α) d · w_j`; with `α = 1` the neuron writes nothing along `d`.
   The rest of `w_j`, every other neuron and every other matrix stay unchanged. The edit costs
   `k · D` weights per layer, and the layer output becomes
   `m' = m − α d (d · Σ_{j∈S} h_j w_j)` for the edited set `S`.
7. **Attention heads (optional).** In the attention output projection `O ∈ R^{D×(H·hd)}`, the
   columns `h·hd .. (h+1)·hd` carry head `h`. `--heads L:H --gamma g` multiplies them by `g`
   (`g = 0` removes the head's contribution).
8. **Measure.** On test prompts (a separate half of the prompt list), before and after the edit:
   share of loop answers, share of unfinished answers, mean repetition, mean length, and the
   mean next-token loss on reference texts. The reference loss checks that the edit does not
   break what the model otherwise does. Every model call is counted, and the report gives the
   forward passes spent on finding the edit and on measuring it.

The direction is a difference of means over many positions, so it only captures what the
failure positions have in common. The loop test is lexical (token n-grams).

## Code layout

```
wsp/
  arch.py      find decoder layers, MLP and attention output projections (Linear or Conv1D)
  probe.py     KV-cache sampling with a forward counter, repetition / loop marks,
               activation collection, reference loss
  edit.py      layer ranking, neuron scores, the direction-removal edit, head scaling,
               save / load / re-apply an edit record
  prompts.py   built-in neutral loop-prone prompts (fixed dev / test halves), reference texts,
               file loaders
  __main__.py  command line: measure -> probe -> edit -> measure, JSON report
tests/
  test_offline.py   checks on tiny random models built from a config (no download)
```

## Requirements

- Python 3.10+
- `torch`
- `transformers` 4.56 or newer (the loader passes `dtype=` to `from_pretrained`)

```
pip install -r requirements.txt
```

## Running it

```
python -m wsp --model <hub id or local directory> --device cuda --dtype bfloat16
```

The JSON report holds `before` / `after` metrics on the test prompts, the per-layer separation,
the edited layers and neurons, the number of weights touched and the forward-pass counts.

Common options:

| option | meaning |
|---|---|
| `--prompts FILE` | your prompts, one per line (`.txt`) or `{"text": ...}` per line (`.jsonl`); split into fixed dev / test halves |
| `--reference FILE` | your reference texts for the loss check |
| `--chat` | wrap prompts with the tokenizer's chat template (default: `--template "{prompt}\n"`) |
| `--max-new`, `--temperature`, `--seed` | generation settings (temperature 0 = greedy) |
| `--layers` | `auto:N` (top N by separation), `all`, or `3,5,7` |
| `--k`, `--alpha` | neurons edited per layer and the share of the direction removed |
| `--heads 4:1,6:3 --gamma 0.5` | also scale these attention heads |
| `--save DIR` | write the edited checkpoint and `wsp_edit.json` |
| `--spec DIR/wsp_edit.json` | skip probing and re-apply a saved edit to a fresh model |
| `--mlp-out`, `--attn-out` | module paths inside a layer, for models whose names are not detected |

The dev answers must contain both loops and clean answers. If they are all clean or all loops,
the command stops and says which side is missing; use more or other prompts, a larger
`--max-new`, or sampling.

### Which models work

Any Hugging Face causal LM whose decoder layers sit in one `ModuleList` of
`config.num_hidden_layers` and whose MLP output projection is an `nn.Linear` or a `Conv1D`.
Common paths (`mlp.down_proj`, `mlp.c_proj`, `mlp.dense_4h_to_h`, `mlp.fc2`, `fc2`, ...) are
tried in order; pass `--mlp-out` / `--attn-out` otherwise. Mixture-of-experts MLPs are not
handled.

### As a library

```python
from wsp import locate, generate_all, collect, make_spec, apply_edit, reference_loss
from wsp.prompts import loop_prompts

parts = locate(model)
rows, stats = generate_all(model, tokenizer, loop_prompts("dev"), max_new=200)
c = collect(model, parts, rows)                  # fail_out / ref_out / fail_act / ref_act
spec = make_spec(c, parts, layers=[10, 11], k=16, alpha=1.0)
apply_edit(parts, spec)                          # in place
```

### Your own failure

`collect(..., split=fn)` takes any function `Row -> list[int] | None`: return the indices into
`row.new` where the failure runs, or `None` for a reference answer. The rest of the pipeline
(direction, scores, edit) is unchanged. For example, mark the tokens of an unwanted phrase, or
every position of answers a checker rejects.

### Tests

```
python -m unittest discover -s tests
```

They build two tiny random models from configs (one with `Conv1D`, one with `Linear`
projections) and check layer discovery, forward counting, that an `α = 1` edit leaves the edited
write vectors orthogonal to `d` and every other column untouched, and head scaling.

## Prior work

- Mor Geva, Roei Schuster, Jonathan Berant, Omer Levy. *Transformer Feed-Forward Layers Are
  Key-Value Memories.* EMNLP 2021. The view of MLP output-projection columns as value vectors
  written into the residual stream.
- Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee, Neel Nanda.
  *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024. A
  difference-of-means direction, removed from the weights that write into the residual stream.
  Here the removal is restricted to the top-scoring neurons of a few layers.
- Paul Michel, Omer Levy, Graham Neubig. *Are Sixteen Heads Really Better than One?*
  NeurIPS 2019. Ablating and scaling individual attention heads.

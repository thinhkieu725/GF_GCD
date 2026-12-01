# Pipeline: word-level grammar-constrained decoding

This document walks through the `gf_gcd` pipeline, from a hand-written GF
grammar to constrained text out of a HuggingFace causal LM. It assumes
general familiarity with GF and HF `transformers`. The module docstring of
[gf_gcd/word_beam.py](../gf_gcd/word_beam.py) is the authoritative,
most detailed description of the search; this document is the overview.

Requires Python ≥ 3.11 (`requires-python` in `pyproject.toml`).

## Contents

1. [System overview](#1-system-overview)
2. [Grammar preparation](#2-grammar-preparation)
3. [The grammar side: `GFProbRuntime`](#3-the-grammar-side-gfprobruntime)
4. [The search: `WordBeamSearcher`](#4-the-search-wordbeamsearcher)
5. [Sentence chaining](#5-sentence-chaining)
6. [Known limitations](#6-known-limitations)
7. [File map](#7-file-map)

---

## 1. System overview

`gf_gcd` constrains a HuggingFace causal LM so that its output is a sequence
of sentences that a hand-written [Grammatical
Framework](https://www.grammaticalframework.org/) (GF) grammar accepts. GF
compiles a grammar to a `.pgf`, which can answer, given a prefix, "which words
are legal next, and how likely is each one". Everything else is built on that
primitive.

The grammar's terminals are ordinary words, independent of any tokenizer. A
hand-rolled search (`WordBeamSearcher`) drives decoding instead of HF's
`generate()` loop: the grammar proposes legal next *words*, and the LM scores
each word as the sum of its subword log-probs. One step is one grammar word,
which may be several LM tokens.

```mermaid
flowchart TD
    A[".gf source<br/>(abstract + concrete)"] -->|"gf -make --probs=..."| B[".pgf<br/>word-level, probability-annotated"]
    B --> R["GFProbRuntime<br/>(pgf C runtime)"]
    M["HF causal LM + tokenizer<br/>(ConstrainedGenerator)"] --> S
    R --> S["WordBeamSearcher.search()"]
    S --> H["List[WordHypothesis]"]
```

---

## 2. Grammar preparation

| Stage | What happens | Tool |
|---|---|---|
| 0. Author | write `abstract Foo = {...}` / `concrete FooEng of Foo = {...}`; terminals are ordinary words | — |
| 1. Compile | `gf -make --probs=<file>`, with a probability per abstract function (e.g. estimated from a treebank) | `gf_gcd.compile_grammar` ([compile.py](../gf_gcd/compile.py)) |

That is all. The compiled `.pgf` is used as-is, and the same `.pgf` works for
any model, because nothing is rewritten into a tokenizer's token IDs.

The probs-file format is `FunName<TAB>probability`, normalized per result
category (see [grammars/toy/Food.probs](../grammars/toy/Food.probs)). A
function with probability 0 is never proposed. Without a probs file every
function gets a uniform share, and fusion degrades to plain grammar masking.

For a large grammar such as the English RGL, compile once with the GF search
path set to the RGL source directories;
[examples/full_pipeline_word_level.py](../examples/full_pipeline_word_level.py)
does this and caches `grammars/rgl/build/Lang.pgf`.

---

## 3. The grammar side: `GFProbRuntime`

`GFProbRuntime` ([gf_probs.py](../gf_gcd/gf_probs.py)) loads `.pgf` files
in-process through the GF C runtime (`pip install pgf`) and exposes:

- `next_token_logprobs(prefix_words, temperature=...)` →
  `{word: ln P(word | prefix)}`.
  - `Concr.complete(prefix)` yields one `(cost, token, cat, fun)` tuple per
    *derivation*, where cost is the cumulative `-ln p` of the best parse of
    `prefix + token`. Duplicate words (same surface, different derivations)
    are merged by logsumexp.
  - When the prefix already parses as a complete sentence, the best
    `max_eos_trees` parse trees are merged into a `GF_EOS` entry ("the
    derivation can stop here"), on the same scale as the continuations.
  - The result is normalized over the candidates of this step.
    `temperature` rescales the scores first: T → 0 approaches argmax,
    T → ∞ approaches uniform-over-allowed.
  - `pgf.BIND` / `pgf.SOFT_BIND` candidates (glue instructions some RGL
    paradigms emit) are dropped.
  - Results are cached per `(grammar, prefix, temperature)`, because beams
    revisit the same prefixes constantly.
- `parses(words)` → whether the words form a complete derivation.

---

## 4. The search: `WordBeamSearcher`

### 4.1 Scoring

`WordBeamSearcher` ([word_beam.py](../gf_gcd/word_beam.py)) makes the grammar
word the unit of search. At each step, for each live hypothesis:

1. The grammar proposes candidate next words with `ln P_GF`.
2. Optional filters reduce the candidate set before any LM work:
   `candidate_top_k` / `candidate_top_p` (by `ln P_GF` alone) and
   `no_repeat_ngram_size` (blocks a repeated n-gram). Sentence-end marks and
   "stop the whole answer" are added back after these filters.
3. The LM scores each remaining candidate as the sum of its subword token
   log-probs.
4. The fused step score is `λ·ln P_GF + (1-λ)·ln P_LM` (`lambda_gf` ∈ [0, 1]).

Because words are scored atomically, a multi-token word's grammar
probability is never assigned to only its first subtoken, and `GF_EOS`
competes with continuations at the same granularity on both sides of the
interpolation.

### 4.2 KV-cache reuse

Each surviving `WordHypothesis` carries its own `past_key_values` (a
`DynamicCache` for "prompt + words so far") plus `next_start_logits` (the
logits that predict whatever comes right after it). Per hypothesis and step
(`_score_hyp_candidates`):

1. Only the candidate words' own tokens are fed to the model. The shared
   prefix is already in the cache, fanned out across all candidates with
   `batch_repeat_interleave` instead of recomputed.
2. A candidate's first-token log-prob is a lookup into the previous step's
   `next_start_logits`. No forward pass is needed for it.
3. After selection, each survivor gets one small forward pass over its own
   tokens to materialize the cache it carries forward (`_materialize`). This
   is not done for every scored candidate, because almost all of them are
   pruned.

This keeps the LM cost linear in `max_words` instead of quadratic.

### 4.3 Decoding modes

- **Beam (`do_sample=False`, default).** All hypotheses' candidates are
  pooled, and the globally best `beam_size` survive. Knobs:
  - `length_penalty`: GNMT-style normalization, so hypotheses of different
    word counts compare fairly.
  - `diversity_penalty`: penalizes a word already claimed by a
    higher-ranked survivor in this step.
  - `no_repeat_ngram_size`: blocks candidates that recreate an n-gram.
- **Sampling (`do_sample=True`).** `beam_size` becomes the number of
  independent chains. Each chain draws its next word from its own fused
  distribution after `temperature` / `top_k` / `top_p` / `min_p` /
  `typical_p` filtering; `seed` makes runs reproducible. `diversity_penalty`
  is rejected in this mode.

### 4.4 Public surface

```python
searcher = WordBeamSearcher(model, tokenizer, runtime, lambda_gf=0.3, beam_size=4)
hyps = searcher.search(prompt, max_words=20, num_return=1)
best = hyps[0]
best.text           # the generated passage, no space before . ? !
best.finished       # False if max_words ran out before a legal stop
best.gf_logprob     # cumulative ln P_GF, separately from...
best.llm_logprob    # ...cumulative ln P_LM
```

`model` / `tokenizer` are usually `ConstrainedGenerator(...).model` /
`.tokenizer`. `ConstrainedGenerator.generate()` is plain, unconstrained HF
generation, used as the no-grammar baseline.

`verbose=True` prints per-step timing (grammar proposals, LM forward passes,
selection), which is useful for profiling a large grammar.

---

## 5. Sentence chaining

A compiled grammar (e.g. RGL's `Lang`, or the toy `Food`) accepts **one
sentence**. Querying the grammar with the whole output would make it end
generation after the first sentence, or stretch one sentence over the whole
budget.

So each `WordHypothesis` keeps two word lists:

```python
@dataclass
class WordHypothesis:
    words: List[str]           # every word, all sentences
    sentence_words: List[str]  # current sentence only: what the grammar sees
    ...
```

- `GF_EOS` is an end-of-*sentence* signal, not an end-of-sequence one. It is
  never an output word.
- Whenever the grammar offers `GF_EOS` (forced or optional), the search
  offers closing the sentence with `.`, `?` or `!`. Each mark is priced with
  the `GF_EOS` cost (the same for all three), blended with that mark's LM
  log-prob by `lambda_gf`, exactly like an ordinary word.
- Picking a mark resets `sentence_words` to `[]`. In the next step the
  hypothesis can start another sentence (the grammar's start words) or stop
  the whole answer. That stop is priced only by the LM's EOS token, because
  the grammar has no opinion on multi-sentence answers.
- In beam mode, the "stop the whole answer" decision is settled per
  hypothesis: the EOS log-prob (divided by the length-penalty factor) is
  compared with the LM log-prob of each legal start word. This prevents a
  short first sentence from winning only because it was the first hypothesis
  able to stop. In sampling mode, stopping is one more candidate in the draw.

Sentence-terminal marks are deliberately not grammar productions: the
treebank-estimated `.probs` file has no probabilities for them.

---

## 6. Known limitations

- **Cost on a large grammar.** Each step scores every (hypothesis, legal word)
  pair with the LM. The RGL `Lang` grammar offers ~1600 words at the first
  step. On CPU with gpt2, that one step took ~44 s. Use `candidate_top_k` /
  `candidate_top_p`, a small `beam_size`, and a GPU.
- **No KV-cache reuse across `search()` calls.** Each call re-encodes the
  prompt.
- **One prompt per `search()` call.** No batching across prompts.
- **No explicit "max sentences" knob.** Chaining is bounded only by
  `max_words`.
- **`transformers` version.** `word_beam.py` builds `DynamicCache` objects
  directly and does not use the legacy-cache API that transformers 5.x
  removed. `requirements.txt` pins a version set that was tested together.

---

## 7. File map

```
gf_gcd/
├── gf_probs.py      GFProbRuntime, GF_EOS
│                     -- in-process pgf C runtime, next_token_logprobs(), §3
├── word_beam.py     WordHypothesis, WordBeamSearcher
│                     -- word-level beam search / sampling, §4 and §5
├── generator.py     ConstrainedGenerator, GenerationResult
│                     -- HF model/tokenizer loader, unconstrained baseline generate()
└── compile.py       compile_grammar -- gf -make wrapper, §2

examples/
├── quickstart.py                toy Food grammar, λ sweep
└── full_pipeline_word_level.py  English RGL grammar, baseline + beam/sampling

docs/
├── device_setup.md              CUDA / CPU / Apple Silicon model loading
└── pipeline.md                  this document
```

# word-level-gcd

Word-level grammar-constrained decoding (GCD) for HuggingFace causal LMs using
probabilistic [Grammatical Framework](https://www.grammaticalframework.org/)
(GF) grammars.

The grammar and the LM are *fused* rather than the grammar merely filtering
the LM: a grammar compiled with `gf -make --probs=<file>` (a probability per
abstract function, e.g. estimated from a treebank) proposes the legal next
words with probabilities, the LM scores each candidate, and a custom beam
search keeps the best combined hypotheses.

Extracted from the word-level strategy of a larger GF-GCD codebase that
itself builds on [epfl-dlab/GCD](https://github.com/epfl-dlab/GCD)
("Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning",
EMNLP 2023).

## How it works

`WordBeamSearcher` advances one *grammar word* at a time over the natural
word-level grammar, so it is tokenizer independent: the same compiled `.pgf`
works for any model.

1. The grammar proposes candidate next words with probabilities
   (`GFProbRuntime.next_token_logprobs`).
2. The LM scores each candidate word as the sum of its subword log-probs, in
   one batched forward pass per hypothesis that reuses the hypothesis's KV
   cache.
3. Hypotheses grow by `λ·ln P_GF + (1-λ)·ln P_LM`; the top `beam_size`
   survive (or, with `do_sample=True`, each chain samples its next word).

`GFProbRuntime` turns the GF C runtime's cumulative `(cost, token, cat, fun)`
completions into per-step conditionals. It merges duplicate derivations by
logsumexp and renormalizes per step. `gf_temperature` flattens or sharpens
the grammar's distribution. When the current prefix already parses, the
grammar's full-tree probability competes with the continuations as `GF_EOS`.

**A compiled grammar accepts exactly one sentence.** The search queries the
grammar only with the words of the current sentence
(`WordHypothesis.sentence_words`). When a sentence can end, the search can
close it with `.`, `?` or `!` and start another one, so one `search()` call
can produce a passage of several grammar-conformant sentences within
`max_words`. See [docs/pipeline.md](docs/pipeline.md) for details.

## Requirements

- Python ≥ 3.11 with `torch`, `transformers`, `pgf` (`pip install -e .`, or
  `pip install -r requirements.txt` for the tested pinned set)
- The GF binary on PATH ([install](https://www.grammaticalframework.org/download/))
- An LLM in HF format (model + tokenizer). Logits-level access is required, so
  API-only backends (e.g. Ollama) are not supported.

## Quickstart

```python
from gf_gcd import ConstrainedGenerator, GFProbRuntime, WordBeamSearcher, compile_grammar

compile_grammar("grammars/toy/FoodEng.gf", "build", probs_file="grammars/toy/Food.probs")
runtime = GFProbRuntime("build", default_pgf="Food.pgf")
generator = ConstrainedGenerator("gpt2")

searcher = WordBeamSearcher(generator.model, generator.tokenizer, runtime, lambda_gf=0.3, beam_size=4)
best = searcher.search("Here is a comment about food:", max_words=10)[0]
print(best.text, best.gf_logprob, best.llm_logprob)
```

Examples:

- [examples/quickstart.py](examples/quickstart.py): toy Food grammar, λ sweep.
- [examples/full_pipeline_word_level.py](examples/full_pipeline_word_level.py):
  the English RGL (`grammars/rgl`) compiled with `grammars/rgl/test.probs`,
  an unconstrained baseline, and beam or sampling decoding. All settings are
  in the CONFIG block at the top of the script; [CONFIG.md](CONFIG.md)
  explains each one. See [docs/device_setup.md](docs/device_setup.md) for
  CUDA / CPU / Apple Silicon.

The probs-file format is `FunName<TAB>probability`, normalized per result
category (see `grammars/toy/Food.probs`).

## Layout

```
gf_gcd/
├── gf_probs.py       # GF C runtime wrapper: next-word *distributions* + GF_EOS
├── word_beam.py      # word-synchronized beam search / sampling fusing grammar and LM
├── generator.py      # HF model/tokenizer loader + unconstrained baseline generate()
└── compile.py        # gf -make wrapper (--probs)
grammars/toy/         # Food demo grammar + Food.probs
grammars/rgl/         # GF Resource Grammar Library sources (English) + test.probs
examples/             # quickstart.py, full_pipeline_word_level.py
docs/                 # pipeline.md, device_setup.md
tests/                # run with: pytest  (needs `gf` on PATH; no GPU/model needed)
```

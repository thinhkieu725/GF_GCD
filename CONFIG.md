# Configuration guide: `examples/full_pipeline_word_level.py`

This guide explains what the word-level pipeline does from start to end, and
what each constant in the CONFIG block of
[examples/full_pipeline_word_level.py](examples/full_pipeline_word_level.py)
controls. For the internals of the search, see
[docs/pipeline.md](docs/pipeline.md). For device-specific settings, see
[docs/device_setup.md](docs/device_setup.md).

**Requirements:** Python ≥ 3.11, the `gf` binary on PATH, and the packages
from `pip install -e .` (or `pip install -r requirements.txt`).

## 1. Pipeline overview

```
 grammars/rgl/*.gf  +  test.probs
          │
          │  Stage 1: gf -make --probs=...          (one time, cached)
          ▼
 grammars/rgl/build/Lang.pgf   ──►  GFProbRuntime   (grammar: legal next words + probabilities)
                                          │
 HF model + tokenizer  ──►  ConstrainedGenerator     (LM: scores each candidate word)
                                          │
          Stage 3: for each λ in LAMBDAS  ▼
                              WordBeamSearcher.search(prompt)
                                          │
                                          ▼
                              best hypothesis: text, gf / lm log-probs
```

**Stage 0: locate sources.** The script finds the GF Resource Grammar
Library (RGL) sources in `grammars/rgl/` and the probability file
`grammars/rgl/test.probs`.

**Stage 1: compile the grammar.** `gf -make --probs=<file>` compiles the
English concrete grammar `LangEng` into one word-level `.pgf` file. The
probability file gives each abstract function a probability, so the compiled
grammar can rank the words it allows. The terminals stay ordinary English
words, so the same `.pgf` works with any LLM and any tokenizer. Compilation
takes a few minutes. The result is cached: if the `.pgf` already exists, the
script reuses it.

**Stage 2: load the LLM and the grammar runtime.** `ConstrainedGenerator`
loads the HuggingFace model and tokenizer. `GFProbRuntime` loads the `.pgf`
through the GF C runtime (`pgf`).

**Stage 3: generate.** The script reads one prompt from stdin, then:

1. Optionally runs the LLM with no grammar at all, as a baseline.
2. For each grammar weight λ in `LAMBDAS`, runs a word-level search:
   - The grammar proposes the legal next words, each with a probability
     `P_GF`.
   - The LLM scores each candidate word as the sum of the log-probs of its
     subword tokens, `P_LM`.
   - Each candidate gets the fused score `λ·ln P_GF + (1-λ)·ln P_LM`.
   - Beam mode keeps the best hypotheses; sample mode draws the next word
     for each chain at random from the fused distribution.
   - When the grammar says the current sentence can end, the search can close
     it with `.`, `?` or `!`, then start a new sentence or stop the answer.
3. Prints the best result for each λ, with its cumulative grammar (`gf=`) and
   LLM (`lm=`) log-probabilities.

**Cost.** Each step scores every legal word with the LLM. The RGL grammar
allows ~1600 words at the first step. On CPU with gpt2, that first step alone
took ~44 s. That is why `BEAM_SIZE` is small and why `CANDIDATE_TOP_K` /
`CANDIDATE_TOP_P` exist.

## 2. Config reference

### 2.1 Grammar source (stages 0–1)

| Constant | Default | What it does |
|---|---|---|
| `PROJECT_ROOT` | repository root | Base directory for all other paths. |
| `GRAMMAR_SRC_DIR` | `grammars/rgl` | Directory that holds the RGL `.gf` sources. |
| `GRAMMAR_SRC_SUBDIRS` | `abstract`, `common`, `english`, `prelude`, `api` | Subdirectories of `GRAMMAR_SRC_DIR` passed to `gf` as `--path`, so `gf` can find imported modules. |
| `ABSTRACT_NAME` | `"Lang"` | Name of the abstract grammar module. For reference only: the script does not read it. The output file name comes from `WORD_LEVEL_PGF`. |
| `CONCRETE_NAME` | `"LangEng"` | Concrete grammar module to compile. It selects the language of the output. |
| `CONCRETE_FILE` | `grammars/rgl/english/LangEng.gf` | Path of the concrete grammar file, built from `CONCRETE_NAME`. |
| `PROBS_FILE` | `grammars/rgl/test.probs` | Probability file passed as `gf -make --probs=`. Format: `FunName<TAB>probability`, normalized per result category. A function with probability 0 is never proposed. |

### 2.2 Compile output (stage 1)

| Constant | Default | What it does |
|---|---|---|
| `BUILD_DIR` | `grammars/rgl/build` | Output directory for the `.pgf` and the `.gfo` intermediate files. |
| `WORD_LEVEL_PGF` | `"Lang.pgf"` | File name of the compiled grammar. `gf -make` names it after the abstract module, so this must match `ABSTRACT_NAME` + `.pgf`. |
| `GF_BINARY` | `"gf"` | GF executable name or path. |

Stage 1 is skipped when `BUILD_DIR/WORD_LEVEL_PGF` already exists. If you
change `PROBS_FILE`, `CONCRETE_NAME` or the grammar sources, delete the
cached `.pgf` first, or the old grammar stays in use.

### 2.3 Model and device (stage 2)

| Constant | Default (`mps` branch) | What it does |
|---|---|---|
| `MODEL_NAME` | `"Qwen/Qwen2.5-3B-Instruct"` | HuggingFace model ID or local path. Any causal LM works, because the grammar does not depend on the tokenizer. A 3B model fits unquantized in 16 GB unified memory. |
| `DEVICE_MAP` | `"mps"` | Passed to `from_pretrained(device_map=...)`. `"cuda"`, `"mps"`, `"auto"`, or `None` for CPU. Any value except `None` needs `accelerate`. |
| `HALF_PRECISION` | `True` | Loads weights as `float16` instead of `float32`. Works on mps; use `False` on CPU. |
| `QUANTIZATION_CONFIG` | `None` | No quantization: `bitsandbytes` does not support mps. Not passed to `ConstrainedGenerator` on this branch. |

When `DEVICE_MAP == "mps"`, the script also sets
`HF_DEACTIVATE_ASYNC_LOAD=1`. This makes `transformers` load weights in one
thread and avoids a segfault in the MPS backend during `from_pretrained`.

See [docs/device_setup.md](docs/device_setup.md) for CUDA (4-bit) and CPU
settings.

### 2.4 Grammar / LLM fusion

| Constant | Default | What it does |
|---|---|---|
| `LAMBDAS` | `[0.01]` | Grammar weights λ to try, one full search for each. λ must be in [0, 1]. λ = 0: the LLM alone chooses among the legal words. λ = 1: the grammar probabilities alone choose. Small values (0.01–0.3) usually give the most fluent text, because the grammar already restricts the candidates to legal words. |
| `GF_TEMPERATURE` | `1.0` | Rescales the grammar distribution before fusion. Above 1 flattens it toward "all legal words equally likely"; below 1 sharpens it toward the grammar's top choice. |

### 2.5 Search size

| Constant | Default | What it does |
|---|---|---|
| `BEAM_SIZE` | `2` | Number of hypotheses kept per step in `"beam"` mode. Cost grows linearly with it. Not used in `"sample"` mode (see `SAMPLE_NUM_CHAINS`). |
| `MAX_WORDS` | `40` | Maximum number of search steps per answer. Each step adds one grammar word or one sentence-end mark. A hypothesis that reaches the limit before a legal stop is returned unfinished. |
| `NUM_RETURN` | `1` | Number of hypotheses `search()` returns. The script prints only the best one, so values above 1 have no visible effect. |

### 2.6 Search quality

These knobs do not change the grammar/LLM balance that λ sets. They change
how the search explores and ranks hypotheses.

| Constant | Default | Modes | What it does |
|---|---|---|---|
| `LENGTH_PENALTY` | `0.8` | both | GNMT-style length normalization when hypotheses of different length are compared. 0 = off: raw log-prob sums prefer shorter answers. ~0.6–1.0 corrects that. In beam mode it also makes "stop the whole answer" harder right after the first sentence. |
| `DIVERSITY_PENALTY` | `0.3` | beam only | Score penalty, used only for selection, on a word that a higher-ranked survivor already took in this step. Stops all beams from collapsing onto the same word. 0 = off. The script does not pass it in sample mode. |
| `NO_REPEAT_NGRAM_SIZE` | `3` | both | Blocks a word that would repeat an n-gram of this size already in the answer. 0 = off. |
| `CANDIDATE_TOP_K` | `0` | sample only | Keeps only the k legal words with the highest grammar probability before the LLM scores them. 0 = off. Main speed control on a large grammar. |
| `CANDIDATE_TOP_P` | `1.0` | sample only | Keeps the smallest set of legal words whose grammar probability adds up to p, before LLM scoring. 1.0 = off. |

`CANDIDATE_TOP_K` / `CANDIDATE_TOP_P` filter by grammar probability only, so
a narrow setting can remove the word the LLM prefers, mainly at low λ. The
sentence-end marks and the "stop" option are never filtered out. The script
passes these two settings only in `"sample"` mode; in `"beam"` mode every
legal word is scored.

### 2.7 Decoding mode

| Constant | Default | What it does |
|---|---|---|
| `DECODING_MODE` | `"sample"` | `"beam"`: deterministic beam search; all hypotheses compete for `BEAM_SIZE` slots. `"sample"`: `SAMPLE_NUM_CHAINS` independent chains; each one samples its next word from its own fused distribution. |

Sample-mode settings (ignored in `"beam"` mode):

| Constant | Default | What it does |
|---|---|---|
| `SAMPLE_NUM_CHAINS` | `4` | Number of independent chains. Takes the place of `BEAM_SIZE`. |
| `SAMPLE_TEMPERATURE` | `0.85` | Divides the fused score before sampling. Lower is more deterministic; ≤ 1e-5 is greedy (argmax). This differs from `GF_TEMPERATURE`, which acts on the grammar distribution only, before fusion. |
| `SAMPLE_TOP_K` | `60` | Samples only from the k candidates with the highest fused score. 0 = off. |
| `SAMPLE_TOP_P` | `0.9` | Nucleus sampling: the smallest set of candidates whose fused probability adds up to p. 1.0 = off. |
| `SAMPLE_MIN_P` | `0.0` | Drops candidates with probability below `min_p` × the top candidate's probability. 0.0 = off. |
| `SAMPLE_TYPICAL_P` | `1.0` | Locally typical sampling cutoff. 1.0 = off. |
| `SAMPLE_SEED` | `None` | Set an integer for reproducible runs. Each λ uses the same seed. |

The filters run in this order: temperature, then top-k, top-p, min-p and
typical-p.

### 2.8 Baseline and diagnostics

| Constant | Default | What it does |
|---|---|---|
| `INCLUDE_BASELINE_WITHOUT_CONSTRAINT` | `True` | Also runs plain HF `generate()` with no grammar, for comparison. In `"beam"` mode it uses `num_beams=BEAM_SIZE`. In `"sample"` mode it uses the same `SAMPLE_*` settings as the constrained search. |
| `BASELINE_MAX_NEW_TOKENS` | `48` | Token limit for the baseline. Counted in LLM tokens, not grammar words, so it is not directly comparable with `MAX_WORDS`. |
| `SHOW_TIMER` | `True` | Passed as `verbose` to `WordBeamSearcher`. Prints the time per step for grammar queries, LLM scoring and selection. |

## 3. Common changes

- **Faster runs:** set `DECODING_MODE = "sample"` with `CANDIDATE_TOP_K` at
  50–200, and lower `SAMPLE_NUM_CHAINS` or `MAX_WORDS`.
- **More fluent text:** keep λ small (0.01–0.1).
- **Text closer to the grammar's preferences:** raise λ toward 1.
- **Reproducible output:** use `DECODING_MODE = "beam"`, or set `SAMPLE_SEED`.
- **Different grammar or probabilities:** change the stage 0–1 constants,
  then delete `grammars/rgl/build/Lang.pgf`.
- **Different hardware:** see [docs/device_setup.md](docs/device_setup.md).

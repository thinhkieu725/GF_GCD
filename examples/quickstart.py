"""Word-level grammar-LM fusion on the toy Food grammar.

Builds the toy Food grammar with its probability file (`--probs`), then
decodes with a small model through `WordBeamSearcher` and prints a lambda
sweep (0.0 = pure LM within the grammar, 1.0 = pure grammar).

Requires Python >= 3.11, the `gf` binary on PATH and `pip install pgf`;
downloads GPT-2 on first run:

    python examples/quickstart.py [model_name] [lambda ...]
"""

import sys
import tempfile
from pathlib import Path

from gf_gcd import ConstrainedGenerator, GFProbRuntime, WordBeamSearcher, compile_grammar

PROJECT_ROOT = Path(__file__).parent.parent
TOY = PROJECT_ROOT / "grammars" / "toy"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
LAMBDAS = [float(x) for x in sys.argv[2:]] or [0.0, 0.3, 1.0]


def main():
    generator = ConstrainedGenerator(MODEL, device_map=None)  # plain CPU, no `accelerate` needed
    prompt = "Here is a comment about food:"

    with tempfile.TemporaryDirectory() as tmp:
        compile_grammar(TOY / "FoodEng.gf", tmp, probs_file=TOY / "Food.probs")
        runtime = GFProbRuntime(tmp, default_pgf="Food.pgf")

        print(f"model={MODEL}  prompt={prompt!r}\n")
        print("word-level fusion (WordBeamSearcher, beam=4):")
        for lam in LAMBDAS:
            searcher = WordBeamSearcher(
                generator.model, generator.tokenizer, runtime, lambda_gf=lam, beam_size=4
            )
            hyps = searcher.search(prompt, max_words=10, num_return=2)
            best = hyps[0]
            print(
                f"  lambda={lam:4.1f}  ->  {best.text!r}   "
                f"(gf={best.gf_logprob:6.2f}, lm={best.llm_logprob:7.2f})"
            )


if __name__ == "__main__":
    main()

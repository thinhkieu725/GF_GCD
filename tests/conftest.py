import shutil
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
TOY_GRAMMAR_SRC = PROJECT_ROOT / "grammars" / "toy"

requires_gf = pytest.mark.skipif(shutil.which("gf") is None, reason="gf binary not on PATH")


@pytest.fixture(scope="session")
def prob_grammar_dir(tmp_path_factory) -> Path:
    """The toy Food grammar compiled with its probability file (for GFProbRuntime & co)."""
    from gf_gcd.compile import compile_grammar

    out = tmp_path_factory.mktemp("pgf_probs")
    compile_grammar(TOY_GRAMMAR_SRC / "FoodEng.gf", out, probs_file=TOY_GRAMMAR_SRC / "Food.probs")
    assert (out / "Food.pgf").exists()
    return out

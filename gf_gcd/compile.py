"""Compile a word-level GF grammar into a .pgf with `gf -make`."""

import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Sequence, Union


def compile_grammar(
    gf_files: Union[str, Path, Sequence[Union[str, Path]]],
    output_dir: Union[str, Path],
    output_name: str = None,
    gf_binary: str = "gf",
    probs_file: Union[str, Path, None] = None,
) -> Path:
    """Compile concrete .gf file(s) into a .pgf with `gf -make`.

    `probs_file` is a GF probabilities file (lines of `FunName <prob>`,
    probabilities normalized per result category) passed as `--probs=`;
    the resulting .pgf ranks parses/completions by these probabilities,
    which is what `GFProbRuntime` reads.

    Returns the path of the produced .pgf inside `output_dir`.
    """
    if shutil.which(gf_binary) is None:
        raise RuntimeError(f"GF binary {gf_binary!r} not found on PATH")

    if isinstance(gf_files, (str, Path)):
        gf_files = [gf_files]
    gf_files = [Path(f).resolve() for f in gf_files]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [gf_binary, "-make"]
    if probs_file is not None:
        probs_file = Path(probs_file).resolve()
        if not probs_file.exists():
            raise FileNotFoundError(f"probs file does not exist: {probs_file}")
        cmd += [f"--probs={probs_file}"]
    if output_name:
        cmd += ["-name", output_name]
    cmd += [str(f) for f in gf_files]

    result = subprocess.run(cmd, cwd=output_dir, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"gf -make failed ({shlex.join(cmd)}):\n{result.stdout}\n{result.stderr}"
        )

    pgfs = sorted(output_dir.glob("*.pgf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not pgfs:
        raise RuntimeError(f"gf -make succeeded but produced no .pgf in {output_dir}")
    return pgfs[0]

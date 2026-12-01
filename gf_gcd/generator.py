"""HuggingFace causal-LM wrapper: model/tokenizer loading + baseline generation.

Grammar-constrained decoding itself happens in `WordBeamSearcher`, which takes
this wrapper's `.model` / `.tokenizer`. `ConstrainedGenerator.generate()` is
plain, *unconstrained* HF generation, kept as the no-grammar baseline to
compare word-level fusion against.

Distilled from epfl-dlab/GCD's HFModelPL.sample(), with the PyTorch Lightning,
Hydra and wandb scaffolding removed. Adds optional per-token log-probabilities
via `transformers`' compute_transition_scores.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """One entry per prompt; `texts[i]` holds the num_return_sequences candidates."""

    texts: List[List[str]]
    sequences: torch.Tensor  # (batch * num_return_sequences, gen_len), prompt removed
    # per generated token: log P(token | prefix); same leading dim as `sequences`.
    token_logprobs: Optional[torch.Tensor] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def first_texts(self) -> List[str]:
        return [candidates[0] for candidates in self.texts]


class ConstrainedGenerator:
    """Loads a HF causal LM + tokenizer for `WordBeamSearcher` and baseline generation."""

    def __init__(
        self,
        pretrained_model_name_or_path: Union[str, Path],
        half_precision: bool = False,
        device_map: str = "auto",
        hf_model_kwargs: Optional[Dict[str, Any]] = None,
    ):
        model_path = pretrained_model_name_or_path
        if isinstance(model_path, str) and (model_path.startswith("/") or model_path.startswith(".")):
            model_path = Path(model_path)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # left padding so that every prompt in a batch ends at the same position
        # and prompt_length cleanly separates prompt from generation
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.float16 if half_precision else torch.float32,
            device_map=device_map,
            **(hf_model_kwargs or {}),
        )
        self.model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompts: Union[str, Sequence[str]],
        return_token_logprobs: bool = False,
        skip_special_tokens: bool = True,
        seed: Optional[int] = None,
        **hf_generation_params: Any,
    ) -> GenerationResult:
        """Generate unconstrained completions (the no-grammar baseline).

        Args:
            prompts: a prompt or a batch of prompts.
            return_token_logprobs: also return log P of each generated token.
            hf_generation_params: forwarded to `model.generate`
                (max_new_tokens, num_beams, do_sample, ...).
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        if seed is not None:
            torch.manual_seed(seed)

        input_device = next(self.model.parameters()).device
        encoded = self.tokenizer(list(prompts), padding=True, return_tensors="pt").to(input_device)
        prompt_length = encoded["input_ids"].shape[1]

        hf_generation_params.setdefault("pad_token_id", self.tokenizer.pad_token_id)
        outputs = self.model.generate(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            return_dict_in_generate=True,
            output_scores=return_token_logprobs,
            **hf_generation_params,
        )

        gen_sequences = outputs.sequences[:, prompt_length:]

        token_logprobs = None
        if return_token_logprobs:
            token_logprobs = self.model.compute_transition_scores(
                outputs.sequences,
                outputs.scores,
                beam_indices=getattr(outputs, "beam_indices", None),
                normalize_logits=True,
            )

        decoded = self.tokenizer.batch_decode(gen_sequences, skip_special_tokens=skip_special_tokens)
        num_return = len(decoded) // len(prompts)
        grouped = [decoded[i * num_return : (i + 1) * num_return] for i in range(len(prompts))]

        return GenerationResult(
            texts=grouped,
            sequences=gen_sequences,
            token_logprobs=token_logprobs,
            raw={"generation_outputs": outputs},
        )

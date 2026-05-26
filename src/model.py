"""Model loading and inference.

Wraps a fine-tuned Hugging Face language model behind a small ``ModelManager``
class. The model is loaded once (at startup) and reused for every request.
"""

from __future__ import annotations

import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import config

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the model or tokenizer cannot be loaded."""


class ModelManager:
    """Loads a fine-tuned model and answers medical questions.

    Load the model once at application startup::

        manager = ModelManager()
        manager.load()
        answer = manager.answer("What are the symptoms of dehydration?")
    """

    def __init__(self, model_name: str | None = None, hf_token: str | None = None) -> None:
        self._model_name: str = model_name or config.model_name
        self._hf_token: str = hf_token or config.hf_token
        self._device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer: AutoTokenizer | None = None
        self._model: AutoModelForCausalLM | None = None

    @property
    def is_ready(self) -> bool:
        """True once the model and tokenizer are loaded."""
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        """Load the tokenizer and model from Hugging Face.

        Raises:
            ModelLoadError: If loading fails for any reason.
        """
        if self.is_ready:
            return

        logger.info("Loading model %r on device %r...", self._model_name, self._device)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_name,
                token=self._hf_token,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_name,
                token=self._hf_token,
                torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
            )
            self._model.to(self._device)
            self._model.eval()
        except Exception as exc:  # noqa: BLE001 - surface any load failure clearly
            raise ModelLoadError(
                f"Failed to load model {self._model_name!r}: {exc}"
            ) from exc

        logger.info("Model loaded successfully.")

    def answer(self, question: str, max_new_tokens: int = 256) -> str:
        """Generate an answer to a medical question.

        Args:
            question: The user's medical question.
            max_new_tokens: Maximum number of tokens to generate.

        Returns:
            The model's generated answer as plain text.

        Raises:
            RuntimeError: If the model has not been loaded.
            ValueError: If the question is empty.
        """
        if not self.is_ready:
            raise RuntimeError("Model is not loaded. Call load() at startup.")

        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        assert self._tokenizer is not None and self._model is not None  # for type checkers

        prompt: str = f"Question: {question}\nAnswer:"
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens, excluding the prompt.
        generated_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
        text: str = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        return text.strip()

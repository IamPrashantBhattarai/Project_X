"""
Preprocessor — normalization + tokenization for log anomaly detection.

KEY CONCEPT: WHY TWO STEPS (normalization THEN tokenization)?
-------------------------------------------------------------
Step 1 - NORMALIZATION (rule-based regex):
  Replaces high-cardinality variable tokens with semantic placeholders.
  "blk_-1608999687919862906" → "<BLOCK>"
  "10.250.19.102"            → "<IP>"

  Without this, DistilBERT's 30,522-token vocabulary sees "blk_-1608" as
  unknown tokens ([UNK]). With normalization, it sees "<BLOCK>" — a stable,
  meaningful token it can learn from.

Step 2 - TOKENIZATION (model-specific):
  The HuggingFace tokenizer converts text → integer IDs that the model understands.
  "Received <BLOCK> of size <*>" → [101, 2363, 1026, 10755, 1028, 1997, ...]
                                        [CLS]  received  <     BLOCK    >   of

  We add the [CLS] token (id=101) automatically — this is the token whose
  embedding we'll use for classification (it aggregates the full sequence).

KEY CONCEPT: DYNAMIC PADDING vs FIXED PADDING
  - Fixed: every sequence padded to 512 tokens. Wastes memory on short logs.
  - Dynamic (what we use): pad each BATCH to the longest sequence in that batch.
    Most log lines are 20-80 tokens. This is ~6x faster training.

KEY CONCEPT: ATTENTION MASK
  When we pad sequences, we don't want the model to "attend" to padding tokens.
  The attention mask (1=real token, 0=padding) tells the transformer to ignore
  pad positions. This is NOT optional — ignoring it gives worse accuracy.
"""

from __future__ import annotations

import re
from typing import Any

from transformers import AutoTokenizer, BatchEncoding


class LogNormalizer:
    """
    Applies regex normalization rules to a log message string.

    Converts variable, high-cardinality tokens into stable placeholders
    so the transformer vocabulary is not overwhelmed with noise.
    """

    def __init__(self, patterns: list[dict[str, str]]) -> None:
        # Compile all patterns once — compiled regex is ~10x faster than str methods
        self._rules: list[tuple[re.Pattern, str]] = [
            (re.compile(p["pattern"]), p["replacement"])
            for p in patterns
        ]

    def normalize(self, text: str) -> str:
        for pattern, replacement in self._rules:
            text = pattern.sub(replacement, text)
        return text.strip()

    def normalize_batch(self, texts: list[str]) -> list[str]:
        return [self.normalize(t) for t in texts]


class LogTokenizer:
    """
    Wraps a HuggingFace AutoTokenizer with settings tuned for log data.

    KEY CONCEPT: AutoTokenizer
    ---------------------------
    AutoTokenizer.from_pretrained("distilbert-base-uncased") downloads
    the EXACT tokenizer that was used to train DistilBERT. You MUST use
    the matching tokenizer — using a different one would be like trying to
    decode Morse code with a different codebook.

    The tokenizer is model-specific:
    - BERT/DistilBERT → WordPiece tokenization
    - GPT/Mistral     → Byte-Pair Encoding (BPE)
    - LLaMA           → SentencePiece

    Each splits text differently, but AutoTokenizer handles this for you.
    """

    def __init__(self, model_name: str, max_length: int = 512) -> None:
        self.model_name = model_name
        self.max_length = max_length
        # use_fast=True uses the Rust-based tokenizer — 100x faster than Python
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    def tokenize(self, texts: list[str], padding: str = "longest") -> BatchEncoding:
        """
        Tokenize a batch of log messages.

        Args:
            texts:   list of normalized log strings
            padding: "longest" for dynamic padding (training/eval batch),
                     "max_length" for fixed padding (needed for some ONNX exports)

        Returns:
            BatchEncoding with keys:
              - input_ids:      (batch, seq_len) int tensor — token IDs
              - attention_mask: (batch, seq_len) int tensor — 1=real, 0=pad
              - token_type_ids: (batch, seq_len) — only for BERT variants (always 0 for single-sentence)
        """
        return self.tokenizer(
            texts,
            padding=padding,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",  # return PyTorch tensors directly
        )

    def tokenize_single(self, text: str) -> BatchEncoding:
        """Convenience wrapper for a single string (adds batch dimension)."""
        return self.tokenize([text])


class LogPreprocessor:
    """
    End-to-end preprocessing: raw log text → model-ready tensors.

    Pipeline:
        raw log → normalize (regex) → tokenize (HuggingFace) → BatchEncoding
    """

    def __init__(self, config: dict[str, Any]) -> None:
        prep_cfg = config["preprocessing"]
        model_cfg = config["model"]

        self.normalizer = LogNormalizer(prep_cfg["normalization_patterns"])
        self.tokenizer = LogTokenizer(
            model_name=model_cfg["name"],
            max_length=prep_cfg["max_length"],
        )

    def process(self, texts: list[str], padding: str = "longest") -> BatchEncoding:
        """Normalize then tokenize a batch of raw log strings."""
        normalized = self.normalizer.normalize_batch(texts)
        return self.tokenizer.tokenize(normalized, padding=padding)

    def process_single(self, text: str) -> BatchEncoding:
        return self.process([text])

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.tokenizer.vocab_size

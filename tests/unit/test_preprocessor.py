"""
Unit tests for the preprocessing pipeline.

KEY CONCEPT: WHAT TO TEST IN ML CODE
----------------------------------------
ML bugs are silent — wrong predictions don't throw exceptions.
Tests catch:
  1. Shape bugs — wrong tensor dimensions crash training silently
  2. Label bugs — swapped 0/1 → model learns opposite of intent
  3. Normalization bugs — regex replaces too much or too little
  4. Tokenization bugs — truncation discards important content

Test the DATA pipeline rigorously. Model accuracy you can observe;
data correctness bugs you cannot.
"""

import pytest
import torch

from src.data.config_loader import load_config
from src.data.preprocessor import LogNormalizer, LogTokenizer, LogPreprocessor


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def normalizer(config):
    return LogNormalizer(config["preprocessing"]["normalization_patterns"])


@pytest.fixture
def tokenizer(config):
    return LogTokenizer(
        model_name=config["model"]["name"],
        max_length=config["preprocessing"]["max_length"],
    )


# ── LogNormalizer Tests ────────────────────────────────────────────────────────

class TestLogNormalizer:

    def test_ip_replacement(self, normalizer):
        text = "Connection from 192.168.1.100 timed out"
        result = normalizer.normalize(text)
        assert "<IP>" in result
        assert "192.168.1.100" not in result

    def test_block_id_replacement(self, normalizer):
        text = "Received block blk_-1608999687919862906 of size 67108864"
        result = normalizer.normalize(text)
        assert "<BLOCK>" in result
        assert "blk_-1608999687919862906" not in result

    def test_hex_replacement(self, normalizer):
        text = "Checksum 0xDEADBEEF failed"
        result = normalizer.normalize(text)
        assert "<HEX>" in result

    def test_path_replacement(self, normalizer):
        text = "File /user/hadoop/data/file.txt not found"
        result = normalizer.normalize(text)
        assert "<PATH>" in result
        assert "/user/hadoop/data/file.txt" not in result

    def test_normal_text_unchanged(self, normalizer):
        text = "Received block of size from node"
        result = normalizer.normalize(text)
        # Core words should survive normalization
        assert "Received" in result
        assert "block" in result

    def test_batch_normalization(self, normalizer):
        texts = [
            "Connection from 10.0.0.1",
            "Block blk_12345 written",
            "Normal log message here",
        ]
        results = normalizer.normalize_batch(texts)
        assert len(results) == 3
        assert "<IP>" in results[0]
        assert "<BLOCK>" in results[1]


# ── LogTokenizer Tests ─────────────────────────────────────────────────────────

class TestLogTokenizer:

    def test_output_keys(self, tokenizer):
        encoding = tokenizer.tokenize(["test log message"])
        assert "input_ids" in encoding
        assert "attention_mask" in encoding

    def test_batch_dimension(self, tokenizer):
        texts = ["first log", "second log", "third log"]
        encoding = tokenizer.tokenize(texts)
        assert encoding["input_ids"].shape[0] == 3

    def test_max_length_truncation(self, tokenizer):
        # A very long text should be truncated to max_length
        long_text = "word " * 1000
        encoding = tokenizer.tokenize([long_text], padding="max_length")
        assert encoding["input_ids"].shape[1] <= tokenizer.max_length

    def test_attention_mask_values(self, tokenizer):
        # Attention mask must only contain 0s and 1s
        encoding = tokenizer.tokenize(["short"], padding="max_length")
        mask = encoding["attention_mask"]
        assert torch.all((mask == 0) | (mask == 1))

    def test_attention_mask_no_attend_padding(self, tokenizer):
        # Real tokens should have mask=1, padding tokens mask=0
        encoding = tokenizer.tokenize(["short log"], padding="max_length")
        mask = encoding["attention_mask"][0]
        input_ids = encoding["input_ids"][0]
        pad_token_id = tokenizer.tokenizer.pad_token_id
        # Wherever input is padding, mask should be 0
        padding_positions = (input_ids == pad_token_id)
        assert (mask[padding_positions] == 0).all()

    def test_cls_token_present(self, tokenizer):
        # DistilBERT always starts with [CLS] token (id=101)
        encoding = tokenizer.tokenize(["any text"])
        cls_token_id = tokenizer.tokenizer.cls_token_id
        assert encoding["input_ids"][0, 0].item() == cls_token_id

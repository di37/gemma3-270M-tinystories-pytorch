"""Data preparation for pre-training, plus tokenizers to compare with GPT-2's.

Exports:
    TinyStoriesPreparer: download -> tokenize -> ``data/processed_datasets/<split>.bin``.
    processor_gpt2_tokenizer: GPT-2 tokenizer in ``Dataset.map`` format (used by the pipeline).
    processor_gemma3_tokenizer: the official Gemma 3 tokenizer, same format (kept for comparison).
    ByteTokenizer: one token per UTF-8 byte (vocabulary 256 + special tokens).
    BPETrainer, BPETokenizer: train / save / load a byte-level BPE (Hugging Face ``tokenizers``).

``data_processor.tokenizer_compare`` (not imported here, so it runs cleanly with ``python -m``) measures
characters per token and vocabulary size side by side. The pre-training pipeline uses GPT-2's tiktoken
only; the other tokenizers are for comparison.
"""

from data_processor.bpe import BPETokenizer, BPETrainer
from data_processor.byte_tokenizer import ByteTokenizer
from data_processor.preparer import TinyStoriesPreparer
from data_processor.process import processor_gemma3_tokenizer, processor_gpt2_tokenizer

__all__ = [
    "BPETokenizer",
    "BPETrainer",
    "ByteTokenizer",
    "TinyStoriesPreparer",
    "processor_gemma3_tokenizer",
    "processor_gpt2_tokenizer",
]

"""Data preparation for pre-training.

Exports:
    TinyStoriesPreparer: download -> tokenize -> ``data/processed_datasets/<split>.bin``.
    processor_gpt2_tokenizer: GPT-2 tokenizer in ``Dataset.map`` format (used by the pipeline).
    processor_gemma3_tokenizer: the official Gemma 3 tokenizer, same format (kept for comparison).
"""

from data_processor.preparer import TinyStoriesPreparer
from data_processor.process import processor_gemma3_tokenizer, processor_gpt2_tokenizer

__all__ = ["TinyStoriesPreparer", "processor_gemma3_tokenizer", "processor_gpt2_tokenizer"]

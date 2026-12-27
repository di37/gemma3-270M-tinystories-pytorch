"""Tokenizer functions in the ``datasets.Dataset.map`` format: ``{"text": ...} -> {"ids", "len"}``."""

from functools import lru_cache

import tiktoken

GPT2_EOT_ID = 50256          # <|endoftext|>, the separator between stories
GEMMA3_TOKENIZER = "google/gemma-3-270m"


@lru_cache(maxsize=1)
def _gemma3_tokenizer():
    """Loads the Gemma 3 tokenizer once per process (Hugging Face, needs model access)."""
    # Use the HuggingFace transformers library to load the google/gemma-3-270m tokenizer
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(GEMMA3_TOKENIZER)


def processor_gemma3_tokenizer(example: dict) -> dict:
    """Tokenizes with the official Gemma 3 tokenizer (not used by the pipeline; see README).

    Works for both batched and non-batched ``Dataset.map`` calls.

    Args:
        example: ``{"text": str}`` or ``{"text": list[str]}``.

    Returns:
        ``{"ids": list[int], "len": int}``, or lists of those for a batch.
    """
    tokenizer = _gemma3_tokenizer()
    texts = example['text']
    if isinstance(texts, list):
        # Batched mode: process each text in the batch
        ids = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
        lens = [len(i) for i in ids]
        return {'ids': ids, 'len': lens}
    # Single example mode
    ids = tokenizer.encode(texts, add_special_tokens=False)
    return {'ids': ids, 'len': len(ids)}


# Some functions from https://github.com/karpathy/nanoGPT/blob/master/data/openwebtext/prepare.py

def processor_gpt2_tokenizer(example: dict) -> dict:
    """Tokenizes one story with GPT-2's BPE and appends ``<|endoftext|>``.

    The end-of-text token after every story (FIXES.md section 3) tells the model where a story ends
    once all stories are concatenated into one long token stream.

    Args:
        example: ``{"text": str}``, one story.

    Returns:
        ``{"ids": list[int], "len": int}``; the last id is always 50256.
    """
    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary(example['text'])  # encode_ordinary ignores any special tokens
    ids.append(enc.eot_token)  # FIX: <|endoftext|> (50256) after every story, so the model learns where stories end
    out = {'ids': ids, 'len': len(ids)}
    return out

"""Shared helpers for the alignment tests: a tiny Gemma 3 config and a literal Instruct sample."""
import torch

EOS = 50256

# A tiny random Gemma 3 with the real GPT-2 vocabulary, so it runs on the CPU in milliseconds.
TINY_CONFIG = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 64,
    "n_heads": 4,
    "n_layers": 2,
    "hidden_dim": 128,
    "head_dim": 16,
    "qk_norm": True,
    "n_kv_groups": 1,
    "rope_local_base": 10000.0,
    "rope_base": 1000000.0,
    "sliding_window": 32,
    "layer_types": ["sliding_attention", "full_attention"],
    "dtype": "bfloat16",
    "query_pre_attn_scalar": 16,
}


def tiny_model(seed=0):
    from architecture.gemma3 import Gemma3Model
    torch.manual_seed(seed)
    return Gemma3Model({**TINY_CONFIG, "dtype": torch.float32})


# Copied from the real TinyStories-Instruct-valid.txt layout: the file starts mid-record (no Story:
# header), field order varies, Summary can follow the story, and Story: can carry text on its line.
SAMPLE_TEXT = """ooks. He said, "Yes, please."
Summary: A boy is read a story.
<|endoftext|>
Random sentence: They are very excited and want to fly too.
Features: Dialogue
Summary: Tom and Anna fly on a big plane.
Story:
Tom and Anna are brother and sister. They are going on a holiday.
"Look, Anna, that plane is so big!" Tom says.
They are flying to their holiday.
<|endoftext|>
Summary: Tom and Lily escape from a scary house.
Features: Dialogue, BadEnding
Words: escape, war, tall
Story:
Tom and Lily were friends. They wanted to escape.
They ran until they reached a tall tree.
Summary: Tom and Lily escape and find a tree house.
<|endoftext|>
Words: meet, waffle, new
Story: Once upon a time, a girl met a waffle. It was new.
<|endoftext|>
"""

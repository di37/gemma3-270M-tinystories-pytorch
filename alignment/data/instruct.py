"""TinyStories-Instruct: download, parse into records, and turn records into prompts and responses.

The raw files are plain text. Records are separated by a line ``<|endoftext|>``. Inside a record each
field starts with a header ("Words:", "Features:", "Summary:", "Random sentence:", "Story:") and the
order varies from record to record; the Summary often comes *after* the story. Example::

    Features: Dialogue
    Words: escape, war, tall
    Story:
    Tom and Lily were friends. ...
    Summary: Tom and Lily escape from a scary house ...
    <|endoftext|>

A record becomes ``{"words": [...], "features": [...], "summary": str | None, "story": str}``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path

import tiktoken

EOS_ID = 50256          # GPT-2 <|endoftext|>: ends every story in the pre-training data
PAD_ID = EOS_ID         # GPT-2 has no pad token; padding is never attended (causal mask) or trained on
EOS_TEXT = "<|endoftext|>"
INSTRUCT_REPO = "roneneldan/TinyStoriesInstruct"
INSTRUCT_FILES = {"train": "TinyStories-Instruct-train.txt", "valid": "TinyStories-Instruct-valid.txt"}
INSTRUCT_DIR = "data/instruct"

_FIELD = re.compile(r"^(Features|Words|Summary|Random sentence|Story):[ ]?(.*)$")


def get_tokenizer() -> tiktoken.Encoding:
    """The GPT-2 tokenizer every stage uses.

    Returns:
        tiktoken's ``"gpt2"`` encoding (50,257 tokens, end-of-text id 50256).
    """
    return tiktoken.get_encoding("gpt2")


# ---------- files ----------

def instruct_file(split: str, data_dir: str | os.PathLike = INSTRUCT_DIR) -> Path:
    """Path of the train/valid text file, downloaded from Hugging Face on first use (~2.7 GB for train).

    Args:
        split: ``"train"`` or ``"valid"``.
        data_dir: Directory the file lives in.

    Returns:
        The local file.
    """
    path = Path(data_dir) / INSTRUCT_FILES[split]
    if not path.exists():
        from huggingface_hub import hf_hub_download
        print(f"[data] downloading {INSTRUCT_FILES[split]} from {INSTRUCT_REPO} ...")
        hf_hub_download(INSTRUCT_REPO, INSTRUCT_FILES[split], repo_type="dataset", local_dir=data_dir)
    return path


def data_file(path: str | os.PathLike, split: str) -> Path:
    """Resolves a data file given on the command line or in a config.

    The standard Instruct files are downloaded on first use; any other missing path is an error.

    Args:
        path: The file.
        split: ``"train"`` or ``"valid"`` (decides which standard file the name may refer to).

    Returns:
        An existing file.

    Raises:
        SystemExit: If ``path`` does not exist and is not a standard Instruct file.
    """
    path = Path(path)
    if path.exists():
        return path
    if path.name == INSTRUCT_FILES[split]:
        return instruct_file(split, path.parent)
    raise SystemExit(f"data file not found: {path}")


# ---------- parsing ----------

def _split_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_record(text: str) -> dict | None:
    """Parses one record's text.

    Args:
        text: The lines between two ``<|endoftext|>`` separators.

    Returns:
        ``{"words", "features", "summary", "story"}``, or ``None`` when the record has no story.
        If a field repeats, the first value wins; the story keeps its line breaks.
    """
    fields, story_lines, in_story = {}, None, False
    for line in text.strip("\n").split("\n"):
        match = _FIELD.match(line)
        if match:
            name, value = match.groups()
            in_story = name == "Story"
            if in_story:
                story_lines = [value] if value.strip() else []
            else:
                fields.setdefault(name, value.strip())   # keep the first one if a field repeats
        elif in_story:
            story_lines.append(line)
    story = "\n".join(story_lines or []).strip()
    if not story:
        return None
    return {
        "words": _split_list(fields.get("Words", "")),
        "features": _split_list(fields.get("Features", "")),
        "summary": fields.get("Summary") or None,
        "story": story,
    }


def parse_records(text: str) -> list[dict]:
    """Parses a whole file's text into records, skipping the ones without a story.

    Args:
        text: Several records separated by ``<|endoftext|>``.

    Returns:
        The records, in file order.
    """
    chunks = text.split(EOS_TEXT)
    return [r for r in (parse_record(chunk) for chunk in chunks) if r is not None]


def iter_records(path: str | os.PathLike) -> Iterator[dict]:
    """Streams records from a (possibly multi-GB) file without reading it all into memory.

    Args:
        path: An Instruct text file.

    Yields:
        One record dict at a time, in file order.
    """
    lines = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == EOS_TEXT:
                record = parse_record("".join(lines))
                lines = []
                if record is not None:
                    yield record
            else:
                lines.append(line)
    record = parse_record("".join(lines))
    if record is not None:
        yield record


def load_records(path: str | os.PathLike, limit: int | None = None, skip: int = 0,
                 require_words: bool = False) -> list[dict]:
    """The first ``limit`` usable records after skipping ``skip`` of them.

    Skips keep the data slices of the stages disjoint (SFT, reward model and RL prompts).

    Args:
        path: An Instruct text file.
        limit: Maximum number of records to return (``None`` = all).
        skip: Usable records to skip first.
        require_words: Only count records that list required words.

    Returns:
        The records.
    """
    out = []
    for i, record in enumerate(r for r in iter_records(path) if r["words"] or not require_words):
        if i < skip:
            continue
        if limit is not None and len(out) >= limit:
            break
        out.append(record)
    return out


# ---------- prompt / response template ----------

def format_prompt(record: dict) -> str:
    """Our short instruction template; only fields present in the record are listed.

    Args:
        record: A parsed record.

    Returns:
        ``"Write a story.\\nWords: ...\\nFeatures: ...\\nSummary: ...\\nStory:"``.
    """
    lines = ["Write a story."]
    if record["words"]:
        lines.append("Words: " + ", ".join(record["words"]))
    if record["features"]:
        lines.append("Features: " + ", ".join(record["features"]))
    if record["summary"]:
        lines.append("Summary: " + record["summary"])
    lines.append("Story:")
    return "\n".join(lines)


def format_response(story: str) -> str:
    """The text the model should write after the prompt.

    Args:
        story: The story text.

    Returns:
        A space, the story, then ``<|endoftext|>``.
    """
    return " " + story + EOS_TEXT


def encode_prompt(enc: tiktoken.Encoding, record: dict) -> list[int]:
    """Token ids of ``format_prompt(record)``.

    Args:
        enc: The GPT-2 tokenizer.
        record: A parsed record.

    Returns:
        The prompt's token ids.
    """
    return enc.encode_ordinary(format_prompt(record))


def encode_response(enc: tiktoken.Encoding, story: str) -> list[int]:
    """Token ids of ``format_response(story)``.

    ``encode_ordinary`` would split the literal ``<|endoftext|>`` into ordinary pieces, so the
    end-of-text id is appended directly.

    Args:
        enc: The GPT-2 tokenizer.
        story: The story text.

    Returns:
        Ids ending with ``EOS_ID``.
    """
    return enc.encode_ordinary(" " + story) + [EOS_ID]

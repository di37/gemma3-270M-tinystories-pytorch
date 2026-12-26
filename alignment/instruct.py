import os, sys
from os.path import dirname as up

sys.path.append(os.path.abspath(os.path.join(up(__file__), os.pardir)))

# TinyStories-Instruct: download, parse into records, and turn records into prompts and responses.
#
# The raw files are plain text. Records are separated by a line "<|endoftext|>". Inside a record each
# field starts with a header ("Words:", "Features:", "Summary:", "Random sentence:", "Story:") and the
# order varies from record to record; the Summary often comes *after* the story. Example:
#
#   Features: Dialogue
#   Words: escape, war, tall
#   Story:
#   Tom and Lily were friends. ...
#   Summary: Tom and Lily escape from a scary house ...
#   <|endoftext|>

import re
from pathlib import Path

import tiktoken

EOS_ID = 50256          # GPT-2 <|endoftext|>: ends every story in the pre-training data
PAD_ID = EOS_ID         # GPT-2 has no pad token; padding is never attended (causal mask) or trained on
EOS_TEXT = "<|endoftext|>"
INSTRUCT_REPO = "roneneldan/TinyStoriesInstruct"
INSTRUCT_FILES = {"train": "TinyStories-Instruct-train.txt", "valid": "TinyStories-Instruct-valid.txt"}

_FIELD = re.compile(r"^(Features|Words|Summary|Random sentence|Story):[ ]?(.*)$")


def get_tokenizer():
    return tiktoken.get_encoding("gpt2")


def instruct_file(split, data_dir="data/instruct"):
    """Path of the train/valid text file, downloaded from Hugging Face on first use (~2.7 GB for train)."""
    path = Path(data_dir) / INSTRUCT_FILES[split]
    if not path.exists():
        from huggingface_hub import hf_hub_download
        print(f"[data] downloading {INSTRUCT_FILES[split]} from {INSTRUCT_REPO} ...")
        hf_hub_download(INSTRUCT_REPO, INSTRUCT_FILES[split], repo_type="dataset", local_dir=data_dir)
    return path


def data_file(path, split):
    """A data file given on the command line or in a config. The standard Instruct files are
    downloaded on first use; any other missing path is an error."""
    path = Path(path)
    if path.exists():
        return path
    if path.name == INSTRUCT_FILES[split]:
        return instruct_file(split, path.parent)
    raise SystemExit(f"data file not found: {path}")


def _split_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_record(text):
    """One record's text -> {words, features, summary, story}, or None when it has no story."""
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


def parse_records(text):
    chunks = text.split(EOS_TEXT)
    return [r for r in (parse_record(chunk) for chunk in chunks) if r is not None]


def iter_records(path):
    """Stream records from a (possibly multi-GB) file without reading it all into memory."""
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


def load_records(path, limit=None, skip=0, require_words=False):
    """The first `limit` usable records after skipping `skip` of them (skips keep data slices disjoint)."""
    out = []
    for i, record in enumerate(r for r in iter_records(path) if r["words"] or not require_words):
        if i < skip:
            continue
        if limit is not None and len(out) >= limit:
            break
        out.append(record)
    return out


def format_prompt(record):
    """Our short instruction template. Only fields present in the record are listed."""
    lines = ["Write a story."]
    if record["words"]:
        lines.append("Words: " + ", ".join(record["words"]))
    if record["features"]:
        lines.append("Features: " + ", ".join(record["features"]))
    if record["summary"]:
        lines.append("Summary: " + record["summary"])
    lines.append("Story:")
    return "\n".join(lines)


def format_response(story):
    return " " + story + EOS_TEXT


def encode_prompt(enc, record):
    return enc.encode_ordinary(format_prompt(record))


def encode_response(enc, story):
    """Token ids of format_response(story). encode_ordinary would split the literal '<|endoftext|>'
    into ordinary pieces, so the end-of-text id is appended directly."""
    return enc.encode_ordinary(" " + story) + [EOS_ID]

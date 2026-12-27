"""GPT-2 tokenization of a sentence, of the end-of-text marker and of a rare word (data chapter, Run it).

Run from the repository root::

    .venv/bin/python tutorial/code/data/tokenizer_demo.py
"""

import tiktoken


def main() -> None:
    """Prints the ids and pieces of a sentence and how ``<|endoftext|>`` is encoded three ways."""
    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary("Once upon a time, there was a little girl named Lily.")
    print(len(ids), "tokens:", ids)
    print([enc.decode([i]) for i in ids])
    print("vocab:", enc.n_vocab, "| eot_token:", enc.eot_token, "| max_token_value:", enc.max_token_value)
    tricky = "The end.<|endoftext|>"
    print("encode_ordinary:", enc.encode_ordinary(tricky))
    print("encode, special allowed:", enc.encode(tricky, allowed_special={"<|endoftext|>"}))
    try:
        enc.encode(tricky)
    except ValueError as err:
        print("encode, default: ValueError:", str(err).splitlines()[0][:80])
    print("rare word:", [enc.decode([i]) for i in enc.encode_ordinary(" Tyrannosaurus")])


if __name__ == "__main__":
    main()

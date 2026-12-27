# Chapter 3 — Tokenizers and data

> You will see how text becomes the integers a model reads, measure bytes against a BPE you train yourself and against GPT-2's tokenizer on TinyStories, and turn two million stories into the two token files every later chapter trains on.

**Time:** ~40 min reading, ~5 min running (plus, the first time, a download of about 1 GB and its tokenisation: about 10 min on an M4 Max with a fast connection).  **Needs:** the `.venv` from [Chapter 0](00-start-here.md); no earlier chain outputs. This chapter creates the chain's input: `data/processed_datasets/train.bin` and `validation.bin`.

## Why this matters

A language model never sees letters. It sees integers, one per **token**, and everything it can learn (spelling, grammar, where a story starts and stops) has to be present in that sequence of integers. Two decisions shape it. The **tokenizer** decides how text is cut into tokens, which sets how many tokens a story costs and how large the model's first and last layers are. The **data files** decide what the model trains on and how batches are drawn. The original data step of this repository dropped the boundary between stories, so the model never saw one (fix 3 in [FIXES.md](../FIXES.md)); the story-length statistics you compute here are the reason pre-training uses a 512-token context instead of 128 (fix 7).

## The idea

**Tokenizing.** There are three ways to cut text into pieces:

- **Characters or bytes.** One token per UTF-8 byte: a vocabulary of 256, nothing is ever unknown, but sequences are long (about one token per character of English).
- **Words.** Short sequences, but the vocabulary is huge and any word not seen in training is unknown.
- **Subwords with byte-pair encoding (BPE).** Start from the 256 bytes and repeatedly **merge** the most frequent adjacent pair into a new token, until the vocabulary reaches the size you asked for. Frequent words become one token (`' upon'`), rare words split into a few pieces (`' Tyrann' + 'osaurus'`), and nothing is ever unknown because the bytes are still there. GPT-2's tokenizer is a byte-level BPE with 50,257 tokens.

The trade-off is **characters per token** against **vocabulary size**. More characters per token means shorter sequences: cheaper attention and more story per context window. A larger vocabulary means a larger embedding table (one row of `emb_dim` numbers per token) and a larger output layer, which has to score every token at every position. You will measure that BPE trained on TinyStories reaches GPT-2's compression with a sixth of its vocabulary: TinyStories uses simple English, so a few thousand merges cover it.

**The data files.** The repository keeps GPT-2's tokenizer (the later chapters' prompt template and end-of-text id 50256 depend on it). Data preparation has three steps:

**Figure:** From the TinyStories dataset to the training batches of Chapter 4

```mermaid
flowchart LR
    A["TinyStories: 2.1M stories"] --> B["GPT-2 BPE + end-of-text 50256"]
    B --> C["train.bin, validation.bin (uint16)"]
    C --> D["MemmapBatcher: random windows"]
    D --> E["Gemma 3 model (Chapter 4)"]
```

1. **Download** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories): 2,119,719 training stories and 21,990 validation stories of simple English.
2. **Tokenize** every story with GPT-2's BPE and append the end-of-text token, id 50256.
3. **Concatenate** all ids of a split into one long array and write it to disk as raw 16-bit integers: `train.bin` and `validation.bin`.

A training batch is a handful of random windows cut from that long array. The target at each position is simply the next id:

```text
validation.bin:  ... happy  .  They played ... friends  .  <eot>  Once  upon  a  time  ...
window x:            [happy  .  They played ... friends  .  <eot>  Once  upon]
window y:                   [.  They played ... friends  .  <eot>  Once  upon  a]
```

Windows ignore story boundaries. Because every story ends with `<|endoftext|>`, the model can learn that what follows it is a new story and that nothing before it matters.

## Code tour

### `ByteTokenizer`: one token per byte

[`data_processor/byte_tokenizer.py`](../data_processor/byte_tokenizer.py) is the simplest tokenizer there is: ids 0–255 are the raw UTF-8 bytes and special tokens get the ids after them, so `<|endoftext|>` is 256. Encoding is one line:

```python
ids = list(text.encode("utf-8"))
return ids + [self.special_id(EOT_TEXT)] if add_eot else ids
```

Decoding collects bytes until it meets a special id and decodes them with `errors="replace"`, so a sequence cut in the middle of a multi-byte character (`é` is two bytes) shows the replacement character `�` instead of crashing. It is the baseline the BPE tokenizers are measured against.

### `BPETrainer` and `BPETokenizer`: a BPE you train yourself

[`data_processor/bpe.py`](../data_processor/bpe.py) trains a byte-level BPE with Hugging Face's `tokenizers` library (installed with `transformers`). `BPETrainer` is a frozen dataclass of settings (`vocab_size`, `min_frequency=2`, `special_tokens=("<|endoftext|>",)`) that refuses a vocabulary below 257; `train` sets up the same scheme as GPT-2:

```python
tokenizer = tk.Tokenizer(tk.models.BPE())
tokenizer.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = tk.decoders.ByteLevel()
trainer = tk.trainers.BpeTrainer(vocab_size=self.vocab_size, min_frequency=self.min_frequency,
                                 special_tokens=list(self.special_tokens), show_progress=False,
                                 initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet())
tokenizer.train_from_iterator(texts, trainer=trainer)
```

The **pre-tokenizer** first splits text into words and maps every byte to a printable character (a space becomes `Ġ`), so merges never cross a word boundary. The `initial_alphabet` holds all 256 byte symbols, so any text can be encoded. `min_frequency=2` means a pair must occur at least twice to be merged; when the training text runs out of such pairs, training stops early and the vocabulary is smaller than you asked for (you will see that happen). The trained tokenizer comes back as a `BPETokenizer`, with `encode`, `decode`, `eot_token`, `save(path)` (one JSON file) and `BPETokenizer.load(path)`.

### `tokenizer_compare`: characters per token, side by side

[`data_processor/tokenizer_compare.py`](../data_processor/tokenizer_compare.py) runs as `python -m data_processor.tokenizer_compare`. It reads the first `--train_chars` characters of a text file (stories separated by `<|endoftext|>`), trains one BPE per `--vocab_sizes` value on them, and then measures every tokenizer (bytes, each BPE, GPT-2) on the **next** `--eval_chars` characters, which none of the BPEs has seen. `tokenizer_stats` simply counts characters and tokens; the table reports their ratio. Its default `--text_file` is the TinyStories-Instruct file that Chapter 8 downloads; in this chapter you point it at the TinyStories validation stories instead, decoded from your own `validation.bin` by [`tutorial/code/data/export_stories.py`](code/data/export_stories.py). GPT-2's BPE is lossless, so decoding the token file gives back the original text.

### GPT-2 through tiktoken, and the end-of-text fix

[`data_processor/process.py`](../data_processor/process.py) holds the function the pipeline maps over every story. [tiktoken](https://github.com/openai/tiktoken) is OpenAI's fast BPE library and `"gpt2"` is GPT-2's 50,257-token vocabulary:

```python
enc = tiktoken.get_encoding("gpt2")
ids = enc.encode_ordinary(example['text'])  # encode_ordinary ignores any special tokens
ids.append(enc.eot_token)  # FIX: <|endoftext|> (50256) after every story, so the model learns where stories end
out = {'ids': ids, 'len': len(ids)}
return out
```

(This is the body of `processor_gpt2_tokenizer(example: dict) -> dict`, below its docstring.) Two tiktoken methods matter:

- `encode_ordinary(text)` treats all input as plain text. If a story contained the characters `<|endoftext|>`, they would become ordinary tokens, never id 50256.
- `encode(text, allowed_special=...)` recognises special tokens, but by default it raises an error when it meets one, as a safety check.

The repository uses `encode_ordinary` on the text and appends `enc.eot_token` itself. That gives exactly one 50256 per story, in exactly the right place, whatever the text contains. The fix is the one `ids.append(...)` line; before it, stories were joined with nothing between them. The same file has `processor_gemma3_tokenizer`, which uses Google's 262k-token Gemma 3 tokenizer through `transformers`; the pipeline does not use it (its ids would not fit the `uint16` files described below).

### `01_data_preparation.py` and `TinyStoriesPreparer`

[`01_data_preparation.py`](../01_data_preparation.py) is a thin entry point: `main()` calls `TinyStoriesPreparer().prepare()`. The work is in [`data_processor/preparer.py`](../data_processor/preparer.py), a frozen dataclass whose fields hold the settings (`dataset_name="roneneldan/TinyStories"`, `out_dir="data/processed_datasets"`, `processor=processor_gpt2_tokenizer`, `num_proc=8`, `total_batches=1024`, `splits=("train", "validation")`). `prepare` checks for the output **before** it downloads anything:

```python
if self.is_prepared():
    names = ", ".join(str(self.bin_path(s)) for s in self.splits)
    print(f"[data] {names} already exist; delete them to prepare the data again")
    return []
tokenized = self.tokenize(self.download())
return [self.write_split(split, dset) for split, dset in tokenized.items()]
```

- `is_prepared` is true only when the `.bin` file of every split exists. It looks at whether the files exist, not at what is in them.
- `download` calls Hugging Face's `load_dataset`, which downloads the dataset the first time (four training Parquet files and one validation file, about 1.0 GB in all, into `~/.cache/huggingface/`) and reads it from that cache afterwards.
- `tokenize` maps the processor over every story in 8 worker processes and replaces the `text` column with `ids` and `len`.
- `write_split` sums the lengths of one split, creates a file of exactly that many `uint16` values with `np.memmap(..., mode='w+')`, and fills it in 1,024 contiguous shards, so the whole dataset never has to sit in memory as one Python list.

### Why `uint16`

`np.uint16` holds 0 to 65,535 in 2 bytes. The largest GPT-2 id is 50,256, so every id fits, at half the size of `int32`. A file of raw numbers has no header: whoever reads it must know the dtype, and every reader in this repository opens it as `np.uint16`. The files are little-endian, like every Mac and every Linux machine this tutorial targets, so you can copy them between machines.

### `MemmapBatcher`: random windows

[`training/batching.py`](../training/batching.py) is a frozen dataclass with `block_size`, `batch_size`, `device`, `device_type` and `data_dir`. `get_batch(split)` reads `train.bin` for `"train"` and `validation.bin` for anything else:

```python
data = np.memmap(self.path(split), dtype=np.uint16, mode='r')
ix = torch.randint(len(data) - self.block_size, (self.batch_size,))
x = torch.stack([torch.from_numpy((data[i:i + self.block_size]).astype(np.int64)) for i in ix])
y = torch.stack([torch.from_numpy((data[i + 1:i + 1 + self.block_size]).astype(np.int64)) for i in ix])
if self.device_type == 'cuda':
    # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
    x, y = x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
else:
    x, y = x.to(self.device), y.to(self.device)
```

- **A memory map** (`np.memmap`) reads pages of the file only when they are touched, so a 948 MB file costs almost no memory. It is re-opened on every call, which the original code does to avoid a memory leak of long-lived memmaps; opening one is cheap.
- **Random windows.** `ix` holds `batch_size` random start positions anywhere in the file, from PyTorch's default generator, so `torch.manual_seed` (and the generator state saved for resume in Chapter 4) fixes the batches.
- **The shift.** `y` is `x` moved one position to the right: at position `t` the model sees `x[0..t]` and must predict `y[t]`, which is `x[t+1]`. One window of 512 tokens is 512 training examples at once.
- **`int64`**, because `nn.Embedding` and `cross_entropy` expect it.
- **Pinned memory on CUDA.** On an NVIDIA GPU the batch goes through page-locked host memory so the copy can overlap with computation; on `mps` and `cpu` it is a plain `.to(device)`.

## Run it

Every command runs from the repository root. Set the size preset and the device once:

```bash
SIZE=${SIZE:-small}                    # tiny | small | full, or your own preset folder
DEVICE=${DEVICE:-auto}                 # auto | cuda | mps | cpu
```

**Before you start.** Nothing to rebuild: this chapter makes the chain's first input. The data does not depend on `SIZE`; every preset trains on the same token files. The outputs below are from an Apple M4 Max.

### Prepare the data

```bash
.venv/bin/python 01_data_preparation.py
```

```text
[data] data/processed_datasets/train.bin, data/processed_datasets/validation.bin already exist; delete them to prepare the data again
```

That is what you see once the files exist: the check comes first, so nothing is downloaded. On a machine without them, the same command needs the network the first time: it downloads TinyStories (about 1.0 GB of Parquet files) into `~/.cache/huggingface/`, prints a `tokenizing the splits` progress bar per split (8 worker processes), then a `writing data/processed_datasets/train.bin` and a `writing data/processed_datasets/validation.bin` bar of 1,024 shards each, and leaves two files of 947,984,472 and 9,531,836 bytes. On an M4 Max with a fast connection the whole first run took 574 s (9.6 min), most of it the download; the files it wrote were byte-for-byte identical to the ones used throughout this tutorial. Hugging Face's `datasets` also keeps its own processed copy in `~/.cache/huggingface/datasets/` (several GB); you can delete that cache once the `.bin` files exist. The check only looks at whether the files exist, so if you have `.bin` files from before the end-of-text fix, or an interrupted run left a partial file, delete both (`rm data/processed_datasets/train.bin data/processed_datasets/validation.bin`) and run the command again. The statistics below tell you whether your files are right.

### GPT-2's tokenizer on a sentence

```bash
.venv/bin/python tutorial/code/data/tokenizer_demo.py
```

```text
13 tokens: [7454, 2402, 257, 640, 11, 612, 373, 257, 1310, 2576, 3706, 20037, 13]
['Once', ' upon', ' a', ' time', ',', ' there', ' was', ' a', ' little', ' girl', ' named', ' Lily', '.']
vocab: 50257 | eot_token: 50256 | max_token_value: 50256
encode_ordinary: [464, 886, 29847, 91, 437, 1659, 5239, 91, 29]
encode, special allowed: [464, 886, 13, 50256]
encode, default: ValueError: Encountered text corresponding to disallowed special token '<|endoftext|>'.
rare word: [' Tyrann', 'osaurus']
```

Common words are one token each, and the leading space belongs to the word (`' upon'`). `encode_ordinary` turns the literal text `<|endoftext|>` into nine ordinary tokens, while `encode` with `allowed_special` turns it into the single id 50256, and plain `encode` refuses.

### The repository's tokenizer function

```bash
.venv/bin/python tutorial/code/data/processor_demo.py
```

```text
{'ids': [13787, 550, 257, 2266, 2613, 13, 679, 373, 3772, 13, 50256], 'len': 11}
```

Ten text tokens and one 50256 at the end; `len` counts it.

### Bytes, your own BPE and GPT-2

First turn your `validation.bin` back into story text, then train an 8k BPE on the first 2M characters of it and look at all three tokenizers on the same sentence:

```bash
.venv/bin/python tutorial/code/data/export_stories.py
.venv/bin/python tutorial/code/data/bpe_demo.py
```

```text
[data] wrote runs/tutorial/tokenizers/validation_stories.txt: 21,990 stories, 19,476,188 characters
bytes: vocab 257, eot id 256, 59 ids for 58 characters
  first ids: [79, 110, 99, 101, 32, 117, 112, 111, 110, 32, 97, 32] ... last: [107, 46, 256]
  'café' -> [99, 97, 102, 195, 169] | decode of the first 4 bytes: 'caf�'
bpe: trained on 2,383 stories, vocab 7,932 (asked 8,192), eot id 0, saved to runs/tutorial/tokenizers/bpe_8192.json
  first merges: h + e, Ġ + t, Ġ + a, Ġ + s, Ġ + w, n + d, Ġt + he, e + d, Ġa + nd, Ġt + o, Ġ + b, i + n
  15 ids: ['Once', ' upon', ' a', ' time', ',', ' Lily', ' found', ' a', ' shiny', ' red', ' ball', ' in', ' the', ' park', '.']
  ' Tyrannosaurus' -> [' T', 'y', 'r', 'an', 'n', 'os', 'aur', 'us']
gpt2: vocab 50,257, eot id 50256, 15 ids: ['Once', ' upon', ' a', ' time', ',', ' Lily', ' found', ' a', ' shiny', ' red', ' ball', ' in', ' the', ' park', '.']
  ' Tyrannosaurus' -> [' Tyrann', 'osaurus']
```

Read it from the top. Bytes need one id per character (59 for 58 characters plus the end-of-text 256), and `é` takes two bytes, so cutting after four bytes leaves half a character. The BPE's first merges are exactly what English predicts: `h + e`, a space followed by `t`, then `Ġt + he` builds ` the`, and `Ġa + nd` builds ` and`. It asked for 8,192 tokens but stopped at 7,932: 2M characters of simple stories contain no more pairs that occur at least twice. On a TinyStories sentence your 7,932-token BPE and GPT-2's 50,257-token BPE produce the **same** 15 tokens; only a word that TinyStories never uses, such as Tyrannosaurus, shows the difference. Your BPE's end-of-text id is 0 because special tokens are added first; GPT-2 put it last.

Now measure compression on text none of the BPEs was trained on:

```bash
.venv/bin/python -m data_processor.tokenizer_compare --text_file runs/tutorial/tokenizers/validation_stories.txt
```

```text
[data] 2383 training documents, 583 held-out documents from runs/tutorial/tokenizers/validation_stories.txt
tokenizer        vocab      tokens   chars/token
bytes              257     493,606         0.998
bpe-1024         1,024     161,367         3.052
bpe-4096         4,096     125,315         3.930
bpe-8192         7,932     120,253         4.095
gpt2            50,257     121,480         4.054
```

**Table:** Characters per token on 500,000 held-out characters of TinyStories validation stories (BPEs trained on the 2,000,000 characters before them)

| Tokenizer | Vocabulary | Tokens | Characters per token |
|---|---|---|---|
| bytes | 257 | 493,606 | 0.998 |
| BPE 1k | 1,024 | 161,367 | 3.052 |
| BPE 4k | 4,096 | 125,315 | 3.930 |
| BPE 8k | 7,932 | 120,253 | 4.095 |
| GPT-2 | 50,257 | 121,480 | 4.054 |

Bytes give just under one character per token (a few characters, such as curly quotes, take more than one byte). The first thousand merges triple the compression; going from 4k to 8k adds only 4%. Your 7,932-token BPE encodes these stories in slightly **fewer** tokens than GPT-2's 50,257-token one, because every one of its merges was learned from TinyStories, while GPT-2 spends most of its vocabulary on words and fragments from web text that never appear in a children's story. The runs are deterministic: the same command gives the same table.

### What the vocabulary costs

The model has an input embedding (`tok_emb`) and a separate output head (`out_head`), each `vocab_size x emb_dim` numbers:

```bash
.venv/bin/python tutorial/code/data/vocab_cost.py
```

```text
preset     vocab  emb + head  all params   share
full      50,257       64.3M      164.7M     39%
full       8,192       10.5M      110.8M      9%
small     50,257       25.7M       30.3M     85%
small      8,192        4.2M        8.7M     48%
tiny      50,257        6.4M        6.5M     99%
tiny       8,192        1.0M        1.1M     94%
```

With GPT-2's vocabulary, 85% of the `small` model you pre-train in Chapter 4 is the two vocabulary tables; the six transformer layers and the final norm are only 4.5M parameters. An 8k BPE would shrink the model to 8.7M parameters at the same compression. The repository still uses GPT-2: the end-of-text id 50256, the prompt template of Chapters 8–12 and every checkpoint depend on it. Exercise 1 asks what a switch would take. The "270M" in the model's name is Google's count with Gemma's own 262k-token vocabulary; with GPT-2's it is 164.7M.

### The token files and story lengths

Every story ends with exactly one 50256, so the positions of 50256 mark the stories:

```bash
.venv/bin/python tutorial/code/data/bin_stats.py
```

```text
train      tokens  473,992,236 | bytes  947,984,472 | stories  2,119,719 | last token is EOT: True | max id 50256
           story length: mean 223.6, median 192, p90 356, p99 647, max 1270
           stories longer than 128: 95.5%
           stories longer than 512: 3.2%
validation tokens    4,765,918 | bytes    9,531,836 | stories     21,990 | last token is EOT: True | max id 50256
           story length: mean 216.7, median 190, p90 325, p99 627, max 1076
           stories longer than 128: 95.1%
           stories longer than 512: 2.7%
```

**Table:** The two token files and their stories (lengths in GPT-2 tokens, end-of-text included)

| Split | Tokens | Bytes | Stories | Mean | Median | 90th percentile | Longer than 128 | Longer than 512 |
|---|---|---|---|---|---|---|---|---|
| train | 473,992,236 | 947,984,472 | 2,119,719 | 223.6 | 192 | 356 | 95.5% | 3.2% |
| validation | 4,765,918 | 9,531,836 | 21,990 | 216.7 | 190 | 325 | 95.1% | 2.7% |

The story counts equal the dataset's row counts, so there is exactly one end-of-text per story; the file sizes are exactly 2 bytes per token. If your numbers differ, your files are from an older or interrupted preparation: delete them and prepare again.

### A story boundary, decoded

```bash
.venv/bin/python tutorial/code/data/story_boundary.py
```

```text
position of first end-of-text: 82
[3772, 13, 1119, 2826, 1978, 477, 1110, 290, 2627, 1266, 2460, 13, 50256, 7454, 2402, 257, 640, 11, 287, 257, 1263, 8222]
' happy. They played together all day and became best friends.<|endoftext|>Once upon a time, in a big forest'
```

### Drawing batches

A seeded 2 x 8 batch you can read, then real 8 x 512 batches on the device pre-training would use, timed:

```bash
.venv/bin/python tutorial/code/data/batch_demo.py --device "$DEVICE"
```

```text
x: [[607, 49890, 5022, 262, 9391, 290, 1234, 262], [3677, 465, 14958, 13, 50256, 7454, 2402, 257]]
y: [[49890, 5022, 262, 9391, 290, 1234, 262, 14746], [465, 14958, 13, 50256, 7454, 2402, 257, 640]]
y[:, :-1] == x[:, 1:]: True
  given ' her'                                   -> predict ' grandma'
  given ' her grandma'                           -> predict ' mix'
  given ' her grandma mix'                       -> predict ' the'
train batch: (8, 512) torch.int64 mps:0
get_batch 8 x 512 on mps: 4.50 ms per call
```

The second row crosses a story boundary: `13, 50256, 7454, 2402, 257` is ". <eot> Once upon a". The seeded tiny batch is the same on every machine. The timing varies with the machine and with what else uses the GPU (2 to 6 ms across runs on this Mac), against hundreds of milliseconds for one forward and backward pass (Chapter 4), so data loading is never the bottleneck.

## Experiments

**How often does a training window contain a story boundary?**

```bash
.venv/bin/python tutorial/code/data/window_boundaries.py --blocks 128 512
```

```text
block 128: 56.2% of random windows contain an end-of-text
block 512: 98.2% of random windows contain an end-of-text
```

**Why the context went from 128 to 512 tokens (fix 7).** Put the numbers together. With 128 tokens, 95.5% of stories are longer than the window: the model almost never saw a story's beginning together with its ending, and never trained on a position beyond 127. With 512 tokens, 96.8% of stories fit in one window, and almost every window contains a boundary. The alignment stages need long positions too: SFT trains on a prompt plus story of up to 384 tokens, and RLHF generates up to 256 more tokens after a prompt. To keep the compute the same, the full run's `batch_size` went from 32 to 8: 8 x 512 = 32 x 128 = 4,096 tokens per micro-batch.

**More text for the BPE.** Train on 15M characters instead of 2M and ask for larger vocabularies:

```bash
.venv/bin/python -m data_processor.tokenizer_compare --text_file runs/tutorial/tokenizers/validation_stories.txt --train_chars 15000000 --vocab_sizes 4096 8192 16384 32768
```

```text
[data] 17146 training documents, 420 held-out documents from runs/tutorial/tokenizers/validation_stories.txt
tokenizer        vocab      tokens   chars/token
bytes              257     494,553         1.000
bpe-4096         4,096     129,157         3.829
bpe-8192         8,192     124,696         3.966
bpe-16384       14,808     123,984         3.989
bpe-32768       14,808     123,984         3.989
gpt2            50,257     126,562         3.908
```

The held-out slice is a different 500,000 characters now (it starts after the 15M training characters), so compare rows within one table, not across tables. With more text the 8k BPE gets its full 8,192 tokens and still beats GPT-2 (3.966 against 3.908 characters per token). Asking for 16k or 32k stops at 14,808: that is every pair occurring at least twice in 15M characters of TinyStories, and those last 6,600 merges add less than 1% compression.

**Odd stories.** The shortest story in `train.bin` is 1 token: 230 rows of TinyStories have empty text, so they appear as a lone 50256. They are harmless, a few hundred extra end-of-text tokens among 474 million.

## Exercises

1. Suppose you switch the pipeline to your 8k BPE. What would you change in `data_processor/`, in `config/sizes/<size>/model_config.json`, and in the later stages? Could you keep `uint16`?
2. Gemma's own tokenizer has 262,144 tokens. Could its ids be stored in `uint16`? What would change in `data_processor/preparer.py` and `training/batching.py`, and what would happen to the file sizes?
3. The full pre-training run is 150,000 micro-batches of 8 x 512 tokens. How many passes over `train.bin` is that? And the `small` preset's 5,000 micro-batches?
4. How many validation stories are longer than 640 tokens (the longest sequences of the alignment stages)?
5. In `MemmapBatcher.get_batch`, why is the upper bound of `torch.randint` `len(data) - block_size` and not `len(data)`?

<details><summary>Answer</summary>

1. Write a processor like `processor_gpt2_tokenizer` that calls `BPETokenizer.load(...).encode(text)` and appends its `eot_token` (0 for the tokenizer trained here), pass it as `TinyStoriesPreparer(processor=..., out_dir=...)` into a new data folder, and set `"vocab_size": 7932` in the model config. The later stages hard-code GPT-2 (tiktoken in the SFT data, end-of-text 50256 as stop and padding id, `sample.py`), so they would all need the new tokenizer too (`alignment/data/`, the trainers, `analysis/generation.py`). `uint16` still works: 7,932 is far below 65,535.
2. No: `uint16` stops at 65,535. Both the writer (`np.uint16` in `TinyStoriesPreparer.write_split`) and the reader (`np.memmap(..., dtype=np.uint16)` in `MemmapBatcher.get_batch`) would need `np.uint32`, and the files would double, to 4 bytes per token.
3. 150,000 x 8 x 512 = 614,400,000 tokens, and 614,400,000 / 473,992,236 ≈ 1.30 passes, on random windows rather than in order. `small`: 5,000 x 4,096 = 20,480,000 tokens, 4.3% of one pass (Chapter 4's `presets.py` prints both).
4. 188 stories, 0.85%. One way to count them:

```bash
.venv/bin/python - <<'EOF'
import numpy as np
data = np.memmap("data/processed_datasets/validation.bin", dtype=np.uint16, mode="r")
ends = np.flatnonzero(data == 50256)
lengths = np.diff(np.concatenate(([-1], ends)))
print("validation stories longer than 640 tokens:", int((lengths > 640).sum()), f"({(lengths > 640).mean():.2%})")
EOF
```

```text
validation stories longer than 640 tokens: 188 (0.85%)
```

5. `y` reads one token beyond the end of `x`: `data[i+1 : i+1+block_size]`. With starts below `len(data) - block_size`, the largest index `y` touches is `len(data) - 1`, the last token, so every row of `y` is full length.

</details>

## Troubleshooting

- **`[tutorial] data/processed_datasets/train.bin does not exist yet`** from a tutorial script: run `.venv/bin/python 01_data_preparation.py` first.
- **`01_data_preparation.py` hangs or fails at the download.** It needs the network the first time (`huggingface.co`). Behind a proxy, set `HTTPS_PROXY`; with no network at all, copy both `.bin` files from another machine (they are portable) instead.
- **The statistics show 0 stories, or a story count that is not 2,119,719.** Your files predate the end-of-text fix or were cut short. Delete both files and prepare again; the skip check never looks inside them.
- **`BPE training needs the tokenizers package`.** Install the requirements again (`uv pip install -r requirements.txt`); `tokenizers` comes with `transformers`.
- **The BPE vocabulary is smaller than you asked for.** Not a bug: the training text ran out of pairs that occur at least twice. Give it more text (`--train_chars`).

## On your hardware

- **Mac (Apple GPU).** The statistics scripts finish in under a second, the tokenizer comparison takes about 2 s on 2M training characters and about 4 s on 15M (BPE training uses every CPU core). `MemmapBatcher` takes the plain `.to("mps")` path. Measured here: 2 to 6 ms per 8 x 512 batch, depending on what else used the GPU.
- **Linux, NVIDIA DGX GB10.** Either run `01_data_preparation.py` there (it tokenizes with 8 worker processes), or copy `train.bin` and `validation.bin` from another machine into `data/processed_datasets/`: they are raw little-endian `uint16` arrays and need no conversion. Check them with `bin_stats.py`: you should see 473,992,236 training tokens and 2,119,719 stories. On CUDA, `get_batch` takes the pinned-memory path with non-blocking copies.
- **Linux, NVIDIA RTX 4090.** The same as the DGX. The token files are 0.95 GB on disk and are memory-mapped, so they need no GPU memory and almost no RAM.

## Recap

- A tokenizer trades characters per token against vocabulary size; bytes give about 1 character per token, BPE builds longer tokens by merging the most frequent pairs.
- On TinyStories, a BPE you train yourself with 7,932 tokens compresses as well as GPT-2's 50,257 (4.10 against 4.05 characters per token), and with GPT-2's vocabulary 85% of the `small` model is the embedding table and the output head.
- The pipeline keeps GPT-2's tiktoken; `processor_gpt2_tokenizer` uses `encode_ordinary` and appends id 50256 itself, exactly once per story (2,119,719 in train, 21,990 in validation).
- `01_data_preparation.py` (`TinyStoriesPreparer`) skips everything, the download included, when both `.bin` files exist; otherwise it downloads about 1 GB once, tokenizes and writes raw `uint16` files (2 bytes per token, 474M training tokens).
- Stories average 224 tokens (median 192, 90th percentile 356), so 512-token windows hold almost every story whole, and 98% of them contain a boundary.
- `MemmapBatcher.get_batch` memory-maps the file, cuts seeded random windows, shifts them by one for the targets and pins memory on CUDA.

Next: [Chapter 4 — Pre-training your model](04-pre-training.md).

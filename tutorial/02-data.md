# Chapter 2 — Preparing TinyStories

> You will turn two million stories into two flat files of token ids, see exactly where one story ends and the next begins, and learn how training batches are cut from those files.

**Time:** ~30 min reading, ~5 min running.  **Prerequisite:** [Chapter 1 — The Gemma 3 architecture](01-architecture.md).

## Why this matters

A language model only ever sees integers. Everything it can learn about stories, including where a story starts and stops, has to be present in the sequence of ids you give it. Your original data step dropped the boundary between stories, so the model never saw one (fix 3 in [FIXES.md](../FIXES.md)). The statistics you compute in this chapter are also the reason pre-training now uses a context of 512 tokens instead of 128 (fix 7).

## The idea

Data preparation has three steps:

1. **Download** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) from Hugging Face: 2,119,719 training stories and 21,990 validation stories, each a short text in simple English.
2. **Tokenise** every story with the GPT-2 byte-pair encoding (BPE) tokenizer, then append the end-of-text token, id 50256.
3. **Concatenate** all ids of a split into one long array and write it to disk as raw 16-bit integers: `train.bin` and `validation.bin`.

During training, a batch is a handful of random windows cut from that long array. The target for each position is simply the next id:

```
validation.bin:  ... happy  .  They played ... friends  .  <eot>  Once  upon  a  time  ...
window x:            [happy  .  They played ... friends  .  <eot>  Once  upon]
window y:                   [.  They played ... friends  .  <eot>  Once  upon  a]
```

Windows ignore story boundaries. Because every story ends with `<|endoftext|>`, the model can learn that the text after it is a new story and that nothing before it matters.

## Code tour

### 01_data_preparation.py and TinyStoriesPreparer

[`01_data_preparation.py`](../01_data_preparation.py) is a thin entry point: `main()` calls `TinyStoriesPreparer().prepare()`. The work is in [`data_processor/preparer.py`](../data_processor/preparer.py), in a frozen dataclass whose fields hold the settings: `dataset_name="roneneldan/TinyStories"`, `out_dir="data/processed_datasets"`, `processor=processor_gpt2_tokenizer`, `num_proc=8`, `total_batches=1024` and `splits=("train", "validation")`. `prepare` checks for the output first and only then downloads, tokenises and writes:

```python
if self.is_prepared():
    names = ", ".join(str(self.bin_path(s)) for s in self.splits)
    print(f"[data] {names} already exist; delete them to prepare the data again")
    return []
tokenized = self.tokenize(self.download())
return [self.write_split(split, dset) for split, dset in tokenized.items()]
```

`is_prepared` is true only when the `.bin` file of every split exists. `download` calls Hugging Face's `load_dataset`, which caches the dataset after the first download. `tokenize` runs the processor over every story in 8 worker processes and replaces the `text` column with `ids` and `len`:

```python
return dataset.map(
    self.processor,
    remove_columns=['text'],
    desc="tokenizing the splits",
    num_proc=self.num_proc,
)
```

`write_split` then sums the lengths of one split, creates a file of exactly that many `uint16` values with `np.memmap(..., mode='w+')`, and fills it in 1,024 contiguous shards, so the whole dataset never has to sit in memory as one Python list:

```python
arr_len = np.sum(dset['len'], dtype=np.uint64)
filename = self.bin_path(split)
filename.parent.mkdir(parents=True, exist_ok=True)
dtype = np.uint16  # (can do since enc.max_token_value == 50256 is < 2**16)
arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
```

The split names come from the dataset, so the files are `train.bin` and `validation.bin`.

### The tokenizer function

[`data_processor/process.py`](../data_processor/process.py) has two tokenizer functions. `processor_gemma3_tokenizer` uses Google's Gemma 3 tokenizer through `transformers` and is not used by the pipeline. `processor_gpt2_tokenizer` is the one `01` uses:

```python
enc = tiktoken.get_encoding("gpt2")
ids = enc.encode_ordinary(example['text'])  # encode_ordinary ignores any special tokens
ids.append(enc.eot_token)  # FIX: <|endoftext|> (50256) after every story, so the model learns where stories end
out = {'ids': ids, 'len': len(ids)}
return out
```

(This is the body of `processor_gpt2_tokenizer(example: dict) -> dict`, below its docstring.)

[tiktoken](https://github.com/openai/tiktoken) is OpenAI's fast BPE implementation, and `"gpt2"` is the 50,257-token vocabulary of GPT-2. Two methods matter:

- `encode_ordinary(text)` treats the whole input as plain text. If a story happened to contain the characters `<|endoftext|>`, they would become ordinary tokens, never id 50256.
- `encode(text, allowed_special=...)` recognises special tokens such as `<|endoftext|>`, but by default it raises an error when it meets one, as a safety check.

The repo uses `encode_ordinary` on the text and then appends `enc.eot_token` itself. That gives exactly one 50256 per story, in exactly the right place, whatever the text contains. The one-line fix is the `ids.append(...)`; before it, stories were joined with nothing between them.

`processor_gemma3_tokenizer` imports `transformers` only when it is called, so the GPT-2 pipeline does not need `transformers`; `01` does need `datasets` for the download.

### Why uint16

`np.uint16` holds 0 to 65,535 in 2 bytes. The largest GPT-2 id is 50,256, so every id fits, at half the size of `int32`. `train.bin` is 947,984,472 bytes: exactly 2 bytes for each of its 473,992,236 tokens. A file of raw numbers has no header, so whoever reads it must know the dtype; every reader in this repo opens it as `np.uint16`.

### training/batching.py

[`training/batching.py`](../training/batching.py) (`MemmapBatcher`) builds training batches. It is a frozen dataclass with `block_size`, `batch_size`, `device` (default `"cpu"`), `device_type` (default `"cpu"`) and `data_dir` (default `"data/processed_datasets"`). `path(split)` maps `"train"` to `train.bin` and any other name to `validation.bin`. `get_batch(split)` does the work:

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

- **The memmap is re-opened on every call.** A memmap reads pages of the file only when you touch them. The comment in the file explains that re-creating it each time avoids a memory leak from a long-lived memmap; opening one is cheap.
- **Random windows.** `ix` holds `batch_size` random start positions anywhere in the file, so each batch mixes pieces of different stories, usually starting mid-story. They come from PyTorch's default random generator, so `torch.manual_seed` (and the generator state saved for resume, Chapter 3) fixes the batches.
- **The shift.** `y` is `x` moved one position to the right. At position `t`, the model sees `x[0..t]` and must predict `y[t]`, which is `x[t+1]`. One window of 512 tokens gives 512 training examples at once.
- **int64.** Ids are converted from `uint16` to `int64`, the type `nn.Embedding` and `cross_entropy` expect.
- **Pinned memory on CUDA.** On an NVIDIA GPU, `x.pin_memory().to(device, non_blocking=True)` places the batch in page-locked host memory so the copy to the GPU can overlap with computation. On `mps` and `cpu` it is a plain `.to(device)`.

Any split name other than `'train'` reads the validation file; the training code passes `"val"`. `PreTrainer` (Chapter 3) holds one `MemmapBatcher`, and `LossEstimator` in [`training/loss.py`](../training/loss.py) uses it to average the loss over random batches of each split.

## Run it

**The preparation command.** The `.bin` files already exist on this Mac, so running it only reports that and stops, without touching the network:

```bash
.venv/bin/python 01_data_preparation.py
```

```
[data] data/processed_datasets/train.bin, data/processed_datasets/validation.bin already exist; delete them to prepare the data again
```

On a machine without the files, the same command downloads TinyStories into the Hugging Face cache (`~/.cache/huggingface`), tokenises it and writes both files, with progress bars for the tokenising and for each file. The check looks only at whether the files exist, not at what is in them. So if you have `.bin` files from before the end-of-text fix, or an interrupted run left a partial file, delete both first: `rm data/processed_datasets/train.bin data/processed_datasets/validation.bin`.

**Look at the raw dataset** (from the local cache; `HF_DATASETS_OFFLINE=1` tells `datasets` not to contact the Hub):

```bash
HF_DATASETS_OFFLINE=1 .venv/bin/python - <<'EOF'
from datasets import load_dataset
ds = load_dataset("roneneldan/TinyStories")
print(ds)
print(repr(ds["validation"][0]["text"][:200]))
EOF
```

```
...
DatasetDict({
    train: Dataset({
        features: ['text'],
        num_rows: 2119719
    })
    validation: Dataset({
        features: ['text'],
        num_rows: 21990
    })
})
'Spot. Spot saw the shiny car and said, "Wow, Kitty, your car is so bright and clean!" Kitty smiled and replied, "Thank you, Spot. I polish it every day."\n\nAfter playing with the car, Kitty and Spot fe'
```

**Tokenise a sentence.**

```bash
.venv/bin/python - <<'EOF'
import tiktoken
enc = tiktoken.get_encoding("gpt2")
text = "Once upon a time, there was a little girl named Lily."
ids = enc.encode_ordinary(text)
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
EOF
```

```
13 tokens: [7454, 2402, 257, 640, 11, 612, 373, 257, 1310, 2576, 3706, 20037, 13]
['Once', ' upon', ' a', ' time', ',', ' there', ' was', ' a', ' little', ' girl', ' named', ' Lily', '.']
vocab: 50257 | eot_token: 50256 | max_token_value: 50256
encode_ordinary: [464, 886, 29847, 91, 437, 1659, 5239, 91, 29]
encode, special allowed: [464, 886, 13, 50256]
encode, default: ValueError: Encountered text corresponding to disallowed special token '<|endoftext|>'.
rare word: [' Tyrann', 'osaurus']
```

Common words are one token each, and the leading space belongs to the word (`' upon'`). A rare word splits into pieces. `encode_ordinary` turns the literal text `<|endoftext|>` into nine ordinary tokens (`.<`, `|`, `end`, `of`, `text`, ...), while `encode` with `allowed_special` turns it into the single id 50256.

**Call the repo's tokenizer function** on a two-sentence story:

```bash
.venv/bin/python - <<'EOF'
from data_processor import processor_gpt2_tokenizer
out = processor_gpt2_tokenizer({"text": "Tom had a red ball. He was happy."})
print(out)
EOF
```

```
{'ids': [13787, 550, 257, 2266, 2613, 13, 679, 373, 3772, 13, 50256], 'len': 11}
```

Ten text tokens and one 50256 at the end; `len` counts it.

**Count tokens and stories in the bins, and measure story lengths.** Every story ends with exactly one 50256, so the positions of 50256 mark the stories:

```bash
.venv/bin/python - <<'EOF'
import numpy as np
EOT = 50256
for split in ("train", "validation"):
    data = np.memmap(f"data/processed_datasets/{split}.bin", dtype=np.uint16, mode="r")
    ends = np.flatnonzero(data == EOT)
    lengths = np.diff(np.concatenate(([-1], ends)))      # tokens per story, including its end-of-text
    print(f"{split:10s} tokens {len(data):>12,d} | bytes {data.nbytes:>12,d} | stories {len(ends):>10,d} "
          f"| last token is EOT: {data[-1] == EOT} | max id {data.max()}")
    print(f"{'':10s} story length: mean {lengths.mean():.1f}, median {np.median(lengths):.0f}, "
          f"p90 {np.percentile(lengths, 90):.0f}, p99 {np.percentile(lengths, 99):.0f}, max {lengths.max()}")
    for limit in (128, 512):
        print(f"{'':10s} stories longer than {limit}: {100 * (lengths > limit).mean():.1f}%")
EOF
```

```
train      tokens  473,992,236 | bytes  947,984,472 | stories  2,119,719 | last token is EOT: True | max id 50256
           story length: mean 223.6, median 192, p90 356, p99 647, max 1270
           stories longer than 128: 95.5%
           stories longer than 512: 3.2%
validation tokens    4,765,918 | bytes    9,531,836 | stories     21,990 | last token is EOT: True | max id 50256
           story length: mean 216.7, median 190, p90 325, p99 627, max 1076
           stories longer than 128: 95.1%
           stories longer than 512: 2.7%
```

The story counts equal the dataset's row counts (2,119,719 and 21,990), so there is exactly one end-of-text per story. A story, including its end-of-text, averages 224 tokens; the median is 192, and 90% are 356 tokens or shorter.

**See a boundary.** Decode the tokens around the first end-of-text in `validation.bin`:

```bash
.venv/bin/python - <<'EOF'
import numpy as np, tiktoken
enc = tiktoken.get_encoding("gpt2")
data = np.memmap("data/processed_datasets/validation.bin", dtype=np.uint16, mode="r")
first_end = int(np.flatnonzero(data == 50256)[0])
window = data[first_end - 12 : first_end + 10].tolist()
print("position of first end-of-text:", first_end)
print(window)
print(repr(enc.decode(window)))
EOF
```

```
position of first end-of-text: 82
[3772, 13, 1119, 2826, 1978, 477, 1110, 290, 2627, 1266, 2460, 13, 50256, 7454, 2402, 257, 640, 11, 287, 257, 1263, 8222]
' happy. They played together all day and became best friends.<|endoftext|>Once upon a time, in a big forest'
```

**Draw a batch.** First a tiny one you can read, then a real 8 x 512 batch on the GPU:

```bash
.venv/bin/python - <<'EOF'
import time, torch, tiktoken
from training import MemmapBatcher
enc = tiktoken.get_encoding("gpt2")

torch.manual_seed(0)
x, y = MemmapBatcher(block_size=8, batch_size=2).get_batch("val")      # device "cpu" by default
print("x:", x.tolist())
print("y:", y.tolist())
print("y[:, :-1] == x[:, 1:]:", torch.equal(y[:, :-1], x[:, 1:]))
for t in range(3):
    print(f"  given {enc.decode(x[0, :t+1].tolist())!r:40s} -> predict {enc.decode([y[0, t].item()])!r}")

batcher = MemmapBatcher(block_size=512, batch_size=8, device="mps", device_type="mps")
x, y = batcher.get_batch("train")
print("train batch:", tuple(x.shape), x.dtype, x.device)
start = time.perf_counter()
for _ in range(100):
    x, y = batcher.get_batch("train")
torch.mps.synchronize()
print(f"get_batch 8 x 512 on mps: {(time.perf_counter() - start) * 10:.2f} ms per call")
EOF
```

```
x: [[607, 49890, 5022, 262, 9391, 290, 1234, 262], [3677, 465, 14958, 13, 50256, 7454, 2402, 257]]
y: [[49890, 5022, 262, 9391, 290, 1234, 262, 14746], [465, 14958, 13, 50256, 7454, 2402, 257, 640]]
y[:, :-1] == x[:, 1:]: True
  given ' her'                                   -> predict ' grandma'
  given ' her grandma'                           -> predict ' mix'
  given ' her grandma mix'                       -> predict ' the'
train batch: (8, 512) torch.int64 mps:0
get_batch 8 x 512 on mps: 2.16 ms per call
```

The second row crosses a story boundary: `... 13, 50256, 7454, 2402, 257` is ". <eot> Once upon a". A batch takes a few milliseconds (between about 2 and 6 ms across runs here, depending on what else uses the GPU), against about 1,000 ms for the forward and backward pass of one micro-batch on this Mac (Chapter 3), so data loading is never the bottleneck.

## Experiments

**How often does a training window contain a story boundary?**

```bash
.venv/bin/python - <<'EOF'
import numpy as np
data = np.memmap("data/processed_datasets/train.bin", dtype=np.uint16, mode="r")
rng = np.random.default_rng(0)
for block in (128, 512):
    starts = rng.integers(0, len(data) - block, 10_000)
    has_eot = np.mean([(data[s:s + block] == 50256).any() for s in starts])
    print(f"block {block}: {100 * has_eot:.1f}% of random windows contain an end-of-text")
EOF
```

```
block 128: 56.2% of random windows contain an end-of-text
block 512: 98.2% of random windows contain an end-of-text
```

**Why block_size went from 128 to 512 (fix 7).** Put the numbers together:

- With 128 tokens, 95.5% of stories are longer than the window. The model almost never saw a story's beginning together with its ending, and never trained on a position beyond 127.
- With 512 tokens, 96.8% of stories fit in one window, and almost every window contains at least one boundary, so the model regularly sees a story end and a new one begin.
- The alignment stages need long positions too: SFT trains on a prompt plus story of up to 384 tokens, and RLHF generates up to 256 more tokens after a prompt, about 640 positions in all (FIXES.md section 7). A model pre-trained only on positions 0–127 would meet positions it had never trained on.

To keep the compute the same, `batch_size` went from 32 to 8: 8 x 512 = 32 x 128 = 4,096 tokens per micro-batch, and 131,072 per optimizer update with 32 accumulation steps.

**Odd stories.** The minimum story length in `train.bin` is 1: 230 rows of TinyStories have empty text, so they appear as a lone 50256. They are harmless, a few hundred extra end-of-text tokens among 474 million.

## Exercises

1. Gemma's own tokenizer has 262,144 tokens. Could its ids be stored in `uint16`? What would you change in `data_processor/preparer.py` and `training/batching.py`, and what would happen to the file size?
2. Pre-training runs 150,000 micro-batches of 8 x 512 tokens. How many passes over `train.bin` is that?
3. How many validation stories are longer than 640 tokens (the longest sequences in the alignment stages)? Adapt the statistics script.
4. In `MemmapBatcher.get_batch`, why is the upper bound of `torch.randint` `len(data) - block_size` and not `len(data)`?

<details><summary>Answer</summary>

1. No: `uint16` stops at 65,535. Both files would need `np.uint32` (the `dtype` in `TinyStoriesPreparer.write_split` and the `np.memmap` call in `MemmapBatcher.get_batch`), and the files would double in size, to 4 bytes per token.
2. 150,000 x 8 x 512 = 614,400,000 tokens, and 614,400,000 / 473,992,236 ≈ 1.3 passes (epochs), on random windows rather than in order.
3. 188 stories, 0.85%:

```bash
.venv/bin/python - <<'EOF'
import numpy as np
data = np.memmap("data/processed_datasets/validation.bin", dtype=np.uint16, mode="r")
ends = np.flatnonzero(data == 50256)
lengths = np.diff(np.concatenate(([-1], ends)))
print("validation stories longer than 640 tokens:", int((lengths > 640).sum()), f"({100 * (lengths > 640).mean():.2f}%)")
EOF
```

```
validation stories longer than 640 tokens: 188 (0.85%)
```

4. `y` reads one token beyond the end of `x`: `data[i+1 : i+1+block_size]`. With starts below `len(data) - block_size`, the largest index `y` touches is `len(data) - 1`, the last token, so every `y` row is full length.

</details>

## On this Mac / on the DGX

**This Mac.** The `.bin` files (about 0.95 GB in total) are already in `data/processed_datasets/`, and the statistics script above finished in under a second here. `MemmapBatcher.get_batch` on `mps` uses the plain `.to(device)` path.

**The DGX.** You have two options. Copy `train.bin` and `validation.bin` from the Mac into `data/processed_datasets/` on the DGX; they are raw little-endian `uint16` arrays, and both machines are little-endian, so they are portable. Or run `01_data_preparation.py` there; with no `.bin` files present it downloads TinyStories into the Hugging Face cache and tokenises with 8 processes. Either way, check the result with the statistics script: you should see 473,992,236 training tokens and 2,119,719 end-of-text tokens. On CUDA, `MemmapBatcher.get_batch` takes the pinned-memory path with `non_blocking=True` copies.

## Recap

- `01_data_preparation.py` calls `TinyStoriesPreparer().prepare()`, which downloads TinyStories, tokenises each story with GPT-2 BPE and writes `train.bin` and `validation.bin`; if both files exist it prints a skip message and downloads nothing.
- `encode_ordinary` treats all text as plain text; the repo appends id 50256 itself, exactly once per story (2,119,719 in train, 21,990 in validation).
- Ids are stored as raw `uint16` (max id 50,256 fits in 0–65,535): 2 bytes per token, 474M training tokens in 948 MB.
- `MemmapBatcher.get_batch` re-opens the memmap each call, cuts random windows, shifts them by one for the targets, and pins memory on CUDA.
- Stories average 224 tokens (median 192, 90th percentile 356), so 512-token windows hold almost every whole story; 128-token windows held almost none.
- Pre-training covers about 1.3 passes over the training tokens.

Next: [Chapter 3 — Pre-training](03-pre-training.md).

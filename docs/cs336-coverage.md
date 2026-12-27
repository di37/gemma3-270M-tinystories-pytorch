# Stanford CS336 coverage map

This map tracks how this repository and its tutorial relate to Stanford CS336, *Language Modeling from Scratch*, **Spring 2026** offering (https://cs336.stanford.edu/, lectures Monday/Wednesday from 30 March to 3 June 2026). It is updated as each lecture is checked in detail. Material taken from the course is credited to it, citing the papers it cites.

**Status:** ✅ covered · 🟡 partly covered · ❌ not covered · — not applicable.

**Purpose: a before/after record, not a to-do list.** The statuses below are the baseline: the repository as it stood on 2026-12-27, before the CS336 lectures were studied. Nothing is added in advance. A topic is added to the code and tutorial only after its lecture has been learned, and then its row changes, with the date, in the change log, so the repository before and after the course can be compared. The "Not yet covered" notes describe gaps; they are not a plan.

**How to read it:** the first pass (2026-12-27) was made from the official Spring 2026 schedule's lecture titles and assignment descriptions only, not from the lecture contents. Each row is refined when its lecture is reviewed; the table's last column says which rows have been checked against the lecture itself.

## Lectures

**Table:** CS336 Spring 2026 lectures and where this repository covers them

| # | Lecture (official Spring 2026 title) | Status | Checked against the lecture |
|---|---|---|---|
| 1 | Overview, tokenization | 🟡 | no |
| 2 | PyTorch (einops), resource accounting (FLOPs, memory, arithmetic intensity) | 🟡 | no |
| 3 | Architectures, hyperparameters | 🟡 | no |
| 4 | Attention alternatives and mixture of experts | 🟡 | no |
| 5 | GPUs, TPUs | ❌ | no |
| 6 | Kernels, Triton | ❌ | no |
| 7 | Parallelism | ❌ | no |
| 8 | Parallelism | ❌ | no |
| 9 | Scaling laws | ❌ | no |
| 10 | Inference | 🟡 | no |
| 11 | Scaling laws | ❌ | no |
| 12 | Evaluation | 🟡 | no |
| 13 | Data (sources, datasets) | 🟡 | no |
| 14 | Data (filtering, deduplication, mixing, synthetic data) | 🟡 | no |
| 15 | Mid/post-training (SFT/RLHF) | ✅ | no |
| 16 | Post-training - RLVR | 🟡 | no |
| 17 | Alignment - multimodality | ❌ | no |
| 18 | Guest lecture: Daniel Selsam | — | — |
| 19 | Guest lecture: Dan Fu | — | — |

**Lecture details** (where each topic is covered, and what is not yet):

- **1. Overview, tokenization.** Covered: Chapter 3: bytes vs BPE, `data_processor/` (`ByteTokenizer`, `BPETrainer` via Hugging Face `tokenizers`, `tokenizer_compare`), GPT-2 tiktoken, end-of-text. Not yet covered: Implementing the BPE training algorithm by hand (merges, pre-tokenisation) instead of with a library.
- **2. PyTorch (einops), resource accounting (FLOPs, memory, arithmetic intensity).** Covered: Chapter 4: memory per parameter for each precision mode (16 / 16 / 8 bytes) and mixed precision with `"precision": "bf16_master"` (the CS336 recipe, Micikevicius et al. 2017); Chapter 6: KV-cache memory arithmetic; parameter counts in Chapters 1, 2, 7. Not yet covered: einops (not used in the repo), FLOPs accounting (e.g. 6·N·D, MFU), arithmetic intensity.
- **3. Architectures, hyperparameters.** Covered: Chapter 1 (attention, multi-head, FFN, LayerNorm vs RMSNorm from first principles); Chapter 2 (Gemma 3: RMSNorm with sandwich norms, RoPE with two bases, multi-query attention, QK-norm, GeGLU, sliding window, embedding scaling); size presets in Chapter 4. Not yet covered: A systematic tour of hyperparameter choices across model families (FFN ratio, head dimension, vocabulary size, weight decay, dropout).
- **4. Attention alternatives and mixture of experts.** Covered: Mixture of experts: Chapter 7 (`moe/`: top-k router, load-balancing and z-loss, hybrid dense + MoE model, total vs active parameters). Attention variants: multi-query attention and local (sliding-window) vs global layers (Chapters 1, 2, 6). Not yet covered: Other attention alternatives beyond those variants; MoE capacity factors and token dropping.
- **5. GPUs, TPUs.** Covered: Only hardware notes (Mac GPU, DGX GB10, RTX 4090). Not yet covered: GPU and TPU architecture, memory hierarchy, roofline analysis.
- **6. Kernels, Triton.** Covered: nothing yet (attention is written out by hand in PyTorch). Not yet covered: Triton kernels, FlashAttention-style fused attention.
- **7. Parallelism.** Covered: nothing yet (single-GPU training). Not yet covered: Depends on lecture content (e.g. data parallelism, sharding).
- **8. Parallelism.** Covered: nothing yet. Not yet covered: Depends on lecture content (e.g. tensor and pipeline parallelism).
- **9. Scaling laws.** Covered: nothing yet (the tiny / small / full presets could host an experiment). Not yet covered: Fitting scaling laws, compute-optimal model size.
- **10. Inference.** Covered: Chapter 5: sampling (temperature, top-k, top-p); Chapter 6: KV cache, rolling buffer, attention sinks, multi-query memory savings. Not yet covered: Depends on lecture content (e.g. speculative decoding, quantisation, batching).
- **11. Scaling laws.** Covered: nothing yet. Not yet covered: Depends on lecture content.
- **12. Evaluation.** Covered: Chapter 12: reward-model score, word coverage, end-of-text rate, distinct-n, perplexity (`evaluate_checkpoint.py`); Chapter 8: exact match and token F1. Not yet covered: Standard benchmarks and evaluation methodology.
- **13. Data (sources, datasets).** Covered: Chapters 3 and 8: TinyStories and TinyStoriesInstruct. Not yet covered: Survey of pre-training data sources and datasets.
- **14. Data (filtering, deduplication, mixing, synthetic data).** Covered: TinyStories is itself synthetic data (generated stories), used throughout. Not yet covered: Filtering, deduplication, data mixing.
- **15. Mid/post-training (SFT/RLHF).** Covered: Chapter 8 (SFT with response-only loss, curriculum), Chapter 9 (reward model, Bradley–Terry and margin losses), Chapter 10 (PPO with KL, GAE, clipped losses). Not yet covered: Mid-training; DPO.
- **16. Post-training - RLVR.** Covered: Chapter 11: GRPO (group-relative advantages, k3 KL); Chapter 12's word-coverage check is a verifiable signal, used only for evaluation. Not yet covered: RL from verifiable rewards (rewards computed by a checker, not a learned reward model).
- **17. Alignment - multimodality.** Covered: nothing yet (text only). Not yet covered: Multimodal models.

## Assignments

**Table:** CS336 Spring 2026 assignments and how this repository relates to them

| # | Assignment | Status |
|---|---|---|
| 1 | Basics | 🟡 |
| 2 | Systems | ❌ |
| 3 | Scaling | ❌ |
| 4 | Data | ❌ |
| 5 | Alignment and reasoning RL | 🟡 |

**Assignment details:**

- **1. Basics: tokenizer, model architecture, optimizer, training a minimal LM.** Covered: Model and training loop (Chapters 1, 2, 4), tokenizers (Chapter 3). Not yet covered: Writing the BPE trainer and the AdamW optimizer from scratch (the repo uses library versions).
- **2. Systems: profiling and benchmarking, FlashAttention2 in Triton, memory-efficient distributed training.** Covered: Speed and memory measurements in Chapters 4 and 6. Not yet covered: Profiling tools, Triton FlashAttention2, distributed training.
- **3. Scaling: transformer components, fitting a scaling law.** Covered: nothing yet. Not yet covered: Scaling-law fitting.
- **4. Data: Common Crawl to pre-training data, filtering, deduplication.** Covered: nothing yet. Not yet covered: All.
- **5. Alignment and reasoning RL: SFT and RL for math reasoning; optional Part 2: DPO.** Covered: SFT (Chapter 8), RL with PPO and GRPO (Chapters 10–11) on stories with a learned reward model. Not yet covered: Verifiable rewards on math problems, DPO.

## Change log

Baseline: 2026-12-27 (before the course). One exception predates the baseline: the bf16 master-weight mixed-precision mode (`"precision": "bf16_master"`), added on 2026-12-27 from a CS336 slide (lecture 2 material), already counted in the baseline.

- 2026-12-27: switched the map to the Spring 2026 offering, as the user follows it (new and renamed lectures: 2 adds einops, FLOPs, memory and arithmetic intensity; 4 "Attention alternatives and mixture of experts"; 5 "GPUs, TPUs"; 13–14 data sub-topics; 15 "Mid/post-training (SFT/RLHF)"; 16 "Post-training - RLVR"; 17 "Alignment - multimodality"; guest lectures by Daniel Selsam and Dan Fu).
- 2026-12-27: first pass from the official schedule (titles and assignment descriptions). Added the CS336 mixed-precision recipe (`"precision": "bf16_master"`), credited to the course.

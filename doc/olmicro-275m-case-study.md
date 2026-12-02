# Case Study: Olmicro 275M (Ai2) — a fully open, modern small-model testbed

New entrant in the sub-400M class, and the first **mainstream research institute** release we've
covered at this scale. Unlike the community leaderboard models in
`doc/small-lm-sota-100-150m.md`, Olmicro is not chasing a benchmark crown: it is a *controlled
scientific testbed* — five sizes, one architecture, one data mix, one recipe, every intermediate
checkpoint with optimizer state, and fully public data and code.

- Sources (fetched 2026-12-02):
  - Model card: <https://huggingface.co/allenai/olmicro-275m-base>
  - Tech report (PDF): <https://allenai.org/papers/olmicro> — "Olmicro: Scaling Down to Accelerate
    the Science of Language Models", Ai2, Nov 2026 (Samaga et al.)
  - Code + recipes: <https://github.com/allenai/olmicro> (`src/olmicro/recipes.py`, `docs/training.md`)
  - Reproduction/provenance audit: <https://github.com/allenai/olmicro/blob/testing/docs/provenance.md>
  - Data: [Dolma 3 mix](https://huggingface.co/datasets/allenai/dolma3_mix-6T) (described in the Olmo 3
    report, arXiv:2512.13961), Dolmino and Longmino mixes
- Everything below is from those sources; the only estimates are the FLOPs conversions, clearly
  flagged. The **actual training clusters** come from the provenance page, not guesswork.

---

## 1. TL;DR

| | |
|---|---|
| Params | **275.5M total, 211.3M non-embedding** (100k vocab, untied in/out embeddings) |
| Arch | **10 layers: 8 Gated DeltaNet + 2 full attention (4:1)**, no positional encoding, 64k context |
| Tokens | **623B** = 423B pretrain + 100B midtrain + 100B long-context (2,000 tokens/non-embedding param) |
| Compute | **7.9 × 10²⁰ FLOPs** (6ND) — the authors' own figure |
| Hardware | Actual: **32× H100** pretrain, 8× H100 midtrain, 8× B200 long-context. Authors' standardized accounting: **1.0 node-day on 8× B300 @ 50% MFU** |
| Base score | OlmoBaseEval 5-cluster average **27.4** — beats SmolLM2-135M (18.3), SmolLM2-360M (22.4), Gemma 3 270M (18.2) on the same harness, at 2–12× less training compute |
| Weak clusters | Math (7.8) and code (5.4) — the classic sub-1B gaps |
| Post-training | RL-Zero doubles MATH-500 at every size (275M: 3.1→6.3). SFT reaches GSM8K 23.1 at 275M, AIME 0.3 |
| License | Apache-2.0 (code + weights); data ODC-BY; base models, no instruct weights released |
| Local serving | Custom arch + `flash-linear-attention`; no llama.cpp/GGUF; **not practical to bench on our Maxwell GPU** (see §10) |

The headline isn't "new SOTA at 275M" — Granite 4.0 H 350M and LFM2.5 350M still score higher on
this harness. The headline is **openness + control + long context at a cost academic labs can
afford**: a 1–4-node job per size, every checkpoint, public data order, reproducible loss.

---

## 2. Why Ai2 built it: the Pythia gap

The paper's motivating argument (Table 1): the field's *controlled* suites are stale. Pythia
(2023) has no mid-training, no post-training, 2k context, a vanilla transformer, and even its 12B
model is at chance on MMLU and <5% on GSM8K — useless for studying modern capability emergence.
Newer open models are capable but either **single-size** (SmolLM3 3B), **not reproducible** (Qwen,
Llama), **distilled** (Gemma 3, Llama 3.2 — capability partly comes from the teacher, which
confounds scaling studies), or **not fully open** (most release weights only).

Olmicro's pitch: five sizes (275M / 450M / 810M / 1.4B / 2.7B), one recipe, one data mix,
intermediate checkpoints with optimizer state, and — unusually — **64k context** and
**post-training recipes** at every size. A modern Pythia replacement.

Context for us: this is not a frontier API lab entering the product market. It is a nonprofit
research institute building infrastructure, which is exactly why it can publish the data order and
the optimizer states. It also **nuances** the "mainstream labs left sub-400M" story in
`doc/consumer-hardware-training-landscape.md` §1: frontier labs left; research institutes didn't.

---

## 3. Architecture (275M)

| | Olmicro 275M |
|---|---|
| Layers | **10 = 8 GDN + 2 full attention** (4:1 blocks) |
| Hidden size | 640 |
| Heads | 8 query / 8 KV; head dim **128** |
| GDN heads | 8 key heads × 128, value head dim 256; conv kernel 4 |
| FFN | 5,120 (**8× d_model**; Olmo 3 uses 4×) |
| Vocab | **100,352**, untied embeddings (input 64.2M + output 64.2M = 46% of all params) |
| Positions | **None** (NoPE) in the attention layers — GDN's convolution supplies position |
| Context | **65,536** trained |
| Extras | gated attention, per-head QK-norm with shared scale, RMSNorm on embeddings, input+output norm on every sublayer, `embed_scale = √640 ≈ 25.3` |
| Inference state | **8 KiB KV/token** → ~512 MiB at 64k, plus ~8 MiB GDN state ≈ **0.5 GiB total** |
| Weights | 551 MB bf16 |

Design reasoning from the paper (§2.1):

- **4:1 instead of 3:1** — fewer full-attention layers means a smaller O(L) state; the GDN state is
  O(1). At 64k this is the difference between ~0.5 GiB and multiple GiB.
- **NoPE** — a hybrid already gets position from the recurrent layers; removing RoPE means long
  context needs no YaRN/rescaling and the architecture is identical across all three stages.
- **Head dim fixed at 128** — avoids the low-rank bottleneck of 64-dim heads at small widths.
- **Wide FFN (8×) instead of deeper** — more capacity without growing the embedding table or the
  inference state; at small d_model, extra layers cost more than wider FFN.
- **Input+output norm per sublayer** — the residual stream grows with depth; without an input norm,
  gate units saturate (the paper derives this and counts saturated units; at the Olmo 3 placement
  "most units" saturate at 2.7B). This is a nice general lesson for small models with gated layers.
- **Embedding RMSNorm** — rare tokens have outlier-norm embeddings; normalizing the embedding fixed
  the first block's input scale and improved loss in preliminary runs.

Note the parameter accounting: "non-embedding" here excludes only the *input* embedding, so the
211.3M N in the FLOPs formula includes the 64M output matrix. The token budget is 2,000 × 211.3M ≈
423B.

---

## 4. Training recipe

Three stages, **fresh optimizer state at each stage** (unlike Olmo 3's single optimizer trajectory —
a deliberate simplification; later stages only load weights):

| Stage | Data | Tokens | Seq len | Peak LR | Batch | Steps | Schedule |
|---|---|---|---|---|---|---|---|
| 1. Pretrain | Dolma 3 (Olmo 3 32B mix) | 423B | 8,192 | **8e-3** | 2.6M tok | 161k | warmup 2k → cosine to 10% → linear to 0 over final 2k |
| 2. Midtrain | Dolmino mix | 100B | 8,192 | 1.6e-3 (20% of peak) | 2.6M tok | 38k | warmup 1k → linear to 0 |
| 3. Long-context | Longmino mix | 100B | **65,536** | 8e-4 (10% of peak) | 2.1M tok | 48k | warmup 1k → linear to 0 |

Shared settings: **AdamW** β=(0.9, 0.95), weight decay 0.1 (none on embeddings), grad clip 1.0,
**z-loss 1e-5**, bf16. The LR was tuned only at 275M and 810M by fitting a hyperparameter law over
data budget; the 2.7B rate is untuned (half of 810M).

Notable choices vs the current community SOTA recipes in `doc/small-lm-sota-100-150m.md`:

- **No Muon, no token superposition, no n-gram memory, no WSD-with-1−√t** — this is a deliberately
  clean baseline: plain AdamW + cosine/linear. The suite's value is that a change you test is the
  only change.
- **2,000 tokens per non-embedding parameter** (≈100× Chinchilla) is the *fixed ratio rule* across
  sizes, instead of a fixed token count (Pythia) — so compute scales predictably with size.
- **Late stages are fixed at 100B each**, so they are 47% of total tokens at 275M but only 4% at
  2.7B. The authors suspect this helps small models (targeted capabilities) but did not test it.

---

## 5. Data

| Stage | Mix | Size |
|---|---|---|
| Pretrain | Dolma 3 / Olmo 3 32B mix (950 files, 24 TB) | 423B tokens used of a ~6T-token pool |
| Midtrain | Dolmino mix (61 sources) | 100B tokens |
| Long-context | Longmino (1,000 long-document files packed to 65k) | 100B tokens |

Reproducibility is unusually strong: pretraining uses **the same files in the same order** as the
original run (verified by fingerprint and step-by-step loss reproduction, ~1e-3 per-step
differences over 100 steps); midtraining is exact for 275M/450M/2.7B (0.18% token differences for
810M/1.4B); long-context uses a different public sample (the exact run data is not public). Long
context packs documents and starts a second reshuffled epoch if 100B tokens aren't reached.

For us the interesting part is not the specific mix (Dolma 3 is web+code+math+PDF, curated with the
same "small models need consistently high-quality data" lesson as SmolLM2) — it's that the **data
order, seeds, and checkpoint states are published**, making loss-curve interventions meaningful.

---

## 6. Compute and hardware (verified, not estimated)

The paper gives **7.9 × 10²⁰ FLOPs** (6ND with N=211.3M, D=623B) and a standardized cost of
**1.0 node-day on 8× B300 at 50% MFU** (2.25 PFLOP/s dense BF16 per GPU).

The provenance audit reveals the actual clusters:

| Stage | GPUs | Kernel |
|---|---|---|
| Pretrain (423B tok) | **32× H100** | FlashAttention 3 |
| Midtrain (100B tok) | **8× H100** | FA3 |
| Long-context (100B tok @ 65k) | **8× B200** | FA4 |
| 2.7B (for scale) | 128× B300 / 32× B300 / 32–64× B300 | FA4 |

So "one node-day" is a normalized accounting; the real 275M pretraining run was a 32-GPU job
(≈1 day at typical H100 MFU by arithmetic, though the paper doesn't state wall-clock).

How that compares (all 6ND, our estimates except Olmicro's):

| Model | Tokens | 6ND FLOPs | vs Olmicro |
|---|---|---|---|
| **Olmicro 275M** | 623B | **7.9e20** | 1× |
| SmolLM2-135M | 2.1T | ~1.7e21 | 2.2× more |
| SmolLM2-360M | 4T | ~8.7e21 | 11× more |
| Gemma 3 270M | 6T | ~9.6e21* | 12× more* |
| Our run (109M, 2.2B tok) | 2.2B | ~1.4e18 | **548× less** |

\* Gemma 3 is distilled from a larger teacher, so 6ND understates its true cost.

The practical reading: **623B tokens at 275M is a 1-node, ~1-day job for an institution, but
~13,500 hours on our 2080 Ti-class card** (at the ~16 TFLOPS effective throughput measured on our
2.2B-token run). The recipe is transferable; the token budget is not.

---

## 7. Results

### 7.1 Base model (OlmoBaseEval, same harness for all rows)

Cluster averages (%), from the paper's Table 16. This harness is **not** the Open SLM Index and
**not** HF-card lighteval — compare rows within the table only.

| Model | Params | Train tok | MC STEM | MC non-STEM | Gen QA | Math | Code | **Avg** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Olmicro 275M** | 275M | 623B | 39.0 | 44.0 | 40.9 | 7.8 | 5.4 | **27.4** |
| SmolLM2 135M | 135M | 2T | 24.8 | 28.1 | 35.9 | 1.4 | 1.2 | 18.3 |
| SmolLM2 360M | 362M | 4T | 25.3 | 28.5 | 48.3 | 3.5 | 6.2 | 22.4 |
| Gemma 3 270M | 268M | 6T | 24.5 | 28.5 | 35.5 | 1.3 | 1.5 | 18.2 |
| LFM2.5 230M | 230M | – | 43.9 | 45.7 | 32.7 | 9.3 | 3.8 | 27.1 |
| LFM2.5 350M | 354M | 28T | 46.9 | 48.6 | 37.0 | 14.0 | 5.8 | 30.5 |
| Granite 4.0 H 350M | 340M | 14.5T | 36.4 | 40.2 | 44.7 | 16.3 | 20.1 | **31.5** |

Selected 275M per-benchmark scores: ARC 47.0, MMLU-STEM 33.6, SciQ 59.2, MedQA 22.2, HellaSwag
43.3, Winogrande 60.1, PIQA 53.8, SQuAD (MC) 51.0, GSM8K **13.2**, MATH **5.7**, HumanEval 9.4,
BigCodeBench 2.5. 28 of 35 benchmarks are already ≥5 points above chance at 275M.

Read: **big win on multiple-choice knowledge and reading comprehension, still weak on math/code.**
Beating SmolLM2-360M and Gemma 3 270M at ~1/11–1/12 of the compute is the point; losing to Granite
4.0 H 350M (which trained on 23× more tokens) is expected.

### 7.2 Long context

Trained to 64k; evaluated up to 128k. The 275M model stays within the range of similarly sized
open models up to 64k on HELMET / RULER-10 / StateBench; the 2.7B has the best HELMET score of any
model under 4B at 32k. Inference state at 64k is **~0.5 GiB** (512 MiB KV + 8 MiB GDN), versus
multiple GiB for a comparable full-attention transformer — the 4:1 choice pays off exactly where
it was designed to.

### 7.3 Post-training (recipes work even at 275M)

**RL-Zero (GRPO) on math**, 400 steps, from the base model:

| Size | MATH-500 base → final | GSM8K-Platinum base → final | Wall time |
|---|---|---|---|
| 275M | 3.1 → **6.3** | 6.8 → **11.5** | 6.5 h on 8× B300 |
| 450M | 5.1 → 14.8 | 18.7 → 33.6 | 5.2 h |
| 810M | 11.3 → 23.8 | 32.5 → 50.6 | 2.7 h |
| 1.4B | 23.5 → 49.9 | 55.8 → 73.2 | 5.6 h |
| 2.7B | 37.4 → **77.3** | 68.3 → **90.3** | 11.1 h (1–2 nodes) |

Below 1B, the recipe needs two tricks: a **combined prompt pool** (own + 2.7B's difficulty-filtered
prompts) and **online dropping of constant-reward groups**; both are cheap and measurable.

**SFT on Dolci 3 Think SFT**: 275M gets MMLU-CoT 27.2, **IFEval 43.4** (so surface format
adherence is learnable), GSM8K **23.1** (up from 13.2 base), but PopQA only **2.5**, IFBench 15.0,
ZebraLogic 0.0, LCB-lite 1.5, AIME 0.3, and 75% of AIME responses hit the 32k cap. This is the same
lesson as our SmolLM2-135M-Instruct bench: at this size, SFT can add format and domain behavior, but
**knowledge, multi-step reasoning, and code remain the wall**. No SFT weights are released (only the
recipe and evaluation outputs).

### 7.4 Safety

Base models have no safety tuning and get *worse* with scale (more capability to parse harmful
requests). SFT improves safety across sizes; the 2.7B SFT beats Olmo 3 7B SFT in aggregate. Not a
deployment model — it is a baseline for safety research.

---

## 8. Comparison with SmolLM2-135M and with our run

| | Olmicro 275M | SmolLM2-135M | our run (2080 Ti) |
|---|---|---|---|
| Params (total / non-emb) | 275.5M / 211.3M | 135M / – | 109M |
| Tokens | **623B** | 2.1T | 2.2B |
| 6ND FLOPs | 7.9e20 | ~1.7e21 | ~1.4e18 |
| Context | **65,536** | 8,192 | 8,192 |
| Arch | 4:1 GDN + attention, NoPE | 30L transformer, GQA, RoPE | 10L × 768 transformer, 12 heads, RoPE |
| Vocab | 100,352 | 49,152 | 50,257 |
| Instruct weights | ✗ (recipe only) | ✓ (+ DPO) | ✗ |
| Fully open data/ckpts | ✓ every checkpoint + optimizer state | ✗ | n/a |
| Base score (OlmoBaseEval) | 27.4 | 18.3 | – |

Takeaways:

1. **2× fewer FLOPs than SmolLM2-135M for +9 points on the same harness**, from a modern hybrid
   architecture and data mix at a compute-optimal-ish budget — not from parameter scale. (SmolLM2 is
   far more heavily overtrained: ~15.5k tokens per parameter vs ~2.3k here.)
2. The **token/param ratio rule (2,000 TPP)** is the cleanest part of the recipe to steal
   conceptually, but at our budget it means 218B tokens for a 109M model — ~100× our run. We can't
   match it; we can adopt the *stage structure* at a smaller ratio.
3. **Openness is the differentiator for research**, not the score. If we want to study loss curves,
   memorization, or stage transitions, this is now the best small-model artifact available.

---

## 9. What to borrow (and what not to)

Worth testing in `config/train_fineweb_8k_llama_2080ti.py`-style runs, cheapest first:

1. **Stage decoupling** — end pretraining with a full anneal, then run midtrain from weights only
   with a fresh optimizer and a 20%-of-peak LR, then a 10%-of-peak LR for any context/data
   extension. Simple, robust, no optimizer-state handoff bugs.
2. **Cheap normalization upgrades** — RMSNorm on embeddings, input+output norm per sublayer,
   per-head QK-norm, z-loss 1e-5. Each is a few lines; the gate-saturation argument is directly
   relevant if we add any gated/linear-attention layer.
3. **8× FFN + head_dim 128** instead of deeper/narrower — worth an ablation at 109M.
4. **Gated attention / NoPE** — only if we also adopt a recurrent (GDN) layer; NoPE alone in a pure
   transformer loses too much. Not a priority for our 8k-context run.
5. **RL-Zero recipe** — GRPO + difficulty filtering + constant-reward filtering doubles math even
   at 275M, in hours. If we ever post-train, this is the cheapest measurable win.
6. **Checkpoint discipline** — save every N steps with optimizer state, publish eval outputs. It
   made their claims auditable; it would make ours comparable.

Not worth copying at our scale:

- **100k vocab**: 46% of Olmicro's parameters are embeddings. At 109M total that would be
  catastrophic; our 50k GPT-2 vocab is right for this size.
- **65k long-context stage**: 100B tokens at 65k is ~1/6 of total compute — only worth it if long
  context is the product.
- **2,000 TPP**: the ratio is principled, but the absolute compute is ~1 node-day on H100s. On one
  consumer card, target 50–300 TPP and use the stage structure, not the budget.

---

## 10. Limitations, serving, and why there is no local bench yet

- **Base models only** (no instruct/chat weights released); SFT numbers exist but checkpoints don't.
- **Custom architecture**: `model_type: olmicro` is not in transformers or vLLM yet; loading needs
  `trust_remote_code=True` and `transformers>=5.12,<5.16`, `torch==2.11`, plus
  `flash-linear-attention==0.5.2` for the fast GDN kernels. Without FLA it falls back to a "much
  slower PyTorch path". A vLLM plugin exists; llama.cpp/GGUF does not.
- **Our GPU is a Maxwell-class GTX 970M**: no bf16 tensor cores and no practical Triton/FLA kernel
  path (the fast GDN path targets Ampere+), so a meaningful throughput number isn't obtainable. I did
  not run a local bench rather than report a misleading CPU-fallback number. (If a GGUF or a vLLM
  build with sm_70+ support lands, the 551 MB bf16 / ~0.5 GiB @64k footprint would make it a pleasant
  local model.)
- **Not on the Open SLM Leaderboard**: 275M is outside its 90–160M scan, and OlmoBaseEval is a
  different harness. Do not compare 27.4 to the Index's 27.13 for SmolLM2 — coincidence.
- **Compute caveats**: 6ND ignores the quadratic attention term (small here: 2 layers) and excludes
  teacher compute for distilled baselines; node-days are normalized, actual clusters varied.
- **English-centric**, Dolma 3 data, research/educational use per Ai2 guidelines.

---

## 11. Benchmark hooks (fill in later)

- [ ] Serve `olmicro-275m-base` via the vLLM plugin on a modern GPU; measure prefill/decode at
      2k/8k/32k and compare with SmolLM2-135M-Instruct (`doc/bench-smollm2-135m-instruct-local.md`).
- [ ] Verify the 8 KiB/token KV claim by measuring llama.cpp-equivalent state (not possible until
      GGUF support exists).
- [ ] If we build a GDN hybrid at ~100M, compare loss vs our transformer at matched tokens on
      FineWeb-Edu (2k context, 20–40B tokens).
- [ ] Reproduce the 275M loss curve for the first 1k steps from a released checkpoint — the
      provenance page claims ~1e-3 agreement; a cheap reproducibility check.

---

## 12. One-paragraph verdict

Olmicro 275M is not the strongest model in its weight class — it is the most *studyable* one. Ai2
took the modern recipe (hybrid GDN/attention, NoPE, 64k, three stages, 2,000 TPP) and ran it as a
controlled five-point scaling suite with full data/code/checkpoint transparency, at a cost of about
one 32×H100 day for the 275M. On its own harness it clearly beats SmolLM2-135M and Gemma 3 270M at
a fraction of the compute, while losing to 14T-token models on math/code. For our nanoGPT work the
transferable pieces are the stage handoff, the normalization set, and the RL-Zero post-training
recipe — not the token budget, the vocab, or the 64k stage.

### Sources

- Model card: <https://huggingface.co/allenai/olmicro-275m-base>
- Tech report: <https://allenai.org/papers/olmicro> (PDF)
- Code / recipes / training docs: <https://github.com/allenai/olmicro>
- Actual hardware + restarts audit: <https://github.com/allenai/olmicro/blob/testing/docs/provenance.md>
- Dolma 3: <https://huggingface.co/datasets/allenai/dolma3_mix-6T> (arXiv:2512.13961)
- Gated DeltaNet: arXiv:2412.06464 · NoPE: arXiv:2305.19466
- Collection: <https://huggingface.co/collections/allenai/olmicro-6afa148b120d5e7cae0286e1>

### Related documents

- `doc/small-lm-sota-100-150m.md` — community SOTA at 100–150M (different size class, different harness)
- `doc/smollm2-135m-case-study.md` — our reference run's recipe and compute
- `doc/consumer-hardware-training-landscape.md` — who still trains small models, and why
- `doc/bench-smollm2-135m-instruct-local.md` — the instruction-following wall at this size

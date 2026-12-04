# Training three ~100M LMs on two consumer cards: runs A, B and C (2026-11-29 → 12-04)

This is the running record of the nanoGPT experiments in this repo: a from-scratch GPT-2 baseline at
16k context (**Run A**), a Llama-style arch at 8k context (**Run B**), and continued pre-training of
the Run B weights on a new mixed corpus (**Run C**). It covers recipe, process, measurements and what
each result is actually evidence for. Companion notes in this folder:
`consumer-hardware-training-landscape.md`, `small-lm-sota-100-150m.md`, `smollm2-135m-case-study.md`,
`olmicro-275m-case-study.md`.

**Status at time of writing (Dec 4 12:10 EST):** Run B finished, Run C finished, Run A paused at
iter 20,700/75,000 with 10.6 days of M6000 time left. Total compute spent: **≈171 GPU-hours
(~7 GPU-days)**, on a machine whose two GPUs are an RTX 2080 Ti and a 24 GB Quadro M6000.

## 1. TL;DR

* **The modern arch pays off early.** At matched token counts the Llama-style 8k run (RoPE + RMSNorm +
  SwiGLU) was 0.07–0.13 nats/token ahead of the GPT-2 16k baseline at every checkpoint we have in
  common, *and* its measurement is biased against it (more low-context window starts per token). The
  comparison is confounded — see §6.2 — but the direction is consistent from 2,500 iters onward.
* **Hardware decided the schedule, not the paper.** The 2080 Ti trained 20× faster per token than the
  M6000 (20,850 vs ~1,000 tok/s) on the same task family. Run B's 2.20B tokens cost 34 h; Run A's
  0.34B tokens have already cost 97 h. The entire 16k-context experiment exists because the M6000 is
  the only 24 GB card here, and its Maxwell attention backward forces chunked attention (§3.2).
* **Domain adaptation worked on the new domains and cost ~20% perplexity on the old one.** After
  3.004B tokens of 50% CC-Youtube / 25% TinyStories / 25% fineweb-replay: youtube ppl 41.86 → 31.70,
  tinystories 18.56 → 3.73, fineweb 28.50 → **34.08 (+19.6%)**. The damage was one-time (peak +30% at
  iter 18k) and mostly healed as the LR decayed.
* **That damage was style, not knowledge.** ARC-Easy (an untouched third domain) looked 1–3 points
  worse after adaptation, but the entire drop is an answer-letter prior shift; after de-biasing the
  before/after gap is **−0.25 pts, p = 0.84** (§6.4). Format learning, by contrast, was large:
  "Answer: X" compliance 57.6% → 85.9%.
* **A ~100M model on 2.2B tokens is at chance on ARC-Easy** (25.2% letter mode, 33.2% content-text
  mode vs 25% chance). Nothing about the arch changes that at this scale (§6.1, cross-ref
  `small-lm-sota-100-150m.md`).
* **Process was 40% of the work.** The most valuable outputs after the checkpoints are the tooling: a
  nested-window per-domain ppl harness, a paired/de-biased benchmark comparator, a checkpoint ladder,
  and automated monitoring that watched 40 h of unattended training with no false alarms (the two
  corrections it needed were my hand-arithmetic on ETAs, not the run's behaviour).

## 2. Objective

1. Train ~100M-param GPTs from scratch on `data/fineweb-edu-1m` inside the standard nanoGPT pipeline
   (uint16 memmap bins + `meta.pkl`), no new packages.
2. A/B the Llama-style architecture against the GPT-2 baseline at the same per-step token budget.
3. Benchmark the result (ARC-Easy) rather than trusting val loss alone.
4. Domain-adapt the finished model by continued pre-training on new English corpora, and measure both
   the gain and the forgetting.

## 3. Environment

### 3.1 Cards

| | `cuda:0` | `cuda:1` |
|---|---|---|
| GPU | RTX 2080 Ti (Turing sm_75) | Quadro M6000 24 GB (Maxwell sm_52) |
| Memory | 11,264 MiB (also drives the desktop) | 23,040 MiB (headless) |
| bfloat16 | no → fp16 + `GradScaler` | no → fp16 + `GradScaler` |
| Tensor cores | yes | **no** (fp16 = fp32 speed, half the memory) |
| Fused attention | fast at all lengths | backward is ~O(T²) and hits the driver's ~10 s kernel timeout at T ≥ 12,288 |
| `torch.compile` | used in Run B/C (+1.6×) | not used (Maxwell codegen path) |

Software: python 3.11.15, torch 2.6.0+cu124, driver 580.159.03, venv `/home/pi/venv_m6000`.
Logged `mfu` in every run is nanoGPT's estimate **in units of A100 bfloat16 peak (312 TFLOPS)**, so it
is comparable across our runs but is not card-relative utilisation.

### 3.2 Throughput, and why long context is expensive here

| run | tokens/step | steady s/iter | amortised s/iter | tokens/s | logged mfu |
|---|---:|---:|---:|---:|---:|
| A — GPT-2, 16k, M6000 | 16,384 | 16.0 | 16.9 | 1,024 (970 amortised) | 0.67% |
| B — llama, 8k, 2080 Ti | 16,384 | 0.83 | ~0.85 | 19,740 | 8.8% |
| C — llama, 8k, 2080 Ti | 16,384 | 0.79 | 0.79 | 20,850 | 9.5% |

The 20× gap is three effects stacked: the card (Turing fused attention + `torch.compile` vs Maxwell
where the fused backward times out), the context (attention FLOPs scale linearly *per token* with
context length, so 16k does ~2× the attention work per token of 8k; combining the logged mfu ratio
(9.5/0.67 = 14×) with the token-rate ratio (20,846/1,024 = 20.4×) puts Run A at ≈1.4× the total FLOPs
per token of Run C), and the arch (a 12.58M-parameter learned `wpe` table vs RoPE).
Memory on the 2080 Ti peaked at 7.8 GiB of 11.2 GiB measured during Run C (desktop compositor included)
with whole-block activation checkpointing — Run B used the same settings; on the M6000 it sits at
22,069 MiB of 23,040.

## 4. Data

All tokenization is GPT-2 BPE (`vocab_size 50257`, `EOT = 50256`), documents separated by EOT, stored
as uint16 memmaps. Corpus-level token entropy is recorded in each `meta.pkl` — it is the honest way to
compare loss levels across corpora.

| dataset | tokens (train / val) | entropy nats/tok | role |
|---|---:|---:|---|
| `data/fineweb-edu-1m` (1M docs, CCI 3+) | 1,031,792,256 / 1,076,375 | 7.645 | pre-training (A, B) + replay pool (C) |
| `data/youtube` (Common Pile CC videos, 21.5 GB) | 4,398,081,953 pool, 964k videos | — | C, 50% |
| `data/tinystories` (TinyStoriesV2-GPT4) | 541,467,782 pool | — | C, 25% |
| `data/continue-mix` (built by `data/continue-mix/prepare.py`) | 3,004,161,116 / 3,572,506 | 7.150 | C train/val |
| `data/arc-easy` (allenai/ai2_arc, parquet) | 2,376 test / 570 val / 2,251 train | — | benchmark |
| `data/personal_dialog` (Chinese) | — | — | **excluded** |

Notes on the mix (`data/continue-mix/prepare.py`, two stages: `tokenize` then `mix`):

* **Language filter on YouTube.** The pool is multilingual: 5.65% of documents were >5% non-Latin
  script (mostly Hindi/Devanagari) and they cost ~2.5× more BPE tokens, i.e. ~15% of the token pool.
  Dropping them (57,434 docs) took non-Latin characters from 1.2% of the mix to **0.014%**.
  Latin-script non-English (Spanish etc.) was deliberately kept — the heuristic for it is too noisy.
* **Replay is sampled from the existing `fineweb-edu-1m/train.bin`**, so the old domain is replayed
  with exactly the tokens the model originally saw, no re-tokenization drift.
* **Held-out sets**: youtube shard 24, `TinyStoriesV2-GPT4-valid.txt`, and `fineweb-edu-1m/val.bin`.
  Validation is segmented to EOT boundaries and probe bins of ~1.2M tokens per domain are written to
  `data/continue-mix/probes/` for the forgetting measurement.
* `data/personal_dialog` was dropped: PersonalDialog is Chinese, ~2 BPE tokens per character, and this
  model has no Chinese ability — it would have bought nothing and cost 25% of the mix.
* Mix entropy 7.150 < fineweb's 7.645: Run C's loss floor is *lower* than Run B's by construction, so
  Run C's in-training val loss is not comparable to Run B's.

## 5. Recipe

### 5.1 Architecture

| | Run A (baseline) | Run B / C |
|---|---|---|
| module | `model.py` (nanoGPT GPT-2) | `model_llama.py` (new, 415 lines) |
| positions | learned absolute `wpe`, `block_size`-capped | **RoPE** (θ=10000), relative |
| norm | LayerNorm (pre-norm) | **RMSNorm** |
| MLP | GELU, hidden 4d = 3072 | **SwiGLU**, hidden 8/3·d = 2048, 3 matrices |
| n_layer / n_head / n_embd | 10 / 12 / 768 | 10 / 12 / 768 |
| bias, dropout, tied embeddings | off, 0.0, tied | off, 0.0, tied |
| **parameters** | **121,975,296** | **109,392,384** |

The SwiGLU swap is deliberately parameter-neutral in the FFN: at d=768, 3·768·2048 = 2·768·3072, so the
FFN contributes the same parameter count as the GELU version. Verified end to end: both models have
**7,079,424 parameters per transformer block**, and their checkpoint totals differ by exactly the `wpe`
table. GQA was intentionally left out — it is an inference/KV-cache optimisation and quality-neutral at
100M, so including it would muddy the arch A/B. The long-context machinery (chunked causal attention,
chunked cross-entropy, activation checkpointing) was written in `model.py` first and re-implemented in
`model_llama.py`; RoPE is applied to q/k *before* chunking so the chunked path stays numerically
identical to the fused path.

**The parameter asymmetry is real and unavoidable**: 16k of learned absolute positions costs exactly
16,384 × 768 = **+12,582,912 parameters (+11.5%)** over the 8k RoPE model — the two checkpoints differ
by that one table and nothing else. Any A-vs-B claim must therefore be stated as "matched tokens per
step", not "matched parameters".

### 5.2 Long-context machinery (why `attn_chunk` exists)

On sm_52 the fused "efficient attention" backward takes 1.6 s at T=4096, 6.8 s at T=8192 and trips the
driver's ~10 s kernel timeout at T ≥ 12,288, using only ~0.14 GiB — pure kernel speed, not OOM. Flash
has no sm_52 kernel and the math backend materialises the full T×T scores (~52 GiB at T=16,384). The
fix is to compute attention in query chunks with cuBLAS matmuls (`attn_chunk=1024`), chunk the
cross-entropy to bound the fp32 upcast of the 50k-vocab logits (`ce_chunk=2048`), and gradient-checkpoint
the attention so per-chunk activations don't accumulate across 10 layers. At 8k on sm_75 none of this
is needed (`attn_chunk=0`, whole-block checkpointing instead, `block_ckpt=True`).

### 5.3 Run configurations

| | Run A | Run B | Run C |
|---|---|---|---|
| config | `config/train_fineweb_16k.py` | `config/train_fineweb_8k_llama_2080ti.py` | `config/train_continue_mix_2080ti.py` |
| arch / context | GPT-2 / 16,384 | llama / 8,192 | llama / 8,192 |
| card | M6000 (`cuda:1`) | 2080 Ti (`cuda:0`) | 2080 Ti (`cuda:0`) |
| init | scratch | scratch | `resume_from` Run B ckpt, `resume_weights_only=True` |
| tokens/step | 16,384 (accum 1 × 16k) | 16,384 (accum 2 × 8k) | 16,384 (accum 2 × 8k) |
| max_iters / tokens | 75,000 / 1.229B | 134,000 / 2.197B | 183,360 / 3.004B |
| epochs of its corpus | 1.19 | 2.13 | 1.00 (mix) |
| LR | 6e-4 → 6e-5 cosine, warmup 500 | 6e-4 → 6e-5 cosine, warmup 500 | **6e-5 → 6e-6** cosine, warmup 500 |
| wd / betas / clip | 0.1 / 0.9, 0.95 / 1.0 | same | same |
| dtype | fp16 + GradScaler | fp16 + GradScaler | fp16 + GradScaler |
| `torch.compile` | off | **on** | **on** |
| eval cadence | every 100 iters (164k tok) | every 200 iters (82k tok) | every 1,000 iters (82k tok) |
| ckpt policy | save every eval | best-val + every 2,000 iters | best-val + every 2,000 iters + 6 h ladder |
| start / end (EST) | Nov 29 06:40 → paused | Nov 30 08:56 → Dec 1 18:41 | Dec 1 22:38 → Dec 3 14:47 |
| wall clock | 103.6 h so far (≈97 h stepping) | **33.7 h** | **40.3 h** |

Run C's LR choice is the important one: continued pre-training used **10% of the pre-training peak**
(6e-5, which is also exactly where Run B's cosine ended), a fresh optimizer, `iter_num` reset to 0, and
a cosine spanning exactly one pass of the mix. That is what makes "the old domain is damaged but
recovers as the LR anneals" readable at all, and it is why `resume_weights_only` was added to
`train.py` rather than reusing the standard `--init_from=resume` (which would have resumed Run B's
schedule mid-flight and written into Run B's directory).

## 6. Results

### 6.1 Run B — pre-training reference

| tokens seen | 39M | 164M | 410M | 819M | 1.64B | 2.197B (final) |
|---|---:|---:|---:|---:|---:|---:|
| val loss | 4.8405 | 4.0477 | 3.7886 | 3.7076 | 3.5032 | **3.4284** |

(Points are taken at Run B's own eval grid — iters 2,400 / 10,000 / 25,000 / 50,000 / 100,000 / 134,000.)

Best val 3.3079 @ iter 126,600; the final checkpoint is the *last* one, not the best-val one (§7.3).
2.197B tokens on 109.4M params = **20.1 tokens/parameter**, i.e. right at the Chinchilla ratio, at
2.13 epochs of a 1.03B-token corpus. The loss curve is smooth, no spikes, no inf/NaN skips, and
`out-fineweb-edu-8k-llama-2080ti/loss_curve.png` is redrawn on every save.

For scale: SmolLM2-135M (cross-ref `smollm2-135m-case-study.md`) saw **≈2.1T tokens ≈ 15,600
tokens/param**, i.e. ~770× our data budget at a similar parameter count. We are data-limited by nearly
three orders of magnitude, which is the correct frame for every benchmark number below.

### 6.2 Run A vs Run B at matched tokens

| iters | tokens | A — GPT-2/16k val | B — llama/8k val | Δ (B − A) |
|---:|---:|---:|---:|---:|
| 2,400–2,500 | ~40M | 5.9382 | 4.8405 | −1.10 |
| 5,000 | 81.9M | 5.1672 | 4.3352 | −0.83 |
| 10,000 | 163.8M | 4.4771 | 4.0477 | −0.43 |
| 15,000 | 245.8M | 4.1646 | 4.0994 | −0.07 |
| 20,000 | 327.7M | **4.1194** | **3.9917** | **−0.13** |

Run A's best so far is 4.0594 @ iter 19,500 (it has reached 339M tokens = 2.8 tokens/param). The huge
early gap is mostly Run A's larger `wpe` table and longer windows warming up; from 15,000 iters the gap
settles around 0.07–0.13 nats. Treat that as 2–3σ per eval point (the measured eval-to-eval wobble on
Run A's 10-batch evals is σ ≈ 0.04 nats, and Run B's smaller eval is noisier still) but consistent
across five independent evals, so the direction is solid even if the magnitude is not.

**Four confounds, stated plainly** — this is not yet an arch A/B:
1. **Different context lengths.** Loss averaged over 8k windows contains ~2× as many
   low-context window-start tokens per token scored as 16k windows, so Run B's number is biased
   *against* it; the true arch gap at matched tokens is ≥ the measured one.
2. **Different parameter counts** (121.98M vs 109.39M) — Run A has 11.5% more capacity.
3. **Different data budgets in the plan**: Run A's endpoint is 1.229B tokens (1.19 epochs), Run B's was
   2.197B, so the runs only mean anything at equal *iter_num*, not at their own endpoints.
4. Different `eval_iters` sample and no fixed eval seed, so single points carry ±0.05.

The clean comparison is: same corpus slice, **same context length**, `evals/eval_ppl.py` for both
checkpoints (which needs a `--context` flag, since it currently scores in windows of each checkpoint's
own `block_size`), plus ARC-Easy through `evals/arc_debias.py`. Tracked as a next step.

### 6.3 Run C — continued pre-training and forgetting

Per-domain perplexity on fixed 1M-token nested windows (`evals/eval_ppl.py`, all rows in
`evals/ppl_results.jsonl`; lower is better):

| Run C iter | youtube | tinystories | fineweb (replayed) |
|---:|---:|---:|---:|
| 0 (= Run B) | 41.86 | 18.56 | **28.50** |
| 18,000 | 35.57 | 4.76 | 36.93 |
| 36,000 | 35.08 | 4.42 | 36.65 |
| 54,000 | 34.42 | 4.26 | 36.67 |
| 72,000 | 33.74 | 4.16 | 37.08 |
| 90,000 | 34.02 | 4.04 | 36.47 |
| 110,000 | 33.10 | 3.95 | 35.76 |
| 130,000 | 32.47 | 3.84 | 35.53 |
| 148,000 | 31.79 | 3.78 | 34.82 |
| 166,000 | 31.89 | 3.75 | 34.42 |
| **182,000 (final)** | **31.70** | **3.73** | **34.08** |

Reading:

* New domains improved a lot: youtube −24.3%, tinystories −79.9% (TinyStories is genuinely easy for a
  web-trained model: ppl 3.73 at 109M params).
* Old-domain damage is **one-time and self-healing**: 28.50 → 36.93 (peak +30%) inside the first 0.3B
  tokens, then a 36.5–37.1 plateau, then a steady recovery to 34.08 (**+19.6%**) as the cosine reached
  min_lr. The recovery is what the low-continuation-LR + 25% replay recipe is supposed to buy.
* All three curves were still descending at the end, so 1.00 epoch of the mix is not "too much" — a
  second epoch, or more replay, would plausibly cost no extra damage.
* Alarm thresholds defined before the run (fineweb > 39, youtube > 35 twice in a row, tinystories
  rising) never fired; no OOM/NaN/error in 40 h.

### 6.4 Run C vs Run B on ARC-Easy (untouched third domain)

Raw accuracy and accuracy after subtracting each answer label's dataset-mean log-prob ("de-biased");
`p` is McNemar's exact sign test on paired per-question correctness (identical prompts, different
weights). Full protocol and caveats: `evals/arc_easy_report_run_c.md`.

| split / mode / shots | Run B raw | Run C raw | Δ raw | p raw | Run B deb | Run C deb | Δ deb | p deb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test / text / 5 | 33.16% | 31.94% | −1.22 | 0.24 | **33.71%** | **33.46%** | **−0.25** | 0.84 |
| test / text / 0 | 31.31% | 29.63% | −1.68 | 0.06 | 33.67% | 32.95% | −0.72 | 0.52 |
| validation / text / 5 | 35.26% | 33.33% | −1.93 | 0.38 | 35.26% | 35.09% | −0.17 | 1.0 |
| validation / text / 0 | 34.04% | 31.05% | −2.99 | 0.11 | 35.09% | 35.26% | +0.17 | 1.0 |
| test / letter / 5 | 25.76% | 25.17% | −0.59 | 0.33 | 24.62% | 26.43% | +1.81 | 0.09 |
| validation / letter / 5 | 26.49% | 27.54% | +1.05 | 0.50 | 27.19% | 24.21% | −2.98 | 0.17 |

The whole raw regression is a **label-prior shift**: Run C answers "(A)" on 55.3% of test questions vs
Run B's 49.6%, so it gains +2.81 pts on the 570 gold-A items and loses −2.49 pts on the 1,806 non-A
items. Remove the prior and the two checkpoints are indistinguishable. Meanwhile free-form "Answer: X"
compliance went 57.6% → 85.9% at 5-shot. Conclusions:

* Continued pre-training did **not** erode the content signal that ARC-Easy measures, even though
  fineweb ppl rose 19.6%. The forgetting is a distributional/style effect, not a knowledge effect.
* Pre-training alone gets the *format* of QA almost free but leaves *choice* at chance. Letter
  selection needs SFT on QA/MMLU-style templates.
* At 109M params / 2.2B tokens, ARC-Easy is ~chance in the mode people report (letter style). Anyone
  quoting a single ARC number for a model this size is quoting the answer-letter prior.

## 7. Process, tooling, and the things that bit us

### 7.1 Repo changes

| file | change |
|---|---|
| `train.py` | +16/−7: `resume_from` (resume from an arbitrary checkpoint path) and `resume_weights_only` (weights only: fresh optimizer, `iter_num` → 0, `best_val_loss` reset) |
| `sample.py` | +11/−1: don't try to character-decode `meta.pkl` tables when the tokenizer is tiktoken-based |
| `model_llama.py` | new, 415 lines: RoPE + RMSNorm + SwiGLU GPT with the same public API and checkpoint format; `sample.py` auto-detects it from `model_args` |
| `model.py` | chunked attention (`attn_chunk`), chunked CE (`ce_chunk`), attention/block activation checkpointing, `plot_on_checkpoint` hook |
| `evals/eval_ppl.py` | per-domain ppl on **permutation-prefix** windows: a 500k-token measurement is an exact subset of a 1M-token one, so rows stay comparable across time (§7.4) |
| `evals/eval_arc_easy.py` | ARC-Easy likelihood scoring, letter and full-text modes, arch-agnostic |
| `evals/arc_debias.py` | paired before/after comparison with answer-label de-biasing + McNemar exact tests |
| `data/continue-mix/prepare.py` | two-stage tokenize → mix, proportional sampling with EOT-snapped segments, the non-Latin filter, per-domain probe bins |
| `config/*.py` | the three run recipes plus comments carrying the provenance and rationale |

### 7.2 Two hardware lessons worth keeping

1. **Maxwell long-context is a kernel problem, not a memory problem.** Diagnose with the
   memory-vs-time table before touching batch sizes: 0.14 GiB of activations and a 10 s kernel is a
   driver timeout, and the fix is chunked matmul attention, not gradient accumulation.
2. **A shared desktop GPU needs headroom you can see.** The 8k runs peaked at 7,801 MiB of
   11,264 MiB (measured during Run C; the idle desktop on that card holds 740–910 MiB), and a side eval
   process was only schedulable because ~2 GiB stayed free — the per-domain ppl probes ran *alongside*
   40 h of training at `--batch 1` precisely because that margin existed. On the M6000 (22,069 of
   23,040 MiB) no side evaluation is possible at all — the monitor prompt forbids GPU work there.

### 7.3 Checkpoint semantics — the most misleading gotcha in nanoGPT

`ckpt.pt` is **not** the best model. With `always_save_checkpoint=True` (Run A) it is the *latest*
model; with `always_save_checkpoint=False, save_interval=2000` (Runs B, C) it is whichever came last,
a best-val improvement or the periodic save. Consequences we hit for real:

* Run B's 3.3079 best-val model (iter 126,600) was overwritten; the shipped checkpoint is 3.4284 @
  iter 134,000.
* Run C's final checkpoint is iter **182,000**, not 183,360: 183,000's val did not beat the best, and
  183,360 is neither an eval step nor a `save_interval` multiple, so the last 1,360 iters were never
  written.
* Mitigation used here: a **snapshot ladder** — an automation copied `ckpt.pt` to
  `out-continue-mix-2080ti/snapshots/ckpt_iter{18000,46000,72000,100000,128000,154000,182000}.pt`
  every 6 h (8.6 GB, 7 checkpoints) — which is rollback insurance, and a better use of disk than
  early stopping on a noisy 82k-token validation signal.
* Also: pausing is safe because `eval_interval` ≤ 100 in Run A means `ckpt.pt` is never more than ~100
  iters (≈22 min) behind the log. Losing a run's progress by killing at a random moment is a config
  choice, not luck.

### 7.4 Measurement hygiene

* **Nested sampling.** `evals/eval_ppl.py` scores windows drawn as a sorted prefix of a fixed
  `seed=1337` permutation, so 500k/1M runs use identical tokens and a checkpoint's trajectory is a
  clean time series. Rows whose label says `(nested sampler)` are mutually comparable; the file keeps
  older, non-comparable rows deliberately.
* **Noise floors written down before interpreting.** Each eval scores 10 windows (164k tokens on
  Run A, 82k on Run B/C); the observed eval-to-eval wobble is σ ≈ 0.04 nats/token → judge Run A only on
  means over ≥10 evals (that rule is how we knew the "flat val" complaint was wrong: pre-pause 10-eval
  mean 4.1942 vs post-resume 4.1409, a real −0.053). For Run C the in-training val loss bounces 2.4–3.7
  *by construction* (each eval draws 82k tokens from a 3.57M-token mixed val set), so it is not a
  signal at all — the per-domain probe table is.
* **Paired significance tests.** For before/after on the same prompts, McNemar on the discordant pairs
  beats comparing two accuracy percentages, and de-biasing the answer-label prior turned an apparent
  1–3 pt regression into a null result.
* **n=2,376 means σ ≈ 0.9 pts**; deltas under ~2 pts on ARC-Easy are noise regardless of p-values, and
  test-vs-validation disagreement of ±2 pts confirms it.

### 7.5 Automation

Two cron automations did the watching so the runs could be left alone: a health check every 2 h
(PID, card memory, log errors, disk, rate cross-check from consecutive checkpoint mtimes, ETA computed
rather than hand-added) and a 6-h checkpoint snapshotter. Run C ran 40 h unattended with zero alarms.
Both are now paused along with the Run A monitor. Small operational details that mattered: `setsid`
means `$!` is the wrapper's PID, so record the real python PID with `pgrep` (the first resume got this
wrong and `kill -TERM -$PID` would have hit the wrong process group); and the fp16 `GradScaler` state
is not in the checkpoint, so a resume restarts the loss scale — expected one-off spike, no skip storm
observed.

## 8. Next steps, in priority order

1. **Finish Run A** (54,300 iters, 10.6 days of M6000) — then the arch comparison is complete, and Run
   A's checkpoint also gets ARC-Easy through the de-biasing path.
2. **Clean A-vs-B at matched context** once Run A lands: add `--context` to `evals/eval_ppl.py` and
   score both at 8k on the same fineweb val slice. Until then §6.2 is directional only.
3. **SFT for the QA format**, not more pre-training: Run C already gets "Answer: X" to 86% compliance
   and 25% selection. A small MMLU-style SFT pass is the cheapest way to make the ARC number mean
   something.
4. **Reassess the 50%-replay counterfactual** (repeat Run C with 50% replay to price the +19.6%
   fineweb damage, ~2 GPU-days). ARC-Easy says the damage is not knowledge, so this experiment is now
   about ppl/style on one domain — worth less than when it was proposed.
5. Small open items: fixed eval seed in `train.py` so val loss is a true time series; a `--context`
   flag for cross-context ppl; deciding what to do about `ckpt.pt` semantics upstream-of-us (ladder vs
   best-val naming).

## 9. Conclusion

Three ~100M models later, the interesting results are not the loss numbers — they are what it took to
make the loss numbers mean something.

* **Scaling at this size is data-bound, not arch-bound.** Modern recipe (RoPE + RMSNorm + SwiGLU +
  fused attention + compile) at 20 tokens/param gives a model that sits exactly where its budget says
  it should: ~chance on ARC-Easy, 3.43 val loss on fineweb-edu. The arch change is worth 0.07–0.13
  nats at matched tokens — real, measurable, and nowhere near as large as the 20× throughput
  difference between our two GPUs.
* **Hardware choice was the dominant cost lever.** The 2080 Ti produced **~20× more tokens per
  GPU-hour** than the M6000 (70M vs 3.5M tokens/h) and completed two full runs in 74 h; the M6000's
  24 GB is only interesting for one experiment (16k context), and that experiment costs 14.7 GPU-days
  for a 1.23B-token run that is itself data-starved. On consumer hardware, *context length is a budget
  decision, not a default*.
* **Domain adaptation behaved exactly as the textbooks say, and the textbook numbers were the ones we
  had to defend in advance.** One epoch of a new mix moved the new domains by −24% and −80% ppl and
  cost +19.6% on the replayed old domain, with the damage front-loaded and largely recovered under a
  10%-peak LR. What the perplexity damage *means* was invisible from ppl alone: on an untouched third
  domain, de-biased, the loss of capability was **−0.25 ARC points, p = 0.84**, i.e. none detectable.
  Without that third probe we would have written up a 20% "catastrophic forgetting" story that the
  evidence does not support.
* **Base models this small learn formats, not choices.** 86% "Answer: X" compliance with 25% selection
  accuracy is the clearest single result about what more pre-training can and cannot buy at 100M
  params.
* **Process is a first-class result.** Nested-window probes, paired de-biased benchmark comparisons,
  pre-registered noise floors, checkpoint ladders and unattended monitoring converted four days of GPU
  time into claims that can be re-checked: every number in this document traces to a file in
  `out-*/`, `evals/*.jsonl`, `evals/arc_easy_results*/` or a `meta.pkl`.

## 10. Reproduce / file map

```bash
PY=/home/pi/venv_m6000/bin/python

# Run A (paused at iter 20,700/75,000; exact snippet incl. PID handling in out-fineweb-edu-16k/PAUSED.md)
$PY train.py config/train_fineweb_16k.py --init_from=resume

# Run B (done) / Run C (done)
$PY train.py config/train_fineweb_8k_llama_2080ti.py
$PY train.py config/train_continue_mix_2080ti.py

# mix construction (two stages) and per-domain probes
$PY data/continue-mix/prepare.py --stage tokenize
$PY data/continue-mix/prepare.py --stage mix --tokens 3000000000 --proportions 0.5,0.25,0.25

# per-domain ppl (nested windows; rows land in evals/ppl_results.jsonl)
$PY evals/eval_ppl.py --ckpt out-continue-mix-2080ti/ckpt.pt --tokens 1000000 --batch 1 \
    --label "continue run FINAL iter182000 (nested sampler)"

# ARC-Easy + before/after comparison
$PY evals/eval_arc_easy.py --ckpt out-continue-mix-2080ti/ckpt.pt --split test --mode text --shots 5 \
    --outdir evals/arc_easy_results_run_c
$PY evals/arc_debias.py --dir-a evals/arc_easy_results --dir-b evals/arc_easy_results_run_c \
    --label-a RunB --label-b RunC

# loss curves (also redrawn automatically on every checkpoint save)
$PY out-continue-mix-2080ti/plot_loss.py
```

| artifact | contents |
|---|---|
| `out-fineweb-edu-16k/` | Run A: `ckpt.pt` (iter 20,700), `train.log`, `loss_curve.png`, `PAUSED.md` (pause/resume state + exact resume snippet) |
| `out-fineweb-edu-8k-llama-2080ti/` | Run B: `ckpt.pt` (iter 134,000), `train.log`, `loss_curve.png` |
| `out-continue-mix-2080ti/` | Run C: `ckpt.pt` (iter 182,000), `train.log`, `launch.sh`, `snapshots/` (7-checkpoint ladder, 8.6 GB) |
| `evals/ppl_results.jsonl` | full per-domain ppl history; `(nested sampler)` rows are mutually comparable |
| `evals/arc_easy_results/`, `evals/arc_easy_results_run_c/` | ARC per-question records + summaries (`comparison.json` = the paired de-biased table) |
| `evals/arc_easy_report_runb.md`, `evals/arc_easy_report_run_c.md` | benchmark protocol, results, caveats |
| `data/*/prepare.py`, `data/continue-mix/meta.pkl` | corpus provenance, mix composition, token entropy |

Repo state as of Dec 4 (`git status` verified). **Committed:** `model_llama.py`, the `model.py`
long-context work, both pre-training configs, `evals/eval_arc_easy.py`, the Run B ARC report, and the
five existing case-study notes in `doc/`. **Uncommitted:** this report
(`doc/fineweb-100m-runs-report.md`), the `train.py` resume flags, the `sample.py` fix,
`config/train_continue_mix_2080ti.py`, `evals/eval_ppl.py`, `evals/arc_debias.py`,
`evals/arc_easy_report_run_c.md`, the raw ARC result JSON/JSONL for both runs, and the data
directories. Binaries (`*.bin`, `*.pkl`, `*.pt`, `*.log`) are gitignored by design, so the checkpoints
and training logs exist only on this machine's NVMe — worth remembering before any disk cleanup.

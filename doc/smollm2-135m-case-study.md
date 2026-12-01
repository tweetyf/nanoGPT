# Case Study: SmolLM2-135M / SmolLM2-135M-Instruct — recipe, data, compute, and comparison with our setup

Follow-up to `doc/smollm-135m-case-study.md` (SmolLM-135M, "v1"). Same purpose: a published
same-weight-class reference for our runs (`config/train_fineweb_8k_llama_2080ti.py`), this time
against the second-generation model and its instruct variant.

- Sources:
  - Model cards: <https://huggingface.co/HuggingFaceTB/SmolLM2-135M> and
    <https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct>
  - Paper: "SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model",
    arXiv:2502.02737 (Feb 4, 2025) — this replaces a blog post (SmolLM2 has none)
  - Official pretraining config:
    [`text/pretraining/smollm2/config_smollm2_135M.yaml`](https://github.com/huggingface/smollm/blob/main/text/pretraining/smollm2/config_smollm2_135M.yaml)
  - Post-training configs: [alignment-handbook `recipes/smollm2`](https://github.com/huggingface/alignment-handbook/tree/main/recipes/smollm2)
    (`config_smol.yaml` for 135M/360M), SFT dataset card
    [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
- Note: unlike the v1 report, most training hyperparameters below are verified against the
  **public nanotron config**, not only prose. Compute (GPU-hours) is still not disclosed; our
  FLOPs-based estimate is flagged as such.

---

## 1. Recipe summary

### Architecture (unchanged from SmolLM-135M, plus context extension)

| | SmolLM2-135M | (v1 for reference) |
|---|---|---|
| Params | 135M (134.5M) | 135M |
| Layers | 30 | 30 |
| Q heads / KV heads | 9 / 3 (GQA) | 9 / 3 |
| Embedding dim / MLP hidden | 576 / 1,536 | 576 / 1,536 |
| Embeddings | tied | tied |
| Context length | **8,192** (trained at 2,048, extended late) | 2,048 |
| RoPE θ | 1e5 in published config (10k during 2k-context training) | 10k |
| Tokenizer | same `HuggingFaceTB/cosmo2-tokenizer`, vocab 49,152 | same |
| Precision | bfloat16 | bfloat16 |
| License | Apache-2.0 | Apache-2.0 |

The paper describes the tokenizer mixture as 70% FineWeb-Edu / 15% Cosmopedia-v2 /
8% OpenWebMath / 5% StarCoderData / 2% StackOverflow. The 2k→8k extension: take an
intermediate stage-4 checkpoint (before the last 75B tokens) and continue with a mixture
containing 40% long documents (≥8k tokens: DCLM, FineWeb-Edu, books) and a much larger RoPE
base (arXiv §4.6). Same weights class and shape as v1 — **every gain in v2 comes from data and
post-training**, which is exactly the point of the paper's title ("data-centric").

### Pretraining (verified from the official nanotron config)

| | SmolLM2-135M |
|---|---|
| Data stages | **single stage** ("stable phase", one constant mixture) |
| Steps | 2,000,000 |
| Global batch | 1,048,576 tokens/step (micro-batch 8 × 2,048 × 64 GPUs, no accum) |
| Tokens seen | **≈ 2.1T** ("2T" on the card) |
| LR | 3.0e-3 (same as v1) |
| LR schedule | WSD: 2,000-step warmup → stable → linear decay over the last 400k steps (20%) |
| Optimizer | AdamW β=(0.9, 0.95), weight decay 0.01, grad clip 1.0, fp32 grad accum |
| Framework / parallelism | Nanotron, dp=64, no TP/PP |
| Hardware | 64× H100 |
| Sequence length at train time | 2,048 (8k only via the extension phase) |

Key design fact from paper §6: the 1.7B flagship used a 4-stage curriculum (0–6T web-heavy,
6–8T +math/code, 8–10T stronger math + Stack-Edu, 10–11T annealing with best math data), but
when they **re-ran the data ablations at the target training length for the small models**, a
*single-stage* mixture of consistently high-quality data beat the curriculum. Small models got:
Stack-Edu, InfiMM-WebMath, FineMath and Cosmopedia **from step 1**, no staged annealing of
sources beyond the LR decay.

### Post-training (SmolLM2-135M-Instruct)

From the alignment-handbook `config_smol.yaml` (marked "we use this script for the 135M too"):

| | SFT | DPO |
|---|---|---|
| Dataset | `HuggingFaceTB/smol-smoltalk` (460k train conversations) | `HuggingFaceH4/ultrafeedback_binarized` |
| Epochs | 2 | 2 |
| LR | 1e-3, cosine, 10% warmup | 1e-6, cosine, 10% warmup |
| Max length | 8,192 | 1,024 (prompt 512) |
| Other | FlashAttention-2, bf16 | β = 0.5 |

`smol-smoltalk` is a capacity-adapted subset of SmolTalk (5M): shorter MagPie-Ultra
conversations, no function calling, less rewriting/summarization, no advanced math.
Chat template: ChatML-style with default system prompt "You are a helpful AI assistant
named SmolLM, trained by Hugging Face". (v1's post-training, by contrast, used
WebInstructSub + StarCoder2-Self-OSS-Instruct SFT and HelpSteer DPO.)

---

## 2. Dataset: size and composition

**Tokens seen: ≈ 2.1T**, drawn from a pool HF collected/curated for the project —
"**≈ 11 trillion tokens, approximately two epochs on our collected datasets**" (paper §2),
i.e. **≈ 5.5T unique tokens** pool-wide. The 135M's 2.1T therefore corresponds to well under
one epoch over the full pool — a fundamentally different repetition regime than v1
(600B over a 252B corpus = 2.4 epochs).

Composition for the 135M (card + paper §6):

| Family | Contents |
|---|---|
| Web | FineWeb-Edu + **DCLM re-filtered with the FineWeb-Edu classifier** (drop score 0, downsample scores 1–2) — this filter was the single best recipe found in the 135M-scale ablations |
| Code | The Stack-derived **Stack-Edu** (new: Llama3-scored ≥4/5 subset of StarCoder2Data, 14 languages) + StarCoder2Data for small languages + Jupyter notebooks |
| Math | **FineMath** (new: Llama3 3-then-5-scale scored math web data) + InfiMM-WebMath |
| Synthetic | Cosmopedia v2 |

New released datasets: **FineMath**, **Stack-Edu**, **SmolTalk** (and smol-smoltalk); the
earlier `smollm-corpus` (252B) remains a separate v1 artifact. The full 11T "smollm2-corpus"
is a mixture spec pointing at public corpora + these filtered subsets, not one HF dataset.

Data findings worth stealing (from the paper's ablations):
- **FWE 60 / DCLM 40 web mix**: FineWeb-Edu wins knowledge+reasoning, DCLM wins commonsense;
  the 60/40 mix is balanced (appendix B, 350B-token ablations at 1.7B). Later stages flipped
  toward DCLM-heavy (40/60) to boost MMLU multiple-choice-format accuracy.
- **Mix a second web corpus, don't just filter one.** This is the concrete difference vs v1,
  which trained on FineWeb-Edu almost alone.
- Math: 60B tokens of OWM/InfiMM-WebMath plateaued (5 epochs / 1.5 epochs) → FineMath was
  created; FineMath 4+ showed no repetition plateau where InfiMM-WebMath 4+ did.
- Repetition policy follows Muennighoff et al. (~4–5 epoch cap per dataset) — e.g. code capped
  at ~10% of the 1.7B mixture to stay near 4 epochs over 11T.
- An emergent-ability nugget (paper §4.3): after long training, the small model crossed
  >25% on MMLU in **multiple-choice-generation format** — previously thought out of reach at
  this size. Long overtraining can install "large-model" formats.

---

## 3. Compute

Disclosed: **64× H100**, 2M steps, bf16, Nanotron. GPU-hours **not disclosed** (paper gives
only the project-level figure: the 1.7B run cost ≈ 1e23 FLOPs ≈ **$250k** of GPU compute).

Our estimate for the 135M run (not official):

- C ≈ 6·N·D = 6 × 135e6 × 2.1e12 ≈ **1.7 × 10²¹ FLOPs** (≈ 20 PFLOP-days) — 3.5× the v1 run
- At H100 bf16 peak (989 TFLOPS): 477 GPU-h at 100% MFU; realistic MFU 15–30% for a 135M model
  ⇒ ≈ **1,600–3,200 H100 GPU-hours** ⇒ **~1–2 days wall-clock on 64 GPUs**
- ≈ $3k–10k at cloud prices. Again: the data pipeline (Llama3-scored FineMath/Stack-Edu,
  DCLM re-filtering over trillions of tokens) dominated the cost, not the run.

---

## 4. Published performance

Zero-shot, lighteval (cards; base table compares against the v1 base model):

**Base models**

| Metric | SmolLM2-135M(-8k) | SmolLM-135M | Δ |
|---|---|---|---|
| HellaSwag | **42.1** | 41.2 | +0.9 |
| ARC (avg) | **43.9** | 42.4 | +1.5 |
| PIQA | 68.4 | 68.4 | 0 |
| MMLU (cloze) | **31.5** | 30.2 | +1.3 |
| CommonsenseQA | **33.9** | 32.7 | +1.2 |
| TriviaQA | 4.1 | **4.3** | −0.2 |
| Winogrande | 51.3 | 51.3 | 0 |
| OpenBookQA | **34.6** | 34.0 | +0.6 |
| GSM8K (5-shot) | **1.4** | 1.0 | +0.4 |

**Instruct models**

| Metric | SmolLM2-135M-Instruct | SmolLM-135M-Instruct | Δ |
|---|---|---|---|
| IFEval (avg prompt/inst) | **29.9** | 17.2 | +12.7 |
| MT-Bench | **19.8** | 16.8 | +3.0 |
| HellaSwag | **40.9** | 38.9 | +2.0 |
| ARC (avg) | **37.3** | 33.9 | +3.4 |
| PIQA | **66.3** | 64.0 | +2.3 |
| MMLU (cloze) | **29.3** | 28.3 | +1.0 |
| BBH (3-shot) | **28.2** | 25.2 | +3.0 |
| GSM8K (5-shot) | 1.4 | 1.4 | 0 |

Reading the tables:

- **Base gains are modest (+~1 avg) for 3.5× the tokens.** At 135M, commonsense benchmarks
  are near their capacity ceiling; TriviaQA (storable knowledge) is literally flat at ~4
  regardless of 600B vs 2.1T tokens. This is the clearest available evidence that the
  overtraining payoff at fixed tiny N saturates in *benchmark terms* well before it saturates
  in loss terms.
- **Instruct gains are large (+12.7 IFEval, +3 MT-Bench/BBH)** and come almost entirely from
  better post-training (adapted SmolTalk + UltraFeedback), not from the base model — the
  base-to-instruct benchmark drops (ARC 43.9→37.3) are the usual SFT tax, now much smaller
  than v1's.
- Caveats on comparability: numbers for the *same* v1 model differ across documents
  (HellaSwag 41.2 here vs 42.30 in the v1 blog; IFEval 17.2 here vs 22.92 in the v1 blog)
  because lighteval configs/averages changed — compare within a table, not across them.
- Still true at v2: GSM8K ≈ 1.4 means **no usable arithmetic**, whatever the pretraining math
  mixture does for the base model. Our local chat-probe benchmark of the v1 instruct
  (`doc/bench-smollm-135m-instruct-local.md`) saw exactly this failure class live.

---

## 5. Is 135M on 2.1T tokens "overfitting"? (Scaling-law analysis)

Ratios: 2.1T / 135M ≈ **15,500 tok/param ≈ 775× Chinchilla's D=20N** (v1 was ~4,400).
Repetition: <1 epoch over the ≈5.5T-token pool, per-dataset caps near Muennighoff's 4–5
epoch threshold — so **repetition is no longer the limiting factor at all** (v1: 2.4 epochs).

Same conclusion as the v1 case study, now with stronger evidence:

1. **Not overfitting**: eval scores rise monotonically through the run (paper's per-stage
   category averages climb every stage; decay phase gives the biggest single jump
   57.5→60.2 on knowledge/reasoning for the 1.7B). Overtraining under a pinned N is the
   compute-aware-scaling optimum, and HF states it explicitly ("we overtrain SmolLM2").
2. **But the marginal return per extra token at 135M is small**: v1→v2 multiplied data 3.5×
   (and improved its filtered quality) for +~1 average on the base model. Diminishing returns
   are real and steep at this capacity — the remaining headroom is *knowledge and reasoning
   depth*, which the paper itself concedes only grows with N.
3. **Where the 3.5× did pay off**: format-following abilities (MMLU multiple-choice-format
   crossing 25% — an "emergent" skill from long training), instruct behavior, GSM8K direction,
   and robustness of generation quality (visible locally: v2-model Q8 generations are markedly
   less loop-prone than v1 at the same sampling).
4. Practical implication unchanged: pin N by deployment, then buy tokens — but know that past
   ~10k tok/param you should expect quality *composition* (math/code/instruct data, mixtures)
   to matter more than token *count*.

---

## 6. Comparison with `config/train_fineweb_8k_llama_2080ti.py`

| Dimension | SmolLM2-135M | Ours (llama-100m-8k-2080ti) | Gap |
|---|---|---|---|
| Params | 135M | ~109M | same weight class |
| Shape | 30 layers × 576, GQA 9/3 | 10 layers × 768, MHA 12/12 | theirs 3× deeper |
| Context | 2k native → 8k extended | 8k from scratch | same final, cheaper route theirs |
| Tokenizer | 49,152 (corpus-matched) | GPT-2 BPE 50,257 | — |
| Corpus | ≈5.5T unique pool (FWE+DCLM+code+math, filtered) | `fineweb-edu-1m` ≈ 1.05B unique | **~5,000× unique** |
| Tokens seen | 2.1T (<1 epoch over pool; ~15,500 tok/param) | 2.2B (2.1 epochs; ~20 tok/param) | **~950×** |
| Tokens / step | 1,048,576 | 16,384 | 64× |
| LR / schedule | 3e-3, WSD, 20% decay | 6e-4, cosine, warmup 500 | — |
| Precision | bf16 | fp16 + GradScaler | equivalent |
| Total FLOPs (6ND) | ≈ 1.7e21 | ≈ 1.4e18 | **~1,200×** (v1 was ~340×) |
| Hardware | 64× H100 (est. 1.6–3.2k GPU-h, 1–2 days) | 1× RTX 2080 Ti, ~24.5 h | — |
| Instruct pipeline | SFT 460k + DPO UltraFeedback | none yet | — |
| Evaluation | zero-shot suite + IFEval/MT-Bench | val loss on fineweb-edu holdout | not directly comparable |

### Verdict

- **Same conclusion as v1, amplified**: the SmolLM2 recipe is decisively the better *model
  producer*, and the gap is almost entirely data (unique corpus ×5,000, tokens seen ×950).
  No single-GPU trick closes it.
- **The interesting new signal is what did NOT move**: 3.5× data bought ~+1 benchmark point at
  135M. For our project this cuts both ways — overtraining our 109M will help (especially
  format/robustness), but we should not expect 2.2B→20B tokens to make it *know* things;
  the biggest wins from SmolLM1→SmolLM2 were **mixture diversity** and **post-training**, not
  raw token count.
- Our design is still Chinchilla-comparable-by-construction (~20 tok/param), which remains the
  right choice for iter-for-iter baselines and wrong for best-quality.

### Transferable improvements (updated priority order, v1 list in italics where superseded)

1. **Mixture diversity over single-corpus volume**: mix a DCLM-style second web corpus with
   FineWeb-Edu (they ablated 60/40). *Refines v1's "more unique data" point: diversify while
   you scale.*
2. **Train at 2k context, extend to 8k at the end** (small LR + long-documents + big RoPE θ).
   Directly challenges our 8k-from-scratch choice: ~4× tokens/sec at 2k for the stable phase,
   extension costs ~75B tokens (a rounding error at our scale, or a few hundred M ours).
3. **WSD schedule with 20% decay** instead of cosine (now confirmed in the shipped config:
   decay starts at 80% of steps).
4. **Small amounts of math/code data from the start** for a small model (single-stage high-
   quality mix beat the 1.7B's curriculum): a few % FineMath-style + filtered code measurably
   lifts reasoning benchmarks even when GSM8K stays ~0.
5. **If we want a chat version of our checkpoint**: the 135M-class recipe is cheap and public —
   smol-smoltalk 460k, 2 epochs, LR 1e-3, then UltraFeedback DPO 2 epochs LR 1e-6 β=0.5 —
   runnable on a 2080 Ti in a few hours. Our v1-instruct local benchmark shows why the
   135M-class ceiling applies post-training too: set expectations accordingly.
6. *(carried over from v1)* deep-narrow arch + GQA; train far past Chinchilla.

---

## 7. Benchmark hooks (fill in when our run completes)

- [ ] Zero-shot eval of our checkpoint (lighteval or lm-eval-harness, cloze MMLU) against both
      generations + the v1-era baselines. Use the SmolLM2 table's setup for comparisons here.
- [ ] Add CommonsenseQA (new in the v2 suite) and GSM8K 5-shot (expect ~0 at our token count).
- [ ] If we ever SFT: reuse the 6 chat probes from `bench_api.py` + report IFEval-style format
      compliance; targets: v1-Instruct IFEval 17.2 → v2-Instruct 29.9.
- [x] Local serving: SmolLM2-135M-Instruct GGUF (Q8_0, 8k n_ctx) via our llama-swap manager →
      done 2026-12-01, results in `doc/bench-smollm2-135m-instruct-local.md`: ~153 tok/s decode
      (identical to v1, as predicted), TTFT 195 ms, n_ctx confirmed 8192; instruction-following
      still fails 5/6 local probes at both temp=0.7 and greedy (IFEval-29.9-class behavior).

| Metric | SmolLM2-135M | SmolLM-135M | GPT2-137M | Ours @2.2B tok | Ours @ extended |
|---|---|---|---|---|---|
| HellaSwag | 42.1 | 41.2 | 29.76 | _tbd_ | _tbd_ |
| ARC (avg) | 43.9 | 42.4 | 31.09 | _tbd_ | _tbd_ |
| PIQA | 68.4 | 68.4 | 62.51 | _tbd_ | _tbd_ |
| MMLU (cloze) | 31.5 | 30.2 | 26.29 | _tbd_ | _tbd_ |
| CommonsenseQA | 33.9 | 32.7 | _tbd_ | _tbd_ | _tbd_ |
| TriviaQA | 4.1 | 4.3 | 0.49 | _tbd_ | _tbd_ |
| Winogrande | 51.3 | 51.3 | 49.72 | _tbd_ | _tbd_ |
| OpenBookQA | 34.6 | 34.0 | 29.40 | _tbd_ | _tbd_ |
| GSM8K (5-shot) | 1.4 | 1.0 | _tbd_ | _tbd_ | _tbd_ |

GPT2 column from the v1 blog table (different lighteval setup — see §4 caveat).

### Related local documents

- `doc/smollm-135m-case-study.md` — v1 case study (600B-token run)
- `doc/bench-smollm-135m-local.md` — local serving bench, v1 **base**
- `doc/bench-smollm-135m-instruct-local.md` — local serving bench, v1 **instruct**
  (instruction-following failures documented live; IFEval 17.2 context)

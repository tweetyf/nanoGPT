# ARC-Easy report — Run B checkpoint (llama-style, 109M)

**Date:** 2026-12-02 · **Evaluated by:** `evals/eval_arc_easy.py` (likelihood scoring, base model)
**Checkpoint:** `out-fineweb-edu-8k-llama-2080ti/ckpt.pt` — llama arch (RoPE + RMSNorm + SwiGLU),
109.39M params, `block_size` 8192, finished iter **134,000** (≈2.20B tokens = 2.13 epochs of
fineweb-edu-1m; final val 3.4284, best val 3.3079 @126,600).
**Hardware:** RTX 2080 Ti (`cuda:0`), fp16, no grad — the M6000's Run A was untouched.

## 1. Benchmark & protocol

ARC-Easy (AI2 Reasoning Challenge): elementary-school science multiple choice
(3–5 options; 2,365 of 2,376 test questions have 4). Random-guess accuracy ≈ **25%**.
Labels in the raw data are `A–E` or `1–4` depending on the source item; both handled.

Run B is a **base model** (pretrained only, no SFT), so it is scored by likelihood rather
than generation, GPT-3-style:

```
Question: {question}
Choices:
(A) …
(B) …
Answer:            ← score the continuation here, argmax over the choices
```

* **letter mode** — score the single token `" A"`/`" B"`/… right after `Answer:`
  (the Open-LLM-Leaderboard-style signal; target is 1 token, so no normalization issues).
* **text mode** — score the full choice text `" <choice>"` (summed log-prob); tests whether the
  model has any *content* preference even if it can't map to answer letters.
* **shots** — 0 or 5 exemplars prepended, taken deterministically from the ARC-Easy *train*
  split (first 5 four-choice items). Tokenizer: GPT-2 BPE (same as training).
* Batches are right-padded, which is exactly faithful here: causal attention never reads
  right padding and RoPE encodes only relative positions.

## 2. Results

| split | mode | shots | n | accuracy | chance | Δ vs chance | free-form compliance |
|---|---|---:|---:|---:|---:|---:|---:|
| test | letter | 0 | 2,376 | 25.21% | 25.0% | +0.2 pts | 13.6% |
| test | letter | 5 | 2,376 | 25.76% | 25.0% | +0.8 pts | 57.6% |
| **test** | **text** | **5** | 2,376 | **33.16%** | 25.0% | **+8.2 pts** | — |
| test | text | 0 | 2,376 | 31.31% | 25.0% | +6.3 pts | — |
| validation | letter | 0 | 570 | 27.37% | 25.0% | +2.4 pts | 14.0% |
| validation | letter | 5 | 570 | 26.49% | 25.0% | +1.5 pts | 60.4% |
| **validation** | **text** | **5** | 570 | **35.26%** | 25.0% | **+10.3 pts** | — |
| validation | text | 0 | 570 | 34.04% | 25.0% | +9.0 pts | — |

Binomial significance (test, n=2,376): **text 5-shot z ≈ +9.2**, text 0-shot z ≈ +7.1,
letter 5-shot z ≈ +0.9. The text-mode edge over chance is unambiguous; the letter-mode one is noise.

Diagnostics:
* **Answer-letter bias kills letter mode.** 0-shot letter mode predicted `"A"` on
  **2,262/2,376** questions; 5-shot only reduced this to 1,924. A base model never trained on
  "…Answer: X" supervision just likes `A` (an artifact of it being the most common list token
  in web text). With gold answers ~25% each, an all-A predictor scores ~24% — exactly what we see.
* **Text mode is nearly balanced** (A 1,179 / B 395 / C 373 / D 332 / #1-4 97 predicted) — the
  model's choice-text plausibility judgment is what actually carries the signal.
* **Compliance** (model's unconstrained top-1 token is *any* answer letter): 14% → 58% when
  going 0→5-shot. Five examples teach the format, but not which letter to pick.
* Validation ≈ test everywhere (±2 pts), so the numbers are stable, not split luck.

## 3. Context / how good is this?

For **letter-style, uncalibrated** scoring on ARC-Easy, small public base models are ~chance
below the ~400M-param / ~300B-token scale (e.g. Pythia-160M ≈25–27%; Pythia-1.4B ≈33–34%;
Llama-2-7B ≈53%; GPT-3 175B ≈75%). Our 109M model trained on 2.2B tokens lands exactly where
its scale says it should: **no usable letter selection, weak-but-real content signal**.
(Caveat: leaderboard figures use calibration + different preprocessing; treat cross-family
comparisons as indicative only.)

## 4. Caveats

1. Text mode uses the **summed** (not per-token-averaged) choice log-prob, so longer choices
   are mildly penalized; with 4 short choices per question this mostly cancels, but it is a bias.
2. No **calibration** (harness-style context/prompt control, which typically adds a few points
   and de-biases letters).
3. GPT-2 BPE on science text; fine, but not the model's fault if numbers/units tokenize oddly.
4. 5-shot exemplars are fixed (deterministic); we didn't sweep exemplar choice, which can move
   sub-1B models by ±2–3 points.

## 5. Takeaways & next steps

* **Verdict: ~chance-level on ARC-Easy overall; a genuine +8–10 pt content signal exists in
  text-plausibility form.** This is what 109M params + 2.2B fineweb tokens buys; it is a
  knowledge/format task well above this scale. Don't read it as an arch failure — the same
  script on any ~100M model would print the same thing.
* If we want this number to become meaningful: (a) score a **letter-mode-calibrated** variant,
  (b) run the same eval on **Run A's final checkpoint** in ~11 days for an apples-to-apples
  arch comparison, (c) only after **SFT on QA/MMLU-style templates** would generation-based
  ARC scoring say anything interesting.

## 6. Reproduce

```bash
/home/pi/venv_m6000/bin/python evals/eval_arc_easy.py \
    --ckpt out-fineweb-edu-8k-llama-2080ti/ckpt.pt \
    --split test --mode text --shots 5          # also: --mode letter, --shots 0
```
Dataset: `data/arc-easy/{train,validation,test}.parquet` (allenai/ai2_arc, ARC-Easy config).
Raw results: `evals/arc_easy_results/{split}_{mode}_shots{k}_{summary.json,predictions.jsonl}`.

> **Follow-up (Dec 4):** the Run C continue-pretraining checkpoint was scored with this same harness
> and compared before/after — see `evals/arc_easy_report_run_c.md` and `evals/arc_debias.py`. Headline:
> raw ARC accuracy slipped 1–3 pts, but after removing the answer-letter prior the two checkpoints are
> indistinguishable (−0.25 pts, p = 0.84), i.e. the domain shift cost style, not knowledge.

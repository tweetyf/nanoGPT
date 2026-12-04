# ARC-Easy report — Run C checkpoint (continued pre-training) vs Run B

**Date:** 2026-12-04 · **Evaluated by:** `evals/eval_arc_easy.py` (likelihood scoring, base model),
compared by `evals/arc_debias.py`
**Checkpoint:** `out-continue-mix-2080ti/ckpt.pt` — llama arch (RoPE + RMSNorm + SwiGLU), 109.39M
params, `block_size` 8192, **iter 182,000** of the 183,360-iter continue-pretraining run (the final
1,360 iters were never saved: nanoGPT only writes on an eval step and 183,360 is not a multiple of
`eval_interval`).
**Baseline:** `out-fineweb-edu-8k-llama-2080ti/ckpt.pt` (Run B, iter 134,000) — *the exact weights Run
C started from*, so this is a true before/after on the same architecture and tokenizer.
**Hardware:** RTX 2080 Ti (`cuda:0`), fp16, no grad. Whole 8-cell sweep took ~50 s of GPU.

Run C added **3.004B tokens** on a 50% CC-Youtube-transcripts / 25% TinyStories / 25% fineweb-edu
replay mix at lr 6e-5 → 6e-6. Per-domain ppl before → after (1M-token nested windows,
`evals/ppl_results.jsonl`):

| domain | Run B (start) | Run C (iter 182,000) | change |
|---|---:|---:|---:|
| youtube | 41.86 | 31.70 | −24.3% |
| tinystories | 18.56 | 3.73 | −79.9% |
| fineweb-edu (replayed) | 28.50 | 34.08 | **+19.6%** (peak +30% at iter ~18k, healed as lr decayed) |

ARC-Easy is a *third*, untouched domain, so it answers the question the ppl table cannot: did the
fineweb damage cost **usable knowledge**, or only generic web-style modelling?

## 1. Results — raw and answer-label de-biased

Accuracy, chance ≈ 25%. `deb` = argmax over `[logp(choice) − dataset-mean logp(that label)]`, i.e.
the answer-letter prior removed (`evals/arc_debias.py`). `p` = McNemar exact sign test on the paired
per-question correctness — legitimate here because both checkpoints saw byte-identical prompts, only
the weights differ.

| split / mode / shots | Run B raw | Run C raw | Δ raw | p raw | Run B deb | Run C deb | Δ deb | p deb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| test / text / 5 | 33.16% | 31.94% | −1.22 | 0.24 | **33.71%** | **33.46%** | **−0.25** | 0.84 |
| test / text / 0 | 31.31% | 29.63% | −1.68 | 0.062 | 33.67% | 32.95% | −0.72 | 0.52 |
| validation / text / 5 | 35.26% | 33.33% | −1.93 | 0.38 | 35.26% | 35.09% | −0.17 | 1.0 |
| validation / text / 0 | 34.04% | 31.05% | −2.99 | 0.11 | 35.09% | 35.26% | +0.17 | 1.0 |
| test / letter / 5 | 25.76% | 25.17% | −0.59 | 0.33 | 24.62% | 26.43% | +1.81 | 0.088 |
| test / letter / 0 | 25.21% | 25.04% | −0.17 | 0.13 | 25.13% | 24.12% | −1.01 | 0.32 |
| validation / letter / 5 | 26.49% | 27.54% | +1.05 | 0.50 | 27.19% | 24.21% | −2.98 | 0.17 |
| validation / letter / 0 | 27.37% | 27.37% | +0.00 | 1.0 | 23.86% | 21.75% | −2.11 | 0.36 |

## 2. Verdicts

1. **Continue-pretraining did not improve ARC-Easy.** Every text-mode cell moved *down* on raw
   accuracy (−1.2 to −3.0 pts), but no cell is individually significant and letter mode is a coin
   flip either way. Domain adaptation bought two new domains, not this one.
2. **The apparent regression is entirely an answer-label prior shift, not knowledge loss.** Run C
   picks "(A)" on **55.3%** of test questions vs Run B's **49.6%** (text 5-shot; 67.0% vs 64.3% at
   0-shot). Paired by gold label:

   | gold label | n | Run-B-only correct | Run-C-only correct | Δ |
   |---|---:|---:|---:|---:|
   | A | 570 | 81 | 97 | **+2.81 pts** |
   | not A | 1,806 | 211 | 166 | **−2.49 pts** |

   Run C gained on the 24% of items whose answer is A and lost on the 76% whose answer is not —
   the signature of a stronger first-option prior, not of forgotten science. Remove the prior and
   the gap collapses to **−0.25 pts (p = 0.84)** on test 5-shot, and to ±0.7 pts across all four
   text cells. **De-biased, the two checkpoints are indistinguishable: the knowledge survived the
   3B-token domain shift.**
3. **So the +19.6% fineweb ppl damage is mostly style, not facts.** ARC-Easy text mode is a
   content-plausibility probe on expository science text — the domain the replay was meant to
   protect — and it moved by ~0.2 pts after de-biasing. Whatever the replay mix gave up, it was
   not measurable world knowledge at this scale.
4. **Format learning is real and easy to miss.** Free-form compliance (the model's unconstrained
   top-1 token is *an* answer letter) went **57.6% → 85.9%** at 5-shot, and 13.6% → 13.3% at 0-shot
   — the conversational/dialogue-heavy mix taught the `Answer: X` template almost perfectly, while
   letter *selection* stayed at chance (25.2% / 25.8% raw, 24–26% de-biased). Format ≠ knowledge at
   109M, exactly as the Run B report predicted.
5. De-biasing also fixes the predicted-label histogram: raw Run C text 5-shot predicts
   A 1,315 / B 330 / C 307 / D 327; de-biased it predicts D 620 / C 587 / B 568 / A 504 (gold:
   A 570 / B 563 / C 610 / D 535). The de-biased number is the one worth quoting as "accuracy".

## 3. Honest uncertainty

* Single checkpoint, and it is iter 182,000 rather than the nominal 183,360 — the missing 0.7% at
  lr ≈ 6e-6 is noise, but it is not literally the end-of-run model.
* The de-biasing prior is estimated in-sample on the split being scored. It is applied identically to
  both checkpoints, which is what makes the paired comparison fair; it is not AI2-style
  calibration-by-choice (no permutation of choice order, no prompt control), and no length
  normalisation of choice text is applied — both are known to move sub-1B models by 1–3 pts.
* Text-mode deltas under ~1 pt are inside the test↔validation spread (±2 pts), which is why the
  de-biased deltas (−0.25 / −0.72 / −0.17 / +0.17) should be read as "zero" and the letter-mode
  wobbles (+1.81 / −2.98) as noise too.
* 5-shot exemplars are the same fixed 5 items for both runs; no exemplar sweep.
* n=2,376 test: binomial σ ≈ 0.9 pts, so anything under ~2 pts is one-sigma territory regardless of
  the McNemar p-values.
* **Run A is not in this comparison** — its 16k GPT-2 baseline is parked at iter 20,700 and needs
  ~10.6 more days of M6000 time.

## 4. Reproduce

```bash
# the 8 cells (Run B's baseline already lives in evals/arc_easy_results/, hence the separate --outdir)
for split in test validation; do for mode in letter text; do for k in 0 5; do
  /home/pi/venv_m6000/bin/python evals/eval_arc_easy.py \
      --ckpt out-continue-mix-2080ti/ckpt.pt --split $split --mode $mode --shots $k \
      --outdir evals/arc_easy_results_run_c
done; done; done

# paired before/after, raw + prior-de-biased, with McNemar exact tests
/home/pi/venv_m6000/bin/python evals/arc_debias.py \
    --dir-a evals/arc_easy_results --dir-b evals/arc_easy_results_run_c \
    --label-a RunB --label-b RunC --out evals/arc_easy_results_run_c/comparison.json
```

Raw per-question records: `evals/arc_easy_results_run_c/{split}_{mode}_shots{k}_{summary.json,predictions.jsonl}`,
aggregated comparison: `evals/arc_easy_results_run_c/comparison.json`.

## 5. Next steps this suggests

* Score **Run A's final checkpoint** with the same two scripts (its 16k context needs the letter/text
  prompts re-run, but the harness is arch-agnostic) — that is the arch comparison, and the de-biasing
  step matters even more there because GPT-2's absolute-position training may bias it differently.
* If letter selection is ever wanted, it needs **SFT on QA/`Answer: X` templates**, not more PT:
  Run C shows PT alone gets the format to 86% and the choice to chance.
* The **50%-replay counterfactual** is still the experiment that would price the +19.6% fineweb ppl.
  ARC now says the price was not knowledge, so the counterfactual is about style/ppl, not capability —
  which lowers its value a little and is worth knowing before spending 2 GPU-days on it.

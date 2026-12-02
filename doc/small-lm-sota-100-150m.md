# SOTA survey: the best ~100–150M language models (snapshot 2026-12-01)

Companion to `doc/smollm-135m-case-study.md` and `doc/smollm2-135m-case-study.md`.
Question: what is the current best-performing model in the 100M–150M class, and what recipes/papers
produce it?

- Primary source: [Open SLM Leaderboard](https://huggingface.co/spaces/AxiomicLabs/Open_SLM_Leaderboard)
  — the only active leaderboard dedicated to sub-400M models (run by Axiomic Labs; see caveats §5).
  Rankings below reconstructed from the leaderboard's own `MODELS` array (fetched 2026-12-01).
- Model cards: opencerebral/Boris-2(-Think), MinimaLabs/KLM-1.6, AxiomicLabs/GPT-X3-150M,
  tiiuae/Falcon-H1-Tiny-*, facebook/MobileLLM-R1-*.
- All arXiv IDs in §4 were individually verified against arxiv.org today.

## 1. How the leaderboard scores (and why SmolLM2 looks different here)

Open SLM "Intelligence Index" (II) =
`(N(HellaSwag,25) + N(mean(ARC-Easy, ARC-Challenge),25) + N(PIQA,50) + 0.65·N(ArithMark-3,25)) / 3.65`,
with `N(v,c) = 100·(v−c)/(100−c)` (chance-normalized). Harness: lm-eval 0.4.12, zero-shot, acc_norm.
Note this suite ≠ HF's card suite: SmolLM2-135M scores HellaSwag 43.22 here vs 42.1 on its card
(lighteval), and its card average (≈39.5 on 8 tasks incl. MMLU-cloze/TriviaQA) is not comparable to II.

## 2. Current standings, 90–160M (December 1, 2026)

| Model | Params | II↑ | HellaSwag | ARC-E | ARC-C | PIQA | ArithMark-3 | Added |
|---|---|---|---|---|---|---|---|---|
| **Boris-2-Think** (OpenCerebral) | 143.7M | **36.19**¹ | 50.13 | 63.93 | 34.81 | 72.31 | 49.8 | 2026-11-23 |
| **Boris-2** (OpenCerebral, base) | 143.7M | **34.34**¹ | 50.27 | 59.76 | 32.00 | 72.85 | 45.9 | 2026-11-20 |
| **KLM-1.6** (MinimaLabs, base) | 99.0M | 33.95 | 45.28 | 61.07 | 33.53 | 70.18 | 55.9 | 2026-11-09 |
| GPT-X3-150M (Axiomic Labs, base) | 149M | 33.05 | 46.16 | 59.64 | 31.31 | 71.33 | 50.9 | 2026-10-07 |
| KLM-1.5 | 99.0M | 30.26 | 43.74 | 59.68 | 32.68 | 68.55 | 48.2 | 2026-10-22 |
| BananaMind-2.5-Pro | 139M | 28.98 | 44.60 | 62.79 | 31.96 | 69.02 | 38.6 | 2026-11-08 |
| Sol Pro (Sol Intelligence) | 138M | 28.60 | 46.74 | 54.00 | 31.83 | 71.00 | 36.0 | — |
| Rose-1.5-Pro (GODELEV) | 148.8M | 28.27 | 43.92 | 58.29 | 30.72 | 69.48 | 40.0 | 2026-10-27 |
| cagliostro-v3.5 (Bench Labs) | 146.4M | 27.49 | 43.41 | 53.75 | 29.35 | 68.06 | 45.3 | 2026-10-05 |
| **SmolLM2-135M** (HF, base) | 135M | 27.13 | 43.22 | 58.63 | 29.69 | 68.44 | 39.2 | 2026-05-27 |
| GPT-2 (124M) (OpenAI) | 124M | 13.58 | 31.26 | — | — | 62.08 | 35.7 | 2026-05-27 |

¹ computed from leaderboard's current rows; the cards themselves list 34.19 and 36.05 (ArithMark-3
rows drifted ~0.7pt between card and leaderboard). Single-checkpoint noise is ±0.8 II by the authors'
own estimate — treat ranks 1–2 as a statistical tie.

**Verdict:** as of today the class leader is **OpenCerebral Boris-2 / Boris-2-Think (143.7M)**, with
**MinimaLabs KLM-1.6 (99M)** effectively tied and holding the <100M crown. SmolLM2-135M — the model we
use as reference — has slipped to ~10th in this specific ranking.

Establishment labs in/near the class (not or only partially on this community leaderboard):

- **Falcon-H1-Tiny** family (TII, Jan 2026, 90M–0.6B, parallel Mamba+Transformer hybrid). Claims SOTA
  at each size; key ideas below. <https://huggingface.co/spaces/tiiuae/tiny-h1-blogpost>
- **OLMicro 275M** (Ai2, Nov 2026) — just above this class, but the first mainstream *research
  institute* entry in years: a fully open five-size suite (275M–2.7B) with every checkpoint + optimizer
  state, public data order, and 64k context. On OlmoBaseEval it beats SmolLM2-135M (27.4 vs 18.3) and
  SmolLM2-360M/Gemma 3 270M at 2–12× less 6ND compute. Case study:
  `doc/olmicro-275m-case-study.md`.
- **MobileLLM-R1-140M** (Meta, Sep 2025): on the leaderboard only 24.64 as a *base* model, but its
  R1-style reasoning distillation gives GSM8K ≈16 vs SmolLM2's ≈1.4 — best pure-math model at this size.
  Successor **MobileLLM-R2** released Nov 2026 (reasoning→agents).
- **LFM2.5-230M-Base** (Liquid AI): 230M, just above the class; II 23.96 — weaker than the leaders
  despite 2× params.

## 3. The recipes

### 3.1 Boris-2 (OpenCerebral) — class leader, trained on ONE V100

| | |
|---|---|
| Arch | 31 layers × 512, MHA 8×64, SwiGLU 1664, vocab 32,768, ctx 2,048, RoPE θ=1e4 |
| Two nonstandard components | **Canon layers**: causal 3-tap depthwise conv over fused QKV (mixes 2 previous positions pre-attention); **exact n-gram table**: 211k bigrams + 23k trigrams → learned rank-64 vector added to residual before block 2 (15M of the 143.7M params) |
| Tokens | **200B** main + two tiny final LR-anneal stages (30M @ 0.1×LR, 10M @ 0.02×LR) |
| Hardware | **1× V100 32GB**, ~59.5k tok/s (hand-written Volta kernels) ≈ **~930 GPU-hours total** |
| Batch | 524,288 tok/step → doubled to 1,048,576 after 170B (pilot-validated) |
| Optimizer | **Muon** (matrices) + AdamW (embeddings, n-gram table, norms, conv) |
| Schedule | warmup → constant to 174B → **1−√t decay** over last 26B |
| Data | ~90% **NVIDIA ClimbMix** (law-optimized mixture) + FineMath → UltraData-Math L3; decay mix ramps in Cosmopedia tutorials + MetaMathQA/Orca-Math/Calc word problems; last 3.5B shifts to a math-heavy final mix |
| Hygiene | 13-gram decontamination of every source vs eval splits (except ClimbMix itself); honest disclosure that ~10 final-stage candidates were tried and the best-scoring released ("part of the margin may be selection on noise") |
| Think variant | SFT 2 epochs on **OpenThink** (42k synthetic self-consistency-checked reasoning traces, median 115 tok) on 1 V100 for **~5 minutes** → +4.2 ARC-E, +2.8 ARC-C, +4.1 ArithMark at 144M |

### 3.2 KLM-1.6 (MinimaLabs) — best <100M, most exotic arch

- Hybrid **Gated DeltaNet-2 + full attention 3:1**, 24 layers × 512, QK-norm + output gate,
  n-gram memory (125k bigram + 38k trigram vectors), SwiGLU, tied **4,100-token vocab** (!), ctx 2,048.
- 3 stages: **Token-Superposition warm-up** (each position = mean of 7 consecutive tokens, predict the
  next 7 as a bag → 128B tokens of ClimbMix covered for ~18B of compute) → 80B stable NTP →
  **100B-token 1−√t decay** (the 1.5→1.6 delta: just a longer decay).
- Optimizer: **MuonEq-R lr 0.01** (matrices) + AdamW 3e-3 (emb/norms/gates), bf16.
- Data: ClimbMix, TxT360-v2, UltraX, Dolma/Dolmino QA+TinyMATH, Cosmopedia, OpenMathInstruct-2,
  DCLM filtered for physical commonsense (ATOMIC/CREAK/GLUCOSE-style), Pretrain-Behaviors rewrites.
- Also uses "Block Attention Residuals" (arXiv:2603.15031) for the residual stream.
- Released `KLM-1.6-Chat` (Nov 28) as instruct variant.

### 3.3 GPT-X3-150M (Axiomic Labs) — leaderboard host's own entry

- "TX5": 24 layers × 576, **GDN2:GQA 3:1** hybrid, gated GQA with QK-offset-RMSNorm + output gate,
  RoPE on 32/64 dims, SwiGLU ×2.75, tied **65,536 vocab (LFM2.5 tokenizer)**, rope θ=1e5.
- **75B compute tokens** total (~187.5B raw): first 30% of the run uses 6-token **TST** superposition,
  rest standard NTP — i.e. beats SmolLM2's card-era metrics on **27× fewer tokens**.
- **Fixed 9-source mixture from step 0** — explicit finding: *"small models struggle to adapt to data
  changes"*, so no curriculum. Mix: ClimbMix 43%, TxT360-v2 40%, UltraData-Math 10%, +code/OMI/SFT-ish
  small shares.
- Muon 0.02 (Nesterov, 5 Newton-Schulz) + AdamW 1.5e-3; WSD-ish: warmup 2k, constant to 82.5%,
  **1−√t cooldown**; batch 524,288; 2,048 seq.
- Hardware: **2× RTX 3080 Ti, ~330 h** (consumer hardware!).
- Cross-generation ablation summary (X1→X2.5→X3): bigger vocab, hybrid layers, fixed mix, TST, Muon
  were the wins; "XSA" attention variant was found redundant.

### 3.4 Falcon-H1-Tiny (TII) — the establishment recipe at 90M

- Parallel Mamba-SSM + Transformer hybrid heads (Falcon-H1 architecture), 15 variants
  (English/multilingual/coder/tool-calling/reasoning), 90M–0.6B.
- **Memorization-window-guided multi-epoch training**: they measure how far back the model still
  learns from tokens (the "memorization window") and deliberately run *multiple epochs* inside it
  instead of paying for unique data past it — the most direct published treatment of the
  epochs-vs-uniqueness question we hit in both case studies.
- **Anti-curriculum learning** (hard/noisy data late instead of easy→hard), plus **Muon with
  learnable LR multipliers (LRM)** → up to +20% relative on standard benchmarks.
- 90M-Coder trained ~315B tokens; 0.6B-Reasoning pretraining directly on CoT traces claims SOTA on
  AIME24/25 & MATH500 *for its size*.

## 4. Papers worth reading (all IDs verified 2026-12-01)

| arXiv | Title | Why it matters here |
|---|---|---|
| 2605.06546 | Efficient Pre-Training with Token Superposition | the TST trick behind KLM-1.6 and GPT-X3: ~4–7× effective data coverage in a warm-up phase |
| 2502.16982 | Muon is Scalable for LLM Training | the optimizer shared by every model above (matrices→Muon, embeddings/norms→AdamW) |
| 2504.13161 | Nemotron-CLIMB: Clustering-based Iterative Data Mixture Bootstrapping | ClimbMix — the data mixture nearly all the leaders train on; mixture selected by scaling-law search |
| 2509.24945 | MobileLLM-R1: Exploring the Limits of Sub-Billion Language Model Reasoners | Meta's fully-open recipe for 128–950M reasoners; best GSM8K at 140M |
| 2611.39870 | MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents | Nov 2026 successor |
| 2511.23404 | LFM2 Technical Report | Liquid AI's on-device hybrid (LFM2.5-230M); tokenizer + eval setup reused by GPT-X3 |
| 2507.22448 | Falcon-H1: A Family of Hybrid-Head Language Models | base arch for Falcon-H1-Tiny (+ tiny blogpost space for the 90M recipes) |
| 2405.18392 | Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations | the formal result behind "train far past Chinchilla at fixed N with WSD/decay" (SmolLM2's stated basis). *Correction: in chat I earlier cited Snell-style arXiv:2211.05102 for this — that ID is actually Pope et al., "Efficiently Scaling Transformer Inference"; this row is the right reference.* |
| 2611.03590 | A Scaling Theory of Multi-Epoch Pretraining: Late-Time Overfitting and Ensembling | Nov 2026 theory of when multi-epoch pretraining breaks — directly relevant to our repeated-data regime |

## 5. Caveats before trusting this table

1. The leaderboard is curated by **Axiomic Labs**, whose own models are ranked in it. Independent
   confirmation exists (KLM-1.6's numbers come from MinimaLabs' own card; Boris from OpenCerebral's),
   and the cards are unusually honest about noise/selection — but there is no neutral referee.
2. Base and instruct/distilled models are mixed in one ranking (Boris-2-Think is an SFT model; its
   headline gains come from 42k SFT rows, not pretraining).
3. Single-seed, narrow suite (5 tasks). SmolLM2-135M remains far better than these models on breadth:
   8k context, Apache-2.0 + proven instruct pipeline (IFEval 29.9), multilingual tokenizer, production
   GGUF/transformers support. Several leaderboard entrants are hobbyist releases with custom
   `trust_remote_code` modeling files and no llama.cpp path (KLM explicitly: "runs on CPU… no extra
   packages"; no GGUFs).
4. Numbers here ≠ HF-card numbers (different harness); never compare across tables (same warning as
   `doc/smollm2-135m-case-study.md` §4).

## 6. What this means for our runs (`config/train_fineweb_8k_llama_2080ti.py`)

1. **SmolLM2-135M is no longer the ceiling; ~30–200B tokens is the new recipe envelope.** The class
   leaders all run 75–200B tokens on 1–2 consumer/prosumer GPUs for days — *not* 2T. Our 109M run at
   2.2B tokens is still ~35–90× short of SOTA-class token counts, but the target is much closer than
   the SmolLM2 story implied.
2. **Adoption checklist extracted from the three winning recipes** (near-unanimous):
   - Muon for 2D matrices + AdamW (lr~1e-3) for embeddings/norms/gates — biggest single upgrade over
     our plain AdamW 6e-4; works at our scale;
   - WSD-style schedule with **1−√t decay** (not cosine), decay over ~13–20% of tokens, batch
     doubling late if a pilot says so;
   - **Fixed high-quality mixture from step 0** (no curriculum) for ≤150M models — GPT-X3's explicit
     ablation conclusion; ours is currently single-corpus FineWeb-Edu;
   - Short (2k) context throughout; long-context only if the deployment needs it;
   - Cheap wins with papers behind them: token-superposition warm-up, n-gram/exact-lookup memory or a
     3-tap depthwise conv on QKV (Boris "Canon") for extra quality at fixed params;
   - Final-stage "dessert" annealing with a few % of math word problems (MetaMathQA/Orca-Math-style) —
     nearly all of Boris-2's measurable late gain was ArithMark +3.1.
3. **Post-training lesson**: 5 minutes of SFT on 42k verified short reasoning traces on one V100 moved
   ARC/arith by 3–4 points. If we ever SFT our checkpoint, the OpenThink dataset
   (`slmconsortium/OpenThink`) + their published hyperparams is the cheapest known path.
4. If we benchmark our checkpoint, evaluate on the Open SLM suite (lm-eval 0.4.12, acc_norm, zero-shot
   + ArithMark-3 script) so our numbers land directly on this table instead of the HF-card one —
   this supersedes the lighteval plan in `doc/smollm2-135m-case-study.md` §7.

### Related documents

- `doc/smollm-135m-case-study.md` — v1 reference run (600B tokens)
- `doc/smollm2-135m-case-study.md` — v2 reference run (2.1T tokens)
- `doc/bench-smollm2-135m-instruct-local.md` — local serving of SmolLM2-135M-Instruct
- `doc/consumer-hardware-training-landscape.md` — why this class is community-led; what else is
  still trained on consumer hardware

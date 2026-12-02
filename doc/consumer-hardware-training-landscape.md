# Who still trains models on consumer hardware — and why (snapshot 2026-12-01)

Companion to `doc/small-lm-sota-100-150m.md` (which showed the 100–150M LM class is now won by
community labs on hobby hardware). This doc answers the broader question: **what classes of models
are still *trained* (not just run) on consumer hardware in 2026, and what do those classes have in
common?**

Two related survey notes from the same discussion are folded in: §1 (mainstream labs' exit from
sub-400M) and §5 (implications for our own runs).

## 1. Background: why the sub-400M class was left to the community

Mostly true that mainstream labs abandoned sub-400M LMs:

- **Gone:** OpenAI, Anthropic, xAI, Mistral have shipped nothing near this size since ~2024.
  Google stepped out too — after **Gemma 3 270M** (Mar 2025), the 2026 edge release (Gemma 4 E2B/E4B)
  is "effective 2B"; HF's SmolLM line jumped *up* (SmolLM3 is 3B).
- **Still there, as niches not leaderboard races:** TII (Falcon-H1-Tiny, Jan 2026, 90M — education/
  multilingual, not on the Open SLM board), Meta (MobileLLM-R1/R2 on-device research track),
  Liquid AI (LFM2.5 — the company *is* on-device inference), Apple/Qualcomm (mostly unpublished).
- **Consequence:** the *competitive* frontier at 90–150M is community-run (Axiomic, MinimaLabs,
  OpenCerebral, BananaMind…) on a community leaderboard.

**Exception worth flagging:** in Nov 2026 **Ai2** (a nonprofit research institute, not a frontier API
lab) released **Olmicro**, a fully open 275M–2.7B suite with one recipe, all checkpoints + optimizer
states, public data order, and 64k context. It is research infrastructure, not a product — but it
shows the sub-400M regime is still scientifically alive at institutions. The 275M was trained on
32×H100 (~1 day); it beats SmolLM2-135M/360M and Gemma 3 270M on OlmoBaseEval at 2–12× less 6ND
compute. Details: `doc/olmicro-275m-case-study.md`.

Why it happened:

1. **No revenue at the bottom.** Model value tracks capability; small models are only bought when
   *deployment forces them* (RAM, power, offline, privacy, cost at volume). That force acts on
   device makers, not API sellers. A public 135M model only cannibalizes a lab's premium endpoint;
   internal small needs (speculative-decoding drafts, routers, judges) stay internal.
2. **Quality floor is brutal.** Our own SmolLM2-135M-Instruct bench (`doc/bench-smollm2-135m-instruct-local.md`)
   fails 5/6 trivial instruction probes at greedy. Below ~1B, "best-in-class" is a marketing dead end
   — hence the community board's chance-normalized Index + ArithMark (raw scores cluster near floor).
3. **Research taste moved to test-time compute** (RL, reasoning distill, tools). Sub-400M models are
   too weak to benefit reliably, so the mainstream "small" frontier migrated to 0.6–4B
   (Phi-4-mini, Gemma 3n, Qwen3-0.6B) where thinking pays.
4. **The recipe commoditized** (ClimbMix, Muon, WSD/1−√t decay, token superposition, lm-eval harness):
   winning costs ~300–1,000 GPU-hours. When entry cost is weekend-scale with no moat, a hobbyist
   iterating weekly beats a corporate lab in legal review — and nobody's career advances on a 135M model.

## 2. Tier 1 — trained from scratch on 1–2 consumer GPUs

Viable whenever the model is small *by design*, public data exists, and evaluation is cheap:

| Class | Examples (2025–26) | Notes |
|---|---|---|
| **Small LMs <200M** | the whole [Open SLM Leaderboard](https://huggingface.co/spaces/AxiomicLabs/Open_SLM_Leaderboard) class: Boris-2 (1× V100, ~930 GPU-h), GPT-X3-150M (2× RTX 3080 Ti, ~330 h) | see `doc/small-lm-sota-100-150m.md` |
| **Game/self-play agents** | [KataGo](https://katagotraining.org/), [Leela Chess Zero](https://lczero.org/contribute/) — trained by thousands of volunteer consumer GPUs (incl. free Colab K80s) | the one class where community training reaches world-class level: self-play = free unlimited data, and frontier labs don't compete here |
| **Small TTS** | Kokoro (82M, community-built, CPU inference), Piper voices, Gradium Phonon-31M | whole-model training fits hobby compute; per-voice fine-tunes trivial |
| **3D neural rendering** | every NeRF / Gaussian-splatting scene | training a model *is* the normal consumer workflow — one GPU per scene by definition |
| **Narrow vision** | Ultralytics YOLO detectors/segmenters (single-4090 defaults), PaddleOCR/DocTR fine-tunes, Real-ESRGAN upscalers, industrial anomaly detection | the quiet workhorse of applied ML; never needed clusters |
| **Embeddings / rerankers / draft models** | sentence-transformers training runs, domain MTEB entrants, small speculative-decoding drafts | mostly invisible infrastructure, single-GPU by construction |

## 3. Tier 2 — post-training mid-size open models (biggest tier by volume)

Where most "training" on Earth now happens on consumer cards:

- **LoRA/QLoRA on 24 GB cards** — 7B full-quality LoRAs, ~13–32B with QLoRA.
  [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) supports GTX 1070 → H100;
  the 24 GB 3090/4090 is the de-facto standard rig. The entire Civitai ecosystem is this tier's output.
- **Video-model LoRAs** — the 2026 extension: LTX-2.5 video LoRAs train at ~12 GB peak VRAM
  ([Unsloth docs](https://unsloth.ai/docs/basics/fine-tune-video-models-with-lora)).
- **RL post-training at home** — GRPO/RLVR on small reasoning models runs on a consumer GPU
  (TRL/Unsloth one-click; study: [arXiv:2503.16219](https://arxiv.org/abs/2503.16219) "RL for
  Reasoning in Small LLMs", 1.5B). The OpenThink-style SFT in `doc/small-lm-sota-100-150m.md` §3.1
  (5 min on one V100 → +3–4 pts ARC/arith) belongs here.
- **ASR fine-tunes** — Whisper fine-tuning for low-resource languages: a decade-long staple of
  single-GPU research.
- **Robotics policies** — [SmolVLA (450M)](https://arxiv.org/abs/2506.01844) is explicitly
  "designed to be trained on a single GPU" (~4 h per fine-tune per LeRobot docs) on community
  LeRobot data — the robotics analogue of nanoGPT.
- **Music/audio** — Stable Audio 3 small ([card](https://huggingface.co/stabilityai/stable-audio-3-small-music):
  runs on consumer-grade hardware); ACE-Step / YuE / DiffRhythm fine-tunes on 24 GB cards.

## 4. Tier 3 — one-node "prosumer" (4–8× H100/A100, adjacent to consumer)

HF's [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
(214 pages, Oct 2025) documents a full world-class 3B LLM pipeline on a **single node** — the
explicit message being "you are 8 GPUs from competitive." Cloud, not living-room, but one machine.

## 5. What the surviving classes have in common

1. **The moat is data, not compute** — your robot demos, your language, your voice, your factory
   defects. No frontier lab has them, so no lab can outspend you where it counts.
2. **Evaluation is cheap and unambiguous** — Elo, WER, mAP, a public leaderboard run.
3. **A public foundation exists (or none is needed)** — you train only the delta.
4. **The product constraint *is* the model constraint** — on-device TTS/robotics/small-LM must be
   tiny, so training stays accessible. Frontier labs abandoned these niches; communities filled them
   (same mechanism as §1).

**Genuinely gone from consumer hardware:** foundation-scale pretraining (≳1B params at competitive
quality), image/video *base* models (SD-class ≈ 10²–10³ H100-months), and large-scale online RL on
≥30B models.

## 6. Implications for our runs

- Our `config/train_fineweb_8k_llama_2080ti.py` run is squarely in Tier 1 class A — the only
  from-scratch class where a single 2080 Ti-class card is in the same hardware league as current
  winners (GPT-X3: 2× RTX 3080 Ti).
- The cheapest proven next step after pretraining is Tier 2: a short SFT pass on verified reasoning
  traces (`slmconsortium/OpenThink`, minutes on one GPU) — bigger measured benchmark delta per GPU-hour
  than anything in the pretraining recipe list.
- Evaluation stays in the community lane too: lm-eval 0.4.12 suite (see
  `doc/small-lm-sota-100-150m.md` §6.4) so results land on the same public table.

### Related documents

- `doc/small-lm-sota-100-150m.md` — SOTA survey of the 100–150M class + recipes + papers
- `doc/smollm-135m-case-study.md`, `doc/smollm2-135m-case-study.md` — reference runs
- `doc/bench-smollm2-135m-instruct-local.md` — local capability bench (the quality-floor evidence)
- `doc/olmicro-275m-case-study.md` — Ai2's fully open 275M–2.7B testbed (Nov 2026)

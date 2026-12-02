"""
ARC-Easy (AI2 Reasoning Challenge, elementary-science multiple choice) for a
nanoGPT checkpoint: base-model, few-shot, likelihood scoring.

Protocol
--------
Prompt template per question (Open-LLM-Leaderboard style, made of k-shot
exemplars from the ARC-Easy TRAIN split + the question under test):

    Question: {question}
    Choices:
    (A) {choice_a}
    (B) {choice_b}
    ...
    Answer:

The model is a pretrained base model (no SFT), so instead of generating we
score the single-token continuation " <letter>" (GPT-2 BPE ids 319..323) at
the position right after "Answer:" and take argmax over the letters present
in that question. Target is one token, so no length normalization needed.

Right-padding is safe here: causal attention never reads padding to the
right of a real token, and RoPE only cares about relative positions, so the
real-token logits are identical to the unpadded case. We replicate
GPT.forward's trunk and apply lm_head only at each row's last real position.

Usage
-----
  /home/pi/venv_m6000/bin/python evals/eval_arc_easy.py \
      --ckpt out-fineweb-edu-8k-llama-2080ti/ckpt.pt --split test --shots 5

Outputs go to evals/arc_easy_results/: one JSONL of per-question records and
a summary JSON per (split, shots) combo.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import tiktoken

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = "llama" if "rope_theta" in ckpt["model_args"] else "gpt2"
    Mod = None
    if arch == "llama":
        from model_llama import GPT as Mod, GPTConfig
    else:
        from model import GPT as Mod, GPTConfig
    model = Mod(GPTConfig(**ckpt["model_args"]))
    model.load_state_dict(ckpt["model"])
    model = model.eval().half().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, arch, ckpt


@torch.no_grad()
def trunk(model, idx):
    """Replicates model.forward up to (and excluding) lm_head. Faithful for
    right-padded batches: causal attention never reads right padding, and RoPE
    only encodes relative positions."""
    b, t = idx.size()
    cos = model.rope_cos[:t].view(1, 1, t, -1)
    sin = model.rope_sin[:t].view(1, 1, t, -1)
    x = model.transformer.wte(idx)
    for block in model.transformer.h:
        x = block(x, cos, sin)
    return model.transformer.norm_f(x)


@torch.no_grad()
def last_pos_logits(model, idx, lengths):
    x = trunk(model, idx)
    h = x[torch.arange(idx.size(0), device=idx.device), lengths - 1, :]
    return model.lm_head(h)


def fmt_example(q, texts, labels, answer=None):
    lines = [f"Question: {q}", "Choices:"]
    lines += [f"({lab}) {txt}" for lab, txt in zip(labels, texts)]
    lines.append(f"Answer: {answer}" if answer is not None else "Answer:")
    return "\n".join(lines)


def build_prompts(rows, shots_rows, enc):
    """Returns list of dicts with prompt token ids (ending at 'Answer:'),
    label list, gold letter."""
    shot_blocks = [fmt_example(r["question"], r["texts"], r["labels"], r["answer"]) + "\n\n"
                   for r in shots_rows]
    prefix = "".join(shot_blocks)
    out = []
    for r in rows:
        prompt = prefix + fmt_example(r["question"], r["texts"], r["labels"])
        out.append(dict(id=r["id"], toks=enc.encode(prompt), labels=r["labels"],
                        texts=r["texts"], gold=r["answer"]))
    return out


def read_split(path):
    df = pd.read_parquet(path)
    rows = []
    for _, r in df.iterrows():
        rows.append(dict(id=str(r["id"]),
                         question=str(r["question"]),
                         texts=[str(t) for t in r["choices"]["text"]],
                         labels=[str(l) for l in r["choices"]["label"]],
                         answer=str(r["answerKey"])))
    return rows


def make_batch(items, toks_key, device):
    L = max(len(it[toks_key]) for it in items)
    input_ids = torch.zeros(len(items), L, dtype=torch.long)  # right pad with id 0
    lengths = torch.tensor([len(it[toks_key]) for it in items], dtype=torch.long)
    for j, it in enumerate(items):
        input_ids[j, :len(it[toks_key])] = torch.tensor(it[toks_key])
    return input_ids.to(device), lengths.to(device)


@torch.no_grad()
def score_letter(model, prompts, enc, args, device):
    letter_ids = {lab: enc.encode(f" {lab}")[0] for lab in {l for p in prompts for l in p["labels"]}}
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]["toks"]))
    preds = []
    t0 = time.time()
    for s in range(0, len(order), args.batch):
        batch_idx = order[s:s + args.batch]
        items = [prompts[i] for i in batch_idx]
        input_ids, lengths = make_batch(items, "toks", device)
        logits = last_pos_logits(model, input_ids, lengths)
        lp = torch.log_softmax(logits.float(), dim=-1)
        for j, it in enumerate(items):
            choice_lp = {lab: float(lp[j, letter_ids[lab]]) for lab in it["labels"]}
            pred = max(choice_lp, key=choice_lp.get)
            top_id = int(lp[j].argmax())
            preds.append(dict(id=it["id"], gold=it["gold"], pred=pred, correct=pred == it["gold"],
                              n_choices=len(it["labels"]),
                              choice_logp={k: round(v, 4) for k, v in choice_lp.items()},
                              top_token=enc.decode([top_id]), top_is_choice=enc.decode([top_id]).strip() in it["labels"]))
        if (s // args.batch) % 20 == 0:
            print(f"  {s + len(items)}/{len(order)}  {time.time()-t0:.1f}s", flush=True)
    compliance = float(np.mean([p["top_is_choice"] for p in preds]))
    return preds, compliance


@torch.no_grad()
def score_text(model, prompts, enc, args, device):
    """Score = sum of log P(choice_text tokens) right after 'Answer:'. The prompt trunk
    runs once per (question, choice) pair - no KV cache - but texts are short."""
    pairs = []  # (q_idx, label, full_toks, plen, n_tgt)
    for qi, it in enumerate(prompts):
        for lab, txt in zip(it["labels"], it["texts"]):
            tgt = enc.encode(" " + txt)
            pairs.append([qi, lab, it["toks"] + tgt, len(it["toks"]), len(tgt)])
    pairs.sort(key=lambda p: len(p[2]))
    scores = {}
    t0 = time.time()
    for s in range(0, len(pairs), args.batch):
        bch = pairs[s:s + args.batch]
        padded = [dict(t=p[2]) for p in bch]
        input_ids, _ = make_batch(padded, "t", device)
        x = trunk(model, input_ids)
        rows, cols, targets = [], [], []
        for j, (qi, lab, toks, plen, n_tgt) in enumerate(bch):
            for k in range(n_tgt):
                rows.append(j); cols.append(plen - 1 + k); targets.append(toks[plen + k])
        h = x[torch.tensor(rows, device=device), torch.tensor(cols, device=device), :]
        logits = model.lm_head(h)
        lp = torch.log_softmax(logits.float(), dim=-1)
        tgt_lp = lp[torch.arange(len(targets)), torch.tensor(targets, device=device)]
        i = 0
        for qi, lab, toks, plen, n_tgt in bch:
            scores[(qi, lab)] = float(tgt_lp[i:i + n_tgt].sum()); i += n_tgt
        if (s // args.batch) % 100 == 0:
            print(f"  {s + len(bch)}/{len(pairs)}  {time.time()-t0:.1f}s", flush=True)
    preds = []
    for qi, it in enumerate(prompts):
        choice_lp = {lab: scores[(qi, lab)] for lab in it["labels"]}
        pred = max(choice_lp, key=choice_lp.get)
        preds.append(dict(id=it["id"], gold=it["gold"], pred=pred, correct=pred == it["gold"],
                          n_choices=len(it["labels"]),
                          choice_logp={k: round(v, 4) for k, v in choice_lp.items()},
                          top_token=None, top_is_choice=None))
    return preds, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default=os.path.join(REPO, "data", "arc-easy"))
    ap.add_argument("--split", default="test", choices=["test", "validation", "train"])
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--outdir", default=os.path.join(REPO, "evals", "arc_easy_results"))
    ap.add_argument("--mode", default="letter", choices=["letter", "text"],
                    help="letter: score ' <label>' continuation; text: score the full choice text")
    ap.add_argument("--print-sample", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    enc = tiktoken.get_encoding("gpt2")
    rows = read_split(os.path.join(args.data_dir, f"{args.split}.parquet"))
    # ARC labels are A-E or 1-5 depending on the source question; score " <label>"
    letter_ids = {}
    all_labels = {lab for r in rows for lab in r["labels"]}
    for lab in sorted(all_labels):
        toks = enc.encode(f" {lab}")
        assert len(toks) == 1, f"' {lab}' is not a single token: {toks}"
        letter_ids[lab] = toks[0]
    pool = read_split(os.path.join(args.data_dir, "train.parquet"))
    # deterministic exemplars: first k train questions that have exactly 4 choices
    shots_rows = [r for r in pool if len(r["labels"]) == 4][:args.shots]
    if args.limit:
        rows = rows[:args.limit]

    model, arch, ckpt = load_model(args.ckpt, device)
    print(f"ckpt iter_num={ckpt.get('iter_num')} arch={arch} | "
          f"split={args.split} n={len(rows)} shots={args.shots}")

    prompts = build_prompts(rows, shots_rows, enc)
    t0 = time.time()
    if args.mode == "letter":
        preds, compliance = score_letter(model, prompts, enc, args, device)
    else:
        preds, compliance = score_text(model, prompts, enc, args, device)

    acc = np.mean([p["correct"] for p in preds])
    chance = float(np.mean([1.0 / p["n_choices"] for p in preds]))
    n_by = {}
    for p in preds:
        n_by.setdefault(p["n_choices"], []).append(p["correct"])
    summary = dict(ckpt=os.path.basename(args.ckpt), ckpt_iter=ckpt.get("iter_num"), arch=arch,
                   split=args.split, shots=args.shots, n=len(preds),
                   accuracy=round(float(acc), 4), chance=round(chance, 4),
                   free_form_compliance=(round(compliance, 4) if compliance is not None else None),
                   pred_letter_hist={l: sum(1 for p in preds if p["pred"] == l) for l in sorted(all_labels)},
                   gold_letter_hist={l: sum(1 for p in preds if p["gold"] == l) for l in sorted(all_labels)},
                   by_n_choices={str(k): dict(n=len(v), acc=round(float(np.mean(v)), 4))
                                 for k, v in sorted(n_by.items())},
                   elapsed_s=round(time.time() - t0, 1))
    os.makedirs(args.outdir, exist_ok=True)
    stem = f"{args.split}_{args.mode}_shots{args.shots}"
    with open(os.path.join(args.outdir, stem + "_predictions.jsonl"), "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    with open(os.path.join(args.outdir, stem + "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    if args.print_sample:
        print("\n--- example prompt (first question) ---")
        print(enc.decode(prompts[0]["toks"]))
        print(f"--- gold: {preds[0]['gold']} pred: {preds[0]['pred']} "
              f"logps: {preds[0]['choice_logp']}")


if __name__ == "__main__":
    main()

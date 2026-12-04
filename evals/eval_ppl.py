"""
Per-domain perplexity for a nanoGPT checkpoint.

The continue-mix corpus (data/continue-mix) holds a validation slice per source pool in
data/continue-mix/probes/{youtube,tinystories,fineweb}.bin. Scoring the SAME bins with a
checkpoint before and after continued pre-training separates two things that otherwise
get conflated: how much the model improved on the new domains, and how much it forgot
about fineweb-edu (the old domain).

Tokens are scored in non-overlapping block_size windows drawn from a fixed seeded
sample per bin, so two checkpoints always see identical data. lm_head + cross-entropy
are computed in position chunks so the 50k-vocab logits never blow up an 11 GB card.

Usage
-----
  /home/pi/venv_m6000/bin/python evals/eval_ppl.py \
      --ckpt out-fineweb-edu-8k-llama-2080ti/ckpt.pt            # all three probes
  ... --probes fineweb --tokens 400000                          # one domain, cheaper
  ... --bins data/continue-mix/val.bin --label mix              # an arbitrary bin

Results are appended to evals/ppl_results.jsonl (one JSON line per bin per run).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from eval_arc_easy import load_model  # noqa: E402  (shared checkpoint loader)

PROBE_DIR = os.path.join(REPO, 'data', 'continue-mix', 'probes')


@torch.no_grad()
def trunk(model, idx):
    """All-position hidden states, bypassing GPT.forward's last-position-only lm_head."""
    b, t = idx.size()
    if hasattr(model, 'rope_cos'):  # llama arch: RoPE, no position table
        cos = model.rope_cos[:t].view(1, 1, t, -1)
        sin = model.rope_sin[:t].view(1, 1, t, -1)
        x = model.transformer.wte(idx)
        for block in model.transformer.h:
            x = block(x, cos, sin)
    else:  # gpt2 arch: learned position embeddings
        x = model.transformer.wte(idx) + model.transformer.wpe(idx)
        for block in model.transformer.h:
            x = block(x)
    return model.transformer.norm_f(x)


@torch.no_grad()
def score_bin(model, tokens, n_tokens, batch, device, seed=1337, pos_chunk=512):
    """Mean next-token NLL over non-overlapping block_size windows of `tokens`."""
    block = model.config.block_size
    usable = (len(tokens) - 1) // block
    assert usable >= 1, f"bin too short: {len(tokens)} tokens for block_size {block}"
    n_windows = max(int(n_tokens) // block, 1)
    rng = np.random.default_rng(seed)
    # permutation prefix instead of rng.choice(size=n): the window set for a smaller
    # --tokens is then an exact subset of a larger one, so measurements taken with
    # different budgets stay comparable (and any ckpt is scored on identical windows)
    starts = np.sort(rng.permutation(usable)[:min(n_windows, usable)])
    nll_sum = 0.0
    n_seen = 0
    t0 = time.time()
    for s in range(0, len(starts), batch):
        idx = starts[s:s + batch]
        x = np.stack([tokens[i:i + block].astype(np.int64) for i in idx])
        y = np.stack([tokens[i + 1:i + 1 + block].astype(np.int64) for i in idx])
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        h = trunk(model, x)
        for c in range(0, block, pos_chunk):
            logits = model.lm_head(h[:, c:c + pos_chunk])
            tgt = y[:, c:c + pos_chunk]
            nll_sum += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(),
                                             tgt.reshape(-1), reduction='sum').item())
            n_seen += tgt.numel()
        if (s // batch) % 20 == 0:
            print(f"  {n_seen/1e6:.2f}M tok  {time.time()-t0:.0f}s  "
                  f"ppl {np.exp(nll_sum/max(n_seen,1)):.3f}", flush=True)
    return nll_sum / n_seen, n_seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--probes', default='youtube,tinystories,fineweb')
    ap.add_argument('--bins', default='', help='instead of --probes: comma-separated bin paths')
    ap.add_argument('--label', default='')
    ap.add_argument('--tokens', type=int, default=1_000_000, help='tokens to score per bin')
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(REPO, 'evals', 'ppl_results.jsonl'))
    args = ap.parse_args()

    if args.bins:
        items = [(os.path.splitext(os.path.basename(p))[0], p) for p in args.bins.split(',')]
    else:
        items = [(n, os.path.join(PROBE_DIR, f'{n}.bin')) for n in args.probes.split(',')]

    device = torch.device(args.device)
    model, arch, ckpt = load_model(args.ckpt, device)
    print(f"ckpt {args.ckpt}\n  iter_num={ckpt.get('iter_num')} arch={arch} "
          f"block_size={model.config.block_size} best_val_loss={ckpt.get('best_val_loss')}")

    rows = []
    for name, path in items:
        tokens = np.memmap(path, dtype=np.uint16, mode='r')
        nll, n = score_bin(model, tokens, args.tokens, args.batch, device)
        row = dict(ckpt=os.path.abspath(args.ckpt), ckpt_iter=ckpt.get('iter_num'),
                   arch=arch, label=args.label or '', probe=name, bin=os.path.abspath(path),
                   n_tokens=n, block_size=model.config.block_size,
                   loss=round(nll, 4), ppl=round(float(np.exp(nll)), 4))
        rows.append(row)
        print(f"  {name:<12} loss {nll:.4f}  ppl {np.exp(nll):8.3f}  ({n/1e6:.2f}M tokens)")
        with open(args.out, 'a') as f:
            f.write(json.dumps(row) + '\n')
    print(f"appended {len(rows)} rows to {args.out}")


if __name__ == '__main__':
    main()

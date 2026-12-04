"""Plot the loss curve from out-continue-mix-2080ti/train.log (Python: venv_m6000).
Run:  /home/pi/venv_m6000/bin/python out-continue-mix-2080ti/plot_loss.py
Output: out-continue-mix-2080ti/loss_curve.png

This is the continued pre-training run: it starts from the Run B (fineweb-edu) weights,
so iteration numbers count tokens seen AFTER the switch, not the model's whole life.
"""
import re
import math
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOG = 'out-continue-mix-2080ti/train.log'
CFG = 'config/train_continue_mix_2080ti.py'
OUT = 'out-continue-mix-2080ti/loss_curve.png'

# ---- parse the log ----
iters, trloss = [], []
evit, eval_val = [], []
best_iter, best_val = None, float('inf')
for line in open(LOG):
    m = re.match(r'iter (\d+): loss ([\d.]+), time', line)
    if m:
        iters.append(int(m.group(1)))
        trloss.append(float(m.group(2)))
    m = re.match(r'step (\d+): train loss ([\d.]+), val loss ([\d.]+)', line)
    if m:
        evit.append(int(m.group(1)))
        eval_val.append(float(m.group(3)))
        if float(m.group(3)) < best_val:
            best_val, best_iter = float(m.group(3)), int(m.group(1))
iters, trloss = np.array(iters), np.array(trloss)
evit, eval_val = np.array(evit), np.array(eval_val)
print('parsed %d train iters, %d eval points' % (len(iters), len(evit)))
if len(iters) == 0 or len(evit) == 0:
    # the very first eval happens before any "iter" line is logged: nothing to draw yet
    print('not enough data yet, skipping the chart')
    raise SystemExit(0)
print('best val loss: %.4f at iter %s (final step val %.4f)' % (best_val, best_iter, eval_val[-1]))

# ---- corpus token entropy: an information-theoretic lower bound for the val loss ----
meta = pickle.load(open('data/continue-mix/meta.pkl', 'rb'))
entropy = meta['entropy']
print('corpus token entropy: %.4f nats/token' % entropy)

# ---- plot ----
# read the batch shape from the config so the epoch axis stays in sync
# (an optimizer step covers grad_accum micro-steps, so count those too)
_cfg = {}
exec(open(CFG).read(), _cfg)
tok_per_iter = _cfg['batch_size'] * _cfg['block_size'] * _cfg['gradient_accumulation_steps']
iters_per_epoch = meta['n_train_tokens'] / tok_per_iter
# adaptive smoothing window: never wider than the data itself (early iters)
w = min(50, max(1, len(trloss)))
train_smooth = np.convolve(trloss, np.ones(w) / w, mode='same')

fig, ax = plt.subplots(figsize=(10.5, 6.2))
ax.plot(iters, trloss, color='#a8c4d8', alpha=0.45, lw=0.9, label='train loss (per iter)')
ax.plot(iters, train_smooth, color='#2f6f9e', lw=1.4, label='train loss (%d-iter avg)' % w)
ax.plot(evit, eval_val, color='#123f63', lw=1.6, label='val loss (every %d iters)' % _cfg['eval_interval'])
ax.axhline(entropy, color='#666', ls='--', lw=1.1,
           label='token entropy %.2f nats (frequency only, no context)' % entropy)
guess = math.log(meta['vocab_size'])
ax.axhline(guess, color='#b0b0b0', ls=':', lw=1.2,
           label="random guess: ln(%d) = %.2f nats (uniform over vocab)" % (meta['vocab_size'], guess))
if best_iter:
    ax.annotate('best checkpoint\n(%.3f)' % best_val,
                xy=(best_iter, best_val), xytext=(best_iter * 0.72, best_val + 0.15),
                arrowprops=dict(arrowstyle='-|>', color='#7a3410', lw=1.1),
                color='#7a3410', fontsize=10)
ax.axvspan(0, _cfg['warmup_iters'], color='orange', alpha=0.12,
           label='warmup (first %d iters)' % _cfg['warmup_iters'])

ax.set_xlabel('iteration since the continue-pretrain switch  (1 mix epoch = %d iters = %d tokens)'
              % (round(iters_per_epoch), meta['n_train_tokens']))
ax.set_ylabel('loss (nats per token)')
ax.set_title('Continued pre-training of the Run B llama 109M model: 50%% YouTube transcripts / '
             '25%% TinyStories / 25%% fineweb-edu replay\n'
             '(GPT-2 BPE, 8k context, lr %s decaying to %s, weights-only resume from iter 134000)'
             % (_cfg['learning_rate'], _cfg['min_lr']))
ax.legend(fontsize=9.5, loc='upper left')

# secondary top axis: epochs of the mix (ticks every 0.25 epoch)
ax2 = ax.twiny()
tick_eps = [iters_per_epoch * i / 4 for i in range(0, int(4 * iters[-1] / iters_per_epoch) + 1)]
tick_eps = [t for t in tick_eps if t <= iters[-1]]
ax2.set_xticks(tick_eps)
ax2.set_xticklabels([f'{t / iters_per_epoch:.2f}' for t in tick_eps], fontsize=9)
ax2.set_xlabel('epoch of the mix')
ax2.set_yticklabels([])
ax2.grid(False)

fig.tight_layout()
fig.savefig(OUT, dpi=150, bbox_inches='tight')
print('saved ' + OUT)

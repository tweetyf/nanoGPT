"""Plot the loss curve from out-chinese-char/train.log (Python: venv_m6000).
Run:  /home/pi/venv_m6000/bin/python out-chinese-char/plot_loss.py
Output: out-chinese-char/loss_curve.png
"""
import re
import math
import pickle
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LOG = 'out-chinese-char/train.log'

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
print('best val loss: %.4f at iter %s (final step val %.4f)' % (best_val, best_iter, eval_val[-1]))

# ---- corpus entropy: an information-theoretic lower bound for the val loss ----
meta = pickle.load(open('data/chinese_char/meta.pkl', 'rb'))
toi = meta['stoi']
text = ''
for p in ['data/chinese/hlm_refined.txt', 'data/chinese/WhatsApp_chat_log.txt']:
    text += open(p).read()
text = ''.join(c for c in text if c == '\n' or c.isprintable())
cnt = Counter(c for c in text if c in toi)
p = np.array([v / cnt.total() for v in cnt.values()])
entropy = -float(np.sum(p * np.log(p)))
print('corpus entropy: %.4f nats/char' % entropy)

# ---- plot ----
tok_per_iter = 64 * 256
iters_per_epoch = 1475475.0 / tok_per_iter
train_smooth = np.convolve(trloss, np.ones(25) / 25, mode='same')

fig, ax = plt.subplots(figsize=(10.5, 6.2))
ax.plot(iters, trloss, color='#a8c8d8', alpha=0.45, lw=0.9, label='train loss (per iter)')
ax.plot(iters, train_smooth, color='#4c8db0', lw=1.4, label='train loss (25-iter avg)')
ax.plot(evit, eval_val, color='#1f4e79', lw=1.6, label='val loss (every 25 iters)')
ax.axhline(entropy, color='#666', ls='--', lw=1.1,
           label='character entropy %.2f nats (frequency only, no context)' % entropy)
guess = math.log(2048)
ax.axhline(guess, color='#b0b0b0', ls=':', lw=1.2,
           label="random guess: ln(2048) = %.2f nats (uniform over vocab)" % guess)
ax.annotate('best checkpoint\n(%.3f)' % best_val,
            xy=(best_iter, best_val), xytext=(best_iter - 450, best_val + 0.18),
            arrowprops=dict(arrowstyle='-|>', color='#e64b35', lw=1.1),
            color='#e64b35', fontsize=10)
ax.axvspan(0, 50, color='orange', alpha=0.12, label='warmup (first 50 iters)')

ax.set_xlabel('training iteration  (1 epoch = %d iters = 16,384 tokens)' % round(iters_per_epoch))
ax.set_ylabel('loss (nats per character)')
ax.set_title('Fine-tuning the 65-char Shakespeare model to speak Chinese\n'
             '(2,048-char vocab, d=384, 6 layers, lr 3e-4, 4,000 iters)')
ax.legend(fontsize=9.5, loc='upper left')

# secondary top axis: epochs
ax2 = ax.twiny()
n_eps = range(0, 51)
tick_eps = [iters_per_epoch * i for i in range(0, 51, 5)]
tick_eps = [t for t in tick_eps if t <= len(iters)]
ax2.set_xticks(tick_eps)
ax2.set_xticklabels([str(int(t / iters_per_epoch)) for t in tick_eps], fontsize=9)
ax2.set_xlabel('epoch')
ax2.set_yticklabels([])
ax2.grid(False)

fig.tight_layout()
fig.savefig('out-chinese-char/loss_curve.png', dpi=150, bbox_inches='tight')
print('saved out-chinese-char/loss_curve.png')

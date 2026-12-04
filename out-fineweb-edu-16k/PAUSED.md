# Run A (GPT-2 baseline, 16k context, Quadro M6000) — PAUSED (2nd time)

Paused on purpose on **Dec 4 2026 12:07:58 EST** by `kill -TERM -2768224` (the process *group*: the
run was started with `setsid`, so PID == PGID and this also reaped any helpers). The M6000 released
immediately (11 MiB / 0%). Not a crash — the log ends at a normal `iter 20780:` line.

## State at this pause

| | |
|---|---|
| checkpoint | `out-fineweb-edu-16k/ckpt.pt`, **iter_num = 20,700** of 75,000 (27.6%), saved 11:44:46 EST |
| loss at pause | step 20,700 eval: train 4.1823, val 4.0767 |
| best val seen | **4.0594** (also what `ckpt.pt` stores in `best_val_loss`) |
| last 10 evals | mean **4.1162**, vs 4.1330 for the previous 10 → still improving ~0.02 nats / 1,000 iters |
| work lost | **80 iters (~22 min)** — logged up to iter 20,780, checkpoint at 20,700 (`eval_interval = 100`, `always_save_checkpoint = True`) |
| throughput | 16.0–16.3 s/iter; **16.91 s/iter amortized** including the ~104 s eval+save+plot every 100 iters |
| params | **121,975,296** (the 16k `wpe` table alone is 12.58M; Run B at 8k is 109.39M, so A-vs-B is matched on tokens, not parameters) |
| remaining | **54,300 iters = 10.6 days** of M6000 time. If restarted Dec 5 09:00 EST → ends ~Dec 15 ~21:30 EST |

## Pause/resume history

| | |
|---|---|
| started | Nov 30, from scratch |
| pause #1 | Dec 2 ~19:15 EST at iter 17,600 (val 4.2255, best 4.1363) |
| resume #1 | Dec 3 **21:09:28** EST (`===== RESUMED =====` marker in `train.log`), PID 2768224 |
| pause #2 | Dec 4 12:07:58 EST at iter 20,700 (val 4.0767, best 4.0594) |

The Dec 3 resume verified cleanly: it re-loaded iter 17,600, re-evaluated to 4.1815 (vs 4.2255
pre-pause — same weights, 10-batch eval noise), and continued the cosine schedule at the right LR.

## Resume

```bash
cd /home/pi/projects/nanoGPT
echo "" >> out-fineweb-edu-16k/train.log
echo "===== RESUMED $(date) after pause (see PAUSED.md) =====" >> out-fineweb-edu-16k/train.log
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup \
  /home/pi/venv_m6000/bin/python -u train.py config/train_fineweb_16k.py \
  --init_from=resume >> out-fineweb-edu-16k/train.log 2>&1 < /dev/null &
sleep 2
pgrep -f "venv_m6000/bin/python -u train.py config/train_fineweb_16k.py" > out-fineweb-edu-16k/train.pid
cat out-fineweb-edu-16k/train.pid
```

Use `pgrep`, not `$!`: `setsid nohup` means `$!` is the wrapper's PID, which is what happened during
the Dec 3 resume (harmless, but `kill -TERM -$PID` then hits the wrong process group).

`--init_from=resume` loads model + optimizer + `iter_num` + `best_val_loss`, so the cosine LR
schedule continues from iter 20,700. Do **not** use `resume_weights_only` here — that is the
continue-pretraining knob and would restart the schedule from max LR. Appending (`>>`) keeps one
continuous `train.log` for `plot_loss.py`.

Known rough edge on resume: the fp16 `GradScaler` state is not stored in the checkpoint, so the loss
scale restarts at its default. The first handful of steps may be skipped as inf/NaN-grad or show one
fat loss spike in the chart; it settles on its own (the Dec 3 resume showed no skip storm at all).

Caveat, same as Run B: `ckpt.pt` is overwritten at **every** eval (`always_save_checkpoint = True`),
so it holds the *latest* weights, not the best-val ones. The 4.0594 model is not separately saved.
This is symmetric with Run B and Run C, so the fixed-budget A-vs-B comparison stays fair.

Nothing else in the repo was touched: `data/fineweb-edu-1m/` bins are unchanged, and the model
class, config and dataset are exactly what produced the checkpoint. Disk is not a concern while
paused or running (111 GB free; the 1.4 GB `ckpt.pt` is replaced in place).

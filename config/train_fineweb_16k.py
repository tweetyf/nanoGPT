# train a ~100M-param model from scratch on Fineweb-Edu-1M with a 16k context
# corpus: data/fineweb-edu-1m (1M English docs, GPT-2 BPE),
#         prepared in place: data/fineweb-edu-1m/{train.bin, val.bin, meta.pkl}
#
# Why the chunked-attention knobs below:
#   The M6000 is Maxwell (sm_52), where torch's fused "efficient attention"
#   backward kernel is ~O(T^2) slow.  Its backward takes 1.6s at T=4096, 6.8s
#   at T=8192, and trips the driver's ~10s kernel timeout at T>=12288 (memory
#   is only ~0.14 GiB, so it is pure kernel speed, not OOM).  Flash attention
#   has no sm_52 kernel and the MATH backend materialises the full T x T matrix
#   (~52 GiB at T=16384 -> OOM).
#   Fix: compute attention in query chunks with cuBLAS matmuls (numerically
#   identical), chunk the cross-entropy to bound its fp32 upcast, and
#   gradient-checkpoint the attention so the per-chunk activations do not
#   accumulate across the 10 layers.
#
# run:
#   /home/pi/venv_m6000/bin/python train.py config/train_fineweb_16k.py > out-fineweb-edu-16k/train.log 2>&1
out_dir = 'out-fineweb-edu-16k'
eval_interval = 100
log_interval = 10
eval_iters = 10
wandb_log = False
wandb_project = 'fineweb-edu'
wandb_run_name = 'scratch-100m-16k'

dataset = 'fineweb-edu-1m'
init_from = 'scratch'

# 16k context, one sequence per step (memory-bound by the 50k-vocab logits)
gradient_accumulation_steps = 1
batch_size = 1
block_size = 16384
attn_chunk = 1024   # causal attention query-chunk size (cuBLAS matmuls)
ce_chunk = 2048     # cross-entropy token-chunk size (bounds fp32 logits upcast)
grad_ckpt = True    # recompute attention in backward (keeps memory ~19 GiB)

# ~100M-param model: GPT-2 style, 10 layers x 768 hidden, 12 heads
n_layer = 10
n_head = 12
n_embd = 768
dropout = 0.0  # for pretraining 0 is good
bias = False

# GPT-2 pretraining recipe
learning_rate = 6e-4
max_iters = 75000  # ~1.2 epochs over the 1.03B-token train split (16,384 tok/iter)
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

decay_lr = True
warmup_iters = 500
lr_decay_iters = 75000
min_lr = 6e-5

# M6000 is Maxwell: float16 is the safe fast dtype (no native bf16)
dtype = 'float16'

# redraw loss_curve.png every time a checkpoint is saved
plot_on_checkpoint = True
plot_script = 'out-fineweb-edu-16k/plot_loss.py'

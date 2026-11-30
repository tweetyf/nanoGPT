# RTX 2080 Ti run: llama-style arch (RoPE + RMSNorm + SwiGLU), ~109M params,
# 8k context, "modern settings" (fused attention, fp16 + GradScaler, torch.compile,
# whole-block activation checkpointing). Corpus: data/fineweb-edu-1m.
#
# Why 8k here and 16k on the M6000:
#   * 16k does NOT fit in 11 GB even at 50M params -- the 8192x50257 lm_head logits
#     and their gradients dominate, and shrinking the model does not shrink them.
#   * at 8k the fused sm_75 attention kernels are perfectly fast (the 16k pathology
#     was a long-sequence kernel-timeout problem on Maxwell sm_52), so the chunked
#     attention / attention-only checkpointing machinery is not needed: attn_chunk=0.
#
# Throughput measured on this card (109M, T=8192, fp16, batch 1):
#   chunked attention            1.52 s/step    5.4k tok/s   5.7 GiB
#   fused sdpa + block_ckpt      0.54 s/step   15.3k tok/s   5.6 GiB
#   fused sdpa + block_ckpt +torch.compile  0.33 s/step  24.9k tok/s  5.6 GiB
#   fused sdpa, no block_ckpt    0.45 s/step   18.1k tok/s   8.6 GiB (too tight: the
#                              desktop compositor also lives on this GPU, keep margin)
#
# Budget: 16,384 tokens per optimizer step (grad accum 2 x 8192) -- IDENTICAL to the
# M6000 16k baseline, so iter_num means the same number of tokens seen in both runs
# and the two loss curves can be compared at equal iter for iter up to 75000.
# 134000 iters = 2.2B tokens = 2.1 epochs ~ Chinchilla's 20 tok/param for 109M.
#
# run:
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup \
#     /home/pi/venv_m6000/bin/python -u train.py config/train_fineweb_8k_llama_2080ti.py \
#     > out-fineweb-edu-8k-llama-2080ti/train.log 2>&1 < /dev/null &
out_dir = 'out-fineweb-edu-8k-llama-2080ti'
eval_interval = 200
log_interval = 10
eval_iters = 10
wandb_log = False
wandb_project = 'fineweb-edu'
wandb_run_name = 'llama-100m-8k-2080ti'

dataset = 'fineweb-edu-1m'
init_from = 'scratch'
arch = 'llama'      # model_llama.py: RoPE + RMSNorm + SwiGLU
rope_theta = 10000.0

gradient_accumulation_steps = 2   # 2 x 8192 = 16,384 tokens/step (baseline-matched)
batch_size = 1
block_size = 8192
attn_chunk = 0      # 0 = fused sdpa: fast and timeout-safe on sm_75 at 8k
ce_chunk = 2048     # keeps the fp32 cross-entropy upcast of the 50k-vocab logits bounded
grad_ckpt = False
block_ckpt = True   # recompute whole blocks in backward: 5.6 GiB peak, no OOM risk

n_layer = 10
n_head = 12
n_embd = 768
dropout = 0.0
bias = False

# same recipe as the 16k baseline (equal tokens/step -> the schedule transfers directly)
learning_rate = 6e-4
max_iters = 134000  # ~2.1 epochs; compare against the baseline for iter <= 75000
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

decay_lr = True
warmup_iters = 500
lr_decay_iters = 134000
min_lr = 6e-5

device = 'cuda:0'   # RTX 2080 Ti (cuda:1 = M6000 is busy with the 16k baseline)
dtype = 'float16'   # Turing (sm_75) has no bfloat16
compile = True      # 1.6x on top of block_ckpt, ~35s one-off compile cost

# ckpt.pt holds the best-val model; save_interval adds periodic resume points without
# writing 1.75 GB at every eval (670 evals x 1.75 GB would be over a TB of disk I/O)
always_save_checkpoint = False
save_interval = 2000

plot_on_checkpoint = True   # (redraws at every eval now, save or no save)
plot_script = 'out-fineweb-edu-8k-llama-2080ti/plot_loss.py'

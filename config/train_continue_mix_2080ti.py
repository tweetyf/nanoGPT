# Continued pre-training ("domain adaptive pre-training") of the Run B checkpoint on a
# mixed English corpus: 50% Creative-Commons YouTube transcripts, 25% TinyStories
# (GPT-4 version), 25% fineweb-edu replay. Corpus: data/continue-mix (3.003B tokens).
#
# Where the numbers come from:
#   * data/youtube/*_youtube_commons.jsonl.gz  (Common Pile, 1.13M CC videos, 21.5 GB):
#     document = "title\n\nWhisper transcript"; shard 24 held out for validation.
#     The pool is "raw", i.e. multilingual: 5.6% of the documents are >5% non-Latin script
#     (mostly Hindi/Devanagari) and they cost ~2.5x more BPE tokens, so prepare.py drops
#     them (57,434 docs removed = 15% of the token pool; non-Latin characters in the final
#     mix went from 1.2% to 0.014%). Latin-script non-English (Spanish etc.) is kept: no
#     cheap reliable filter for it. Final youtube pool: 4.40B tokens, 964k videos.
#     We sample 1.50B of it (0.34 epochs).
#   * data/tinystories/TinyStoriesV2-GPT4-train.txt: 541M tokens, used 0.75B (1.39 epochs).
#   * data/fineweb-edu-1m/train.bin replay: 1.03B tokens, used 0.75B (0.73 epochs).
#   * data/personal_dialog was EXCLUDED: PersonalDialog is Chinese, ~2 GPT-2 BPE tokens
#     per character, and this model has no Chinese ability. See data/continue-mix/prepare.py.
#   * mix token entropy: 7.150 nats/token (fineweb alone was 7.645 -> TinyStories is a
#     lot easier to predict, so the loss floor of this run is below Run B's).
#
# Per-domain perplexity of the STARTING checkpoint (out-fineweb-edu-8k-llama-2080ti,
# iter 134000), measured with evals/eval_ppl.py on 1M held-out tokens each (rows in
# evals/ppl_results.jsonl). Re-run the same command on the finished checkpoint -- it uses a
# fixed seeded window sample, so the comparison is on exactly the same tokens:
#   youtube     loss 3.7338  ppl 41.8
#   tinystories loss 2.9208  ppl 18.6
#   fineweb     loss 3.3499  ppl 28.5     <- the forgetting probe
#
# Why these optimizer settings: this is NOT a restart, it is a continuation, so the LR is
# ~10% of the pre-training peak (and equal to the LR the model was already at when Run B
# ended). resume_weights_only=True drops the old Adam moments and the old iteration count:
# iter_num here counts tokens seen AFTER the switch, and the cosine schedule spans exactly
# one pass over the mix. replay 25% + low LR is the standard defence against catastrophic
# forgetting on the original corpus.
#
# Throughput/memory are identical to Run B (same arch, same block size, same card):
# ~0.83 s/iter at 16,384 tokens/iter, ~5.6 GiB with block_ckpt + torch.compile.
# 183,000 iters = 3.0B tokens = 1.00 mix epoch ~= 42-44 h of wall clock.
#
# run:
#   mkdir -p out-continue-mix-2080ti && cp out-continue-mix-2080ti/plot_loss.py /tmp/  # already there
#   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup \
#     /home/pi/venv_m6000/bin/python -u train.py config/train_continue_mix_2080ti.py \
#     > out-continue-mix-2080ti/train.log 2>&1 < /dev/null &
out_dir = 'out-continue-mix-2080ti'
eval_interval = 1000
log_interval = 10
eval_iters = 10
wandb_log = False
wandb_project = 'fineweb-edu'
wandb_run_name = 'continue-mix-llama-8k-2080ti'

dataset = 'continue-mix'
init_from = 'resume'
resume_from = 'out-fineweb-edu-8k-llama-2080ti/ckpt.pt'  # Run B weights (read-only)
resume_weights_only = True                               # fresh optimizer, iter_num -> 0
arch = 'llama'      # model_llama.py: RoPE + RMSNorm + SwiGLU
rope_theta = 10000.0

gradient_accumulation_steps = 2   # 2 x 8192 = 16,384 tokens/step (same as Run A and B)
batch_size = 1
block_size = 8192                 # forced from the checkpoint anyway
attn_chunk = 0      # fused sdpa: fast and timeout-safe on sm_75 at 8k
ce_chunk = 2048     # keeps the fp32 cross-entropy upcast of the 50k-vocab logits bounded
grad_ckpt = False
block_ckpt = True   # recompute whole blocks in backward: 5.6 GiB peak, no OOM risk

n_layer = 10
n_head = 12
n_embd = 768
dropout = 0.0
bias = False

learning_rate = 6e-5     # ~10% of the pre-training peak: continue, do not retrain
max_iters = 183360       # = 3.004B tokens / 16,384 = 1.00 epoch of the mix (~43 h)
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

decay_lr = True
warmup_iters = 500
lr_decay_iters = 183000
min_lr = 6e-6

device = 'cuda:0'   # RTX 2080 Ti (cuda:1 = M6000 is busy with the 16k baseline until ~Dec 13)
dtype = 'float16'   # Turing (sm_75) has no bfloat16
compile = True

# ckpt.pt holds the best-val model; save_interval adds periodic resume points without
# writing 1.3 GB at every eval
always_save_checkpoint = False
save_interval = 2000

plot_on_checkpoint = True
plot_script = 'out-continue-mix-2080ti/plot_loss.py'

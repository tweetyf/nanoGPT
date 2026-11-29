# fine-tune the shakespeare-char model to speak Chinese
# corpus: data/chinese/ (Honglou Meng simplified + WhatsApp_chat_log.txt),
#          prepared in data/chinese_char/ -> dataset='chinese_char', vocab 2048
# run:
#   python data/chinese_char/prepare.py
#   python train.py config/train_chinese_char.py
out_dir = 'out-chinese-char'
eval_interval = 25 # keep frequent, corpus is small
log_interval = 5
eval_iters = 50
wandb_log = False
wandb_project = 'shakespeare-char'
wandb_run_name = 'chinese-char'

dataset = 'chinese_char'
init_from = 'shakespeare_char' # load 65-vocab English checkpoint, expand vocab

gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

# model args are forced from the checkpoint; keep them matching just in case
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2
bias = False

# fine-tune, not pretrain
learning_rate = 3e-4
max_iters = 4000  # ~47 epochs over the 1.4M-token train set
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0

decay_lr = True
warmup_iters = 50
lr_decay_iters = 4000
min_lr = 1e-5

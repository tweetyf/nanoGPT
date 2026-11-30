"""
A Llama-style decoder-only LM for nanoGPT: RoPE + RMSNorm + SwiGLU.

Same public API as model.py (GPTConfig, GPT, configure_optimizers, generate,
state-dict checkpoints), so it trains through train.py by setting arch='llama'
in the config; sample.py auto-detects the architecture from the checkpoint
(model_args contains 'rope_theta' -> this module).

Changes vs the GPT-2 recipe in model.py:
  * no learned absolute position table (wpe) -- Rotary Position Embeddings
    (Su et al. 2021) are applied to q/k instead: relative positions, no hard
    length cap baked into parameters
  * LayerNorm -> RMSNorm (Zhang & Sennrich 2019): no mean-centering, no bias
  * GELU MLP (2 matrices, hidden = 4*d) -> SwiGLU MLP (3 matrices,
    hidden = 8/3*d, Shazeer 2020). At n_embd=768 the hidden size is exactly
    2048, so 3*768*2048 == 2*768*3072: FFN parameters match the GELU version
    and the A/B against the GPT-2 baseline is parameter-matched.
  * tied embeddings and the pre-norm block are kept (as in nanoGPT's GPT-2)
  * GQA intentionally NOT used: it is a KV-cache/inference optimization and
    quality-neutral at 100M; keep the diff to the three architecture changes

The long-context machinery from model.py is preserved (required on Maxwell
sm_52 at T=16384, see config/train_fineweb_16k.py for the rationale):
chunked causal attention, chunked cross-entropy, and attention gradient
checkpointing. RoPE is applied to the full q/k *before* chunking, so the
chunked path stays numerically identical to the sdpa path.
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

# -----------------------------------------------------------------------------
# long-context helpers (kept in sync with model.py; duplicated on purpose so
# this file is self-contained and can be copied to other machines)

def chunked_causal_attention(q, k, v, chunk):
    """Causal self-attention computed in query chunks.

    Mathematically identical to F.scaled_dot_product_attention(..., is_causal=True),
    but uses cuBLAS matmuls on bounded-size chunks. On older GPUs (e.g. Maxwell
    sm_52) the fused efficient-attention backward kernel is extremely slow at long
    sequence lengths and can trip the driver's kernel timeout; chunking keeps every
    kernel small while preserving the full context window.

    q, k, v: (B, n_head, T, head_dim)
    """
    B, nh, T, hs = q.shape
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(hs)
    q = q * scale  # scale the small tensor once, not every (chunk x T) score matrix
    for start in range(0, T, chunk):
        end = min(start + chunk, T)
        qc = q[:, :, start:end, :]
        kc = k[:, :, :end, :]
        vc = v[:, :, :end, :]
        att = qc @ kc.transpose(-2, -1)
        qpos = torch.arange(start, end, device=q.device)
        kpos = torch.arange(end, device=q.device)
        mask = kpos[None, :] <= qpos[:, None]
        att = att.masked_fill(~mask, float('-inf'))
        att = F.softmax(att, dim=-1)
        out[:, :, start:end, :] = att @ vc
    return out


def chunked_cross_entropy(logits, targets, chunk_size, ignore_index=-1):
    """Cross-entropy over token chunks, bounding the fp32 upcast of the logits."""
    B, T, V = logits.shape
    logits_flat = logits.view(-1, V)
    targets_flat = targets.view(-1)
    total = 0.0
    n = logits_flat.size(0)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        total = total + F.cross_entropy(logits_flat[start:end], targets_flat[start:end],
                                        ignore_index=ignore_index, reduction='sum')
    denom = (targets_flat != ignore_index).sum().clamp(min=1)
    return total / denom

# -----------------------------------------------------------------------------
# Rotary Position Embeddings (Su et al. 2021), HuggingFace "rotate_half" layout

def build_rope_cache(block_size, head_dim, theta):
    """cos/sin tables of shape (block_size, head_dim), float32."""
    assert head_dim % 2 == 0, f"RoPE needs an even head_dim, got {head_dim}"
    pos = torch.arange(block_size, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos, inv_freq)       # (T, head_dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (T, head_dim), duplicated halves
    return emb.cos(), emb.sin()

def rotate_half(x):
    hd = x.shape[-1]
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary(x, cos, sin):
    """x: (B, nh, T, hd); cos/sin: (1, 1, T, hd). Rotated in at least fp32."""
    orig = x.dtype
    x = x.to(torch.promote_types(x.dtype, torch.float32))
    x = x * cos + rotate_half(x) * sin
    return x.to(orig)

# -----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """RMSNorm (Zhang & Sennrich 2019): scale-only normalization, no bias.
    Computed in fp32 and cast back, safe under fp16 autocast."""

    def __init__(self, ndim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # long-context options (0 / False keeps the plain path)
        self.attn_chunk = getattr(config, 'attn_chunk', 0)
        self.grad_ckpt = getattr(config, 'grad_ckpt', False)
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, cos, sin):
        if self.grad_ckpt and self.training and x.requires_grad:
            # recompute the attention in the backward: keeps long-context memory bounded
            return checkpoint(self._forward_impl, x, cos, sin, use_reentrant=False)
        return self._forward_impl(x, cos, sin)

    def _forward_impl(self, x, cos, sin):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # rotary embeddings on the full q/k *before* chunking: RoPE only mixes
        # along head_dim per position, so the chunked path stays exact
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        # causal self-attention
        if self.attn_chunk > 0:
            # chunked matmul attention: avoids the very slow long-sequence backward
            # kernel of the fused efficient-attention backend on older GPUs
            y = chunked_causal_attention(q, k, v, self.attn_chunk)
        elif self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class SwiGLUMLP(nn.Module):
    """Gated MLP (Shazeer 2020): down( silu(gate(x)) * up(x) ).
    hidden = 8/3 * n_embd (rounded up to a multiple of 64) keeps the parameter
    count equal to the 4x GELU MLP: 3 * d * (8d/3) == 2 * d * 4d."""

    def __init__(self, config):
        super().__init__()
        d = config.n_embd
        h = getattr(config, 'swiglu_hidden', 0) or self.auto_hidden(d)
        self.c_up   = nn.Linear(d, h, bias=config.bias)
        self.c_gate = nn.Linear(d, h, bias=config.bias)
        self.c_proj = nn.Linear(h, d, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    @staticmethod
    def auto_hidden(d):
        h = int(round(8 * d / 3))
        return ((h + 63) // 64) * 64

    def forward(self, x):
        return self.dropout(self.c_proj(F.silu(self.c_gate(x)) * self.c_up(x)))

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.norm_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.norm_2 = RMSNorm(config.n_embd)
        self.mlp = SwiGLUMLP(config)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm_1(x), cos, sin)
        x = x + self.mlp(self.norm_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False # modern practice is bias-free Linears (RMSNorm has no bias either way)
    # long-context support (defaults keep the plain path)
    attn_chunk: int = 0      # >0: compute causal attention in query chunks of this size
    ce_chunk: int = 0        # >0: compute cross-entropy in token chunks of this size
    grad_ckpt: bool = False  # checkpoint the attention (recompute in backward, saves memory)
    # llama-style arch options
    rope_theta: float = 10000.0 # RoPE base frequency (10000 is fine up to ~32k context)
    swiglu_hidden: int = 0      # 0 = auto (8/3 * n_embd rounded to /64)
    block_ckpt: bool = False    # checkpoint WHOLE blocks (not just attention): ~2x recompute,
                                # but activations are not stored -> fits 16k on an 11 GB card

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # no wpe: positions enter every attention layer via RoPE instead
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            norm_f = RMSNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight # weight tying, as in GPT-2 / nanoGPT

        # rotary tables, fp32, non-persistent (not stored in checkpoints)
        head_dim = config.n_embd // config.n_head
        cos, sin = build_rope_cache(config.block_size, head_dim, config.rope_theta)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print(f"arch: llama-style (RoPE theta={config.rope_theta:g}, RMSNorm, SwiGLU)")
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        There is no position table to subtract (RoPE is parameter-free); the
        tied wte is kept because it doubles as the lm_head weights.
        """
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"

        cos = self.rope_cos[:t].view(1, 1, t, -1) # (1, 1, T, head_dim)
        sin = self.rope_sin[:t].view(1, 1, t, -1)

        # forward the model itself
        x = self.transformer.drop(self.transformer.wte(idx)) # token embeddings (no position table)
        for block in self.transformer.h:
            if self.config.block_ckpt and self.training and x.requires_grad:
                # recompute the whole block in backward: only the block inputs are stored
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)
        x = self.transformer.norm_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            if self.config.ce_chunk > 0:
                loss = chunked_cross_entropy(logits, targets, self.config.ce_chunk)
            else:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.rope_cos = self.rope_cos[:block_size]
        self.rope_sin = self.rope_sin[:block_size]
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        raise NotImplementedError("model_llama.GPT cannot load OpenAI GPT-2 checkpoints "
                                  "(different arch); train from scratch or resume from a "
                                  "checkpoint produced by this module")

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, biases and norms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # PaLM paper Appendix B estimate, as in model.py: valid here because the
        # SwiGLU MLP has the same parameter count as the GELU MLP it replaces
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        Note: with RoPE, cropping the context keeps relative positions correct, so unlike
        learned wpe there is no position mix-up when the window slides.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

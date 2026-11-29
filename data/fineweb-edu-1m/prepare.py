"""
Prepare the Fineweb-Edu-1M dataset (English, JSONL) for GPT-2 BPE training.
Corpus: data/fineweb-edu-1m/train.jsonl (1M docs) + validation.jsonl (1024 docs).

Vocabulary: GPT-2 BPE tokenizer (50,257 tokens incl. end-of-text).
Each document is terminated by the end-of-text token, matching GPT-2 convention.
"""
import os
import json
import pickle
import numpy as np
import tiktoken

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(os.path.join(here, '..', '..'))
corpus = os.path.join(root, 'data', 'fineweb-edu-1m')

enc = tiktoken.get_encoding('gpt2')
vocab_size = enc.n_vocab          # 50,257 (incl. eot)
eot = enc.eot_token                # id 50,256
print(f'GPT-2 BPE vocab size: {vocab_size:,} (eot token id: {eot})')

# ---- vocabulary (id <-> token) ----
tokens = enc.token_byte_values()   # list of 50,256 raw BPE tokens (no eot)
itos = {i: t.decode('utf-8', errors='replace') for i, t in enumerate(tokens)}
itos[eot] = '<eos>'
stoi = {v: k for k, v in itos.items()}

def encode_file(path):
    """Tokenize a JSONL file; each doc is terminated by the eot token."""
    parts = []
    buf = []
    n_docs = 0
    n_chars = 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line)['text']
            n_chars += len(text)
            buf.append(np.array(enc.encode(text) + [eot], dtype=np.uint16))
            n_docs += 1
            if len(buf) >= 10000:
                parts.append(np.concatenate(buf))
                buf = []
    if buf:
        parts.append(np.concatenate(buf))
    data = np.concatenate(parts)
    return data, n_docs, n_chars

def token_entropy(data):
    counts = np.bincount(data, minlength=vocab_size)
    p = counts[counts > 0].astype(np.float64)
    p = p / p.sum()
    return float(-np.sum(p * np.log(p)))

# ---- prepare train / val ----
train_data, n_train_docs, n_train_chars = encode_file(os.path.join(corpus, 'train.jsonl'))
print(f'train: {n_train_docs:,} docs, {n_train_chars:,} chars, {len(train_data):,} tokens')
val_data, n_val_docs, n_val_chars = encode_file(os.path.join(corpus, 'validation.jsonl'))
print(f'val:   {n_val_docs:,} docs, {n_val_chars:,} chars, {len(val_data):,} tokens')

entropy = token_entropy(np.concatenate([train_data, val_data]))
print(f'corpus token entropy: {entropy:.4f} nats/token (frequency only, no context)')

train_data.tofile(os.path.join(here, 'train.bin'))
val_data.tofile(os.path.join(here, 'val.bin'))

meta = {
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
    'entropy': entropy,
    'n_train_tokens': len(train_data),
    'n_val_tokens': len(val_data),
}
with open(os.path.join(here, 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)
print(f'saved to {here}/ (train.bin, val.bin, meta.pkl)')

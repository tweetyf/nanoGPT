"""
Prepare the Chinese dataset for character-level language modeling.
Corpus: data/chinese/ (Honglou Meng simplified + WhatsApp chat log).

Vocabulary: the 65 English characters from shakespeare_char (slots 0-64, kept
unchanged so the old embeddings still match), followed by the most frequent
characters of the merged corpus.
"""
import os
import pickle
from collections import Counter
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, '..', '..')
root = os.path.abspath(root)

# ---- keep the original 65 English characters (slot 0-64) unchanged ----
with open(os.path.join(root, 'data', 'shakespeare_char', 'meta.pkl'), 'rb') as f:
    base_meta = pickle.load(f)
base_chars = list(base_meta['itos'].values())  # in slot order 0..64
base_set = set(base_chars)
assert len(base_chars) == 65, f"expected 65 base chars, got {len(base_chars)}"

# ---- merged corpus ----
corpus = os.path.join(root, 'data', 'chinese_char')
files = [
    'hlm_refined.txt',          # Honglou Meng (simplified), ~50k chars
    'WhatsApp_chat_log.txt',    # chat log, ~3MB
]
text = ''
for fn in files:
    with open(os.path.join(corpus, fn), 'r', encoding='utf-8') as f:
        text += f.read()
text = ''.join(c for c in text if c == '\n' or c.isprintable())
print(f"merged dataset length: {len(text):,}")

# ---- vocabulary: base chars + top-K characters by frequency ----
VOCAB = 2048
freq = Counter(c for c in text)
extras = [c for c, _ in freq.most_common() if c not in base_set]
extras = extras[:VOCAB - len(base_chars)]
chars = base_chars + extras

coverage = sum(freq.get(c, 0) for c in chars)
print(f"vocab size: {VOCAB:,} ({len(base_chars)} English base + {len(extras)} new)")
print(f"coverage: {100 * coverage / len(text):.2f}% of merged corpus")
print(f"top 30 new chars: {''.join(extras[:30])}")

# ---- encoders ----
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
def encode(s):
    # chars beyond the vocab are rare (<0.4% of corpus); drop them
    return [stoi[c] for c in s if c in stoi]  # encoder: take a string, output a list of integers
def decode(l):
    return ''.join([itos[i] for i in l])  # decoder: take a list of integers, output a string

# count dropped rare chars
n_dropped = sum(1 for c in text if c not in stoi)
print(f"dropped rare chars (out of vocab): {n_dropped:,}")

# ---- train / val split, 90/10 ----
n = len(text)
train_data = text[:int(n * 0.9)]
val_data = text[int(n * 0.9):]
train_ids = np.array(encode(train_data), dtype=np.uint16)
val_ids = np.array(encode(val_data), dtype=np.uint16)
print(f"train has {len(train_ids):,} tokens, val has {len(val_ids):,} tokens")

train_ids.tofile(os.path.join(here, 'train.bin'))
val_ids.tofile(os.path.join(here, 'val.bin'))

meta = {
    'vocab_size': VOCAB,
    'itos': itos,
    'stoi': stoi,
}
with open(os.path.join(here, 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)
print(f"saved to {here}/ (train.bin, val.bin, meta.pkl)")

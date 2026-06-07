import tiktoken
import numpy as np

with open("coding_corpus.txt", "r", encoding="utf-8") as f:
    text = f.read()

enc = tiktoken.get_encoding("gpt2")

tokens = enc.encode(text)

print(f"Number of tokens: {len(tokens):,}")

tokens = np.array(tokens, dtype=np.uint16)

n = int(0.9 * len(tokens))

train_tokens = tokens[:n]
val_tokens = tokens[n:]

train_tokens.tofile("data/train.bin")
val_tokens.tofile("data/val.bin")

print(f"Train tokens: {len(train_tokens):,}")
print(f"Val tokens: {len(val_tokens):,}")
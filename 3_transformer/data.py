from pathlib import Path

import torch

# Read relative to this file, so it works from any working directory.
# utf-8 avoids Windows falling back to cp1252 and failing on some characters.
text = (Path(__file__).parent / "wizard_of_oz.txt").read_text(encoding="utf-8")

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

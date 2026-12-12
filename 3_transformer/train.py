import torch

from data import train_data, val_data, vocab_size

batch_size = 16   # sequences per step
block_size = 64   # context length, in characters
n_embd = 128
n_head = 4        # head size = n_embd / n_head = 32
n_layer = 8
device = 'cuda' if torch.cuda.is_available() else 'cpu'

assert n_embd % n_head == 0, "n_embd must be divisible by n_head"


def get_batch(split):
    # y is x shifted one character to the right: the next-character targets.
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

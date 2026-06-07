import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1)

        wei = wei * (k.shape[-1] ** -0.5)

        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        wei = F.softmax(wei, dim=-1)

        v = self.value(x)

        out = wei @ v

        return out


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size, n_embd, block_size):
        super().__init__()

        self.heads = nn.ModuleList(
            [
                Head(
                    n_embd,
                    head_size,
                    block_size
                )
                for _ in range(num_heads)
            ]
        )

        self.proj = nn.Linear(
            num_heads * head_size,
            n_embd
        )

    def forward(self, x):

        out = torch.cat(
            [h(x) for h in self.heads],
            dim=-1
        )

        out = self.proj(out)

        return out


class FeedForward(nn.Module):

    def __init__(self, n_embd):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):

    def __init__(self, n_embd, block_size):
        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)

        self.ln2 = nn.LayerNorm(n_embd)

        self.sa = MultiHeadAttention(
            num_heads=12,
            head_size=n_embd // 12,
            n_embd=n_embd,
            block_size=block_size
        )

        self.ffwd = FeedForward(n_embd)

    def forward(self, x):

        x = x + self.sa(
            self.ln1(x)
        )

        x = x + self.ffwd(
            self.ln2(x)
        )

        return x


class TinyGPT(nn.Module):

    def __init__(
        self,
        vocab_size=50257,
        n_embd=768,
        block_size=128
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size,
            n_embd
        )

        self.blocks = nn.Sequential(
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
            Block(n_embd, block_size),
        )

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size
        )

    

    def forward(self, idx, targets=None):

        B, T = idx.shape

        tok_emb = self.token_embedding(idx)

        pos = torch.arange(
            T,
            device=idx.device
        )

        pos_emb = self.position_embedding(pos)

        x = tok_emb + pos_emb

        x = self.blocks(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

        return logits, loss
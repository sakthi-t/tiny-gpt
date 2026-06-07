import torch
import tiktoken

from model import TinyGPT

# --------------------
# config
# --------------------

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# --------------------
# tokenizer
# --------------------

enc = tiktoken.get_encoding("gpt2")

# --------------------
# model
# --------------------

model = TinyGPT().to(device)

model.load_state_dict(
    torch.load(
        "checkpoints_125m/model.pt",
        map_location=device
    )
)

total_params = sum(
    p.numel()
    for p in model.parameters()
)

print(f"Parameters: {total_params:,}")

model.eval()

# --------------------
# prompt
# --------------------

prompt = "def binary_search(arr, target):"

tokens = enc.encode(prompt)

idx = torch.tensor(
    [tokens],
    dtype=torch.long,
    device=device
)

# --------------------
# generation
# --------------------

max_new_tokens = 100

for _ in range(max_new_tokens):

    idx_cond = idx[:, -128:]

    with torch.no_grad():
        logits, _ = model(idx_cond)

    logits = logits[:, -1, :]

    temperature = 0.5

    logits = logits / temperature

    probs = torch.softmax(
        logits,
        dim=-1
    )

    next_token = torch.multinomial(
        probs,
        num_samples=1
    )

    idx = torch.cat(
        (idx, next_token),
        dim=1
    )

# --------------------
# decode
# --------------------

output = enc.decode(
    idx[0].tolist()
)

print("\n")
print("=" * 50)
print(output)
print("=" * 50)
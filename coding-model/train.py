import numpy as np
import torch
import torch.optim as optim

from model import TinyGPT

# --------------------
# config
# --------------------

batch_size = 16
block_size = 128

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# --------------------
# data
# --------------------

train_data = np.memmap(
    "data/train.bin",
    dtype=np.uint16,
    mode="r"
)

val_data = np.memmap(
    "data/val.bin",
    dtype=np.uint16,
    mode="r"
)


def get_batch(split):

    data = train_data if split == "train" else val_data

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        torch.from_numpy(
            data[i:i+block_size].astype(np.int64)
        )
        for i in ix
    ])

    y = torch.stack([
        torch.from_numpy(
            data[i+1:i+block_size+1].astype(np.int64)
        )
        for i in ix
    ])

    return (
        x.to(device),
        y.to(device)
    )


# --------------------
# model
# --------------------

model = TinyGPT().to(device)

optimizer = optim.AdamW(
    model.parameters(),
    lr=3e-4
)

# --------------------
# train loop
# --------------------

max_steps = 10000

for step in range(max_steps):

    xb, yb = get_batch("train")

    logits, loss = model(xb, yb)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if step % 100 == 0:

        print(
            f"step {step} loss {loss.item():.4f}"
        )

    if step % 1000 == 0 and step > 0:

        torch.save(
            model.state_dict(),
            f"checkpoints_125m/model_{step}.pt"
        )

        print(f"checkpoint saved at step {step}")

torch.save(
    model.state_dict(),
    "checkpoints_125m/model.pt"
)

print("training complete")
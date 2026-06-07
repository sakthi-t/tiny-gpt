import torch

from model import TinyGPT

model = TinyGPT()

x = torch.randint(
    0,
    50257,
    (4,128)
)

logits, loss = model(x, x)

print(logits.shape)
print(loss)
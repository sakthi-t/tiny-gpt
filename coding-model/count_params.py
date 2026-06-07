from model import TinyGPT

model = TinyGPT()

total_params = sum(
    p.numel()
    for p in model.parameters()
)

print(f"Parameters: {total_params:,}")
# TinyGPT From Scratch

A GPT-style Transformer Language Model built and trained from scratch in PyTorch.

This project started as an educational experiment to understand how modern Large Language Models work internally. Instead of using an existing implementation such as NanoGPT, the architecture was built incrementally and trained on a Tesla T4 GPU.

## Features

* GPT-2 tokenizer (tiktoken)
* Token embeddings
* Positional embeddings
* Causal self-attention
* Multi-head attention
* Feed-forward networks
* Residual connections
* Layer normalization
* Transformer blocks
* Autoregressive text generation
* Checkpoint saving and loading

## Datasets

### 1. Tiny Shakespeare

The first experiment used the Tiny Shakespeare dataset:

https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

The text was tokenized using the GPT-2 tokenizer from tiktoken and split into training and validation sets.

Results:

* Parameters: ~29M
* Training Steps: 5000
* Final Loss: ~1.8

Example Output:

```text
KING RICHARD III:
Well, call, my sovereign. Here,
And this to England, what love this deed?
```

### 2. Python Code Corpus

The second experiment used source code collected from the TheAlgorithms/Python repository.

Repository:

https://github.com/TheAlgorithms/Python

All Python files were combined into a single corpus and tokenized using the GPT-2 tokenizer.

Corpus Statistics:

* Size: 3.5 MB
* Lines: 118,989
* Tokens: 1,546,838

Results:

#### Model V1

* Parameters: ~29M
* Final Loss: ~1.0

#### Model V2

* Parameters: ~76M

#### Model V3

* Parameters: ~162M
* Final Loss: ~0.35

Example Output:

```python
def binary_search(arr, target):
    for item in array:
        ...
```

## Architecture Evolution

### Initial Model

* Embedding Size: 256
* Heads: 4
* Layers: 4
* Parameters: ~29M

### Medium Model

* Embedding Size: 512
* Heads: 8
* Layers: 8
* Parameters: ~76M

### Large Model

* Embedding Size: 768
* Heads: 12
* Layers: 12
* Parameters: ~162M

## Training Hardware

All experiments were performed on:

* GPU: NVIDIA Tesla T4 (16 GB VRAM)
* Platform: Lightning AI Studio

The largest model (~162M parameters) successfully trained on a single T4 GPU.

## Project Structure

```text
.
├── model.py
├── train.py
├── sample.py
├── prepare.py
├── count_params.py
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone ...
cd tiny-gpt

pip install -r requirements.txt
```

## Prepare Dataset

```bash
python prepare.py
```

This creates:

```text
data/train.bin
data/val.bin
```

## Train

```bash
python train.py
```

Checkpoints are automatically saved during training.

## Generate Text

```bash
python sample.py
```

Example prompts:

```python
prompt = "KING"
```

```python
prompt = "def binary_search(arr, target):"
```

```python
prompt = "class Stack:"
```

## What I Learned

This project helped me understand:

* How tokenization works
* How self-attention works
* How transformer blocks are constructed
* How scaling affects parameter count
* How dataset quality impacts generation quality
* How GPT-style models are trained from scratch

## Future Work

* Validation loss tracking
* Better sampling strategies
* Top-k and nucleus sampling
* Larger datasets
* Hugging Face integration
* GGUF export for local inference

## License

MIT License

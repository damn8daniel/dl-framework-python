<p align="center">
  <h1 align="center">NeoGrad</h1>
  <p align="center">
    A deep learning framework built from scratch in Python with NumPy. Implements reverse-mode automatic differentiation, convolutional layers, modern optimizers, and a complete training pipeline.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/NumPy-Only-013243?logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Autograd-Reverse_Mode-FF6F00" alt="Autograd" />
  <img src="https://img.shields.io/badge/PyTorch--style-API-EE4C2C" alt="PyTorch-style" />
  <img src="https://img.shields.io/badge/v1.0.0-Stable-brightgreen" alt="Version" />
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License" />
</p>

---

## Overview

NeoGrad is a from-scratch deep learning framework that implements the core building blocks of modern neural networks using only Python and NumPy. It features a reverse-mode automatic differentiation engine with dynamic computation graphs, a PyTorch-compatible Module API (`Sequential`, `parameters()`, `state_dict()`), and supports training CNNs, MLPs, and RNNs. Built for educational purposes and to demonstrate deep understanding of how frameworks like PyTorch work under the hood.

## Architecture

```mermaid
graph TB
    subgraph API["User-Facing API (PyTorch-style)"]
        Model["nn.Sequential / nn.Module"]
        Loss["nn.CrossEntropyLoss / MSELoss"]
        Optim["optim.Adam / AdamW / SGD"]
        Sched["optim.CosineAnnealingLR"]
        DL["data.DataLoader"]
    end

    subgraph Autograd["Autograd Engine"]
        Tensor["Tensor\n(data + grad + requires_grad)"]
        CompGraph["Dynamic Computation Graph"]
        Backward["Backward Pass\n(Topological Sort)"]
        Ops["Operations\n(matmul, conv2d, relu,\nreshape, sum, ...)"]
    end

    subgraph Layers["Neural Network Layers"]
        Linear["Linear"]
        Conv["Conv2d"]
        BN["BatchNorm1d/2d"]
        LN["LayerNorm"]
        Drop["Dropout"]
        Embed["Embedding"]
        Act["ReLU / GELU /\nSigmoid / Tanh"]
    end

    subgraph Utils["Utilities"]
        Init["Xavier / Kaiming\nInitialization"]
        Serial["Save / Load\nWeights"]
        Reg["L1/L2 Regularization\nGradient Clipping"]
    end

    Model --> Layers
    Layers --> Tensor
    Tensor --> CompGraph
    CompGraph --> Ops
    Loss --> Backward
    Backward --> CompGraph
    Optim --> Tensor
    Sched --> Optim
    DL --> Model
    Model --> Utils
```

## Features

| Category | Components |
|----------|-----------|
| **Tensor Engine** | N-dimensional tensors with full broadcasting support |
| **Autograd** | Reverse-mode AD with dynamic computation graphs, topological sort backward |
| **Layers** | Linear, Conv2d, BatchNorm1d/2d, LayerNorm, Dropout, Embedding |
| **Activations** | ReLU, GELU, Sigmoid, Softmax, Tanh |
| **Loss Functions** | MSELoss, CrossEntropyLoss, BinaryCrossEntropyLoss, HuberLoss |
| **Optimizers** | SGD (momentum, Nesterov), Adam, AdamW, RMSprop |
| **LR Schedulers** | StepLR, CosineAnnealingLR, ReduceLROnPlateau |
| **Data Pipeline** | Dataset, TensorDataset, DataLoader with batching and shuffling |
| **Serialization** | Save/load model weights to/from files |
| **Initialization** | Xavier (Glorot) uniform/normal, Kaiming (He) uniform/normal |
| **Regularization** | L1/L2 weight penalties, gradient norm/value clipping |
| **Module API** | PyTorch-style `Module`, `Sequential`, `parameters()`, `state_dict()` |

## Quick Start

### Installation

```bash
pip install -e ".[dev]"
```

### Train a Neural Network

```python
import neograd as ng

# Define model
model = ng.Sequential(
    ng.Linear(784, 256),
    ng.ReLU(),
    ng.Dropout(0.2),
    ng.Linear(256, 10),
)

# Loss and optimizer
criterion = ng.CrossEntropyLoss()
optimizer = ng.Adam(model.parameters(), lr=0.001)

# Training step
logits = model(x_batch)
loss = criterion(logits, y_batch)
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

### Autograd in Action

```python
import neograd as ng

x = ng.Tensor([2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()   # y = x0^2 + x1^2
y.backward()
print(x.grad)         # [4.0, 6.0]  (dy/dx = 2x)
```

### Conv2d + BatchNorm

```python
import neograd as ng

model = ng.Sequential(
    ng.Conv2d(1, 32, kernel_size=3, padding=1),
    ng.BatchNorm2d(32),
    ng.ReLU(),
    ng.Conv2d(32, 64, kernel_size=3, padding=1),
    ng.BatchNorm2d(64),
    ng.ReLU(),
)
```

## Examples

| Example | File | Description |
|---------|------|-------------|
| MNIST MLP | `examples/mnist_mlp.py` | 3-layer MLP achieving 97%+ accuracy |
| MNIST CNN | `examples/mnist_cnn.py` | CNN with Conv2d + BatchNorm |
| Char RNN | `examples/char_rnn.py` | Character-level text generation |

```bash
python examples/mnist_mlp.py
python examples/mnist_cnn.py
python examples/char_rnn.py
```

## Project Structure

```
dl-framework-python/
├── neograd/                       # Main package
│   ├── __init__.py                # Public API (import neograd as ng)
│   ├── tensor.py                  # Tensor class with autograd support
│   ├── autograd/
│   │   ├── engine.py              # Backward engine (topological sort)
│   │   ├── function.py            # Autograd Function base class
│   │   └── ops.py                 # Differentiable operations (matmul, conv, etc.)
│   ├── nn/
│   │   ├── module.py              # Module, Parameter base classes
│   │   ├── sequential.py          # Sequential container
│   │   ├── linear.py              # Fully connected layer
│   │   ├── conv.py                # Conv2d (im2col implementation)
│   │   ├── normalization.py       # BatchNorm1d, BatchNorm2d, LayerNorm
│   │   ├── dropout.py             # Dropout layer
│   │   ├── embedding.py           # Embedding lookup table
│   │   ├── activation.py          # ReLU, GELU, Sigmoid, Tanh
│   │   ├── loss.py                # MSE, CrossEntropy, BCE, Huber
│   │   ├── functional.py          # Functional API (softmax, cross_entropy, etc.)
│   │   └── layers.py              # Additional layer utilities
│   ├── optim/
│   │   ├── optimizers.py          # SGD, Adam, AdamW, RMSprop
│   │   └── schedulers.py          # StepLR, CosineAnnealing, ReduceOnPlateau
│   ├── data/
│   │   └── dataloader.py          # Dataset, TensorDataset, DataLoader
│   └── utils/
│       ├── init.py                # Xavier, Kaiming initialization
│       ├── serialization.py       # Model save/load
│       └── regularization.py      # L1/L2 penalties, gradient clipping
├── examples/                      # Training scripts (MNIST MLP/CNN, Char RNN)
├── tests/                         # Pytest suite
└── pyproject.toml                 # Package metadata (neograd v1.0.0)
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Numerics | NumPy (sole dependency) |
| Autograd | Custom reverse-mode AD engine |
| API Style | PyTorch-compatible (Module, Sequential, parameters, state_dict) |
| Testing | pytest |

## Testing

```bash
pytest tests/ -v
```

## License

MIT

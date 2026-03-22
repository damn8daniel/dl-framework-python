# NeoGrad

A deep learning framework built from scratch in Python with NumPy. Implements reverse-mode automatic differentiation, convolutional layers, modern optimizers, and a full training pipeline.

## Features

- **Tensor Engine** — N-dimensional tensors with full broadcasting support
- **Autograd** — Reverse-mode automatic differentiation with dynamic computation graphs
- **Layers** — Linear, Conv2d, BatchNorm1d/2d, LayerNorm, Dropout, Embedding
- **Activations** — ReLU, GELU, Sigmoid, Softmax, Tanh
- **Loss Functions** — MSE, CrossEntropy, BinaryCrossEntropy, Huber
- **Optimizers** — SGD (with momentum/nesterov), Adam, AdamW, RMSprop
- **LR Schedulers** — StepLR, CosineAnnealingLR, ReduceLROnPlateau
- **Data Pipeline** — Dataset, DataLoader with batching and shuffling
- **Serialization** — Save/load model weights
- **Initialization** — Xavier (Glorot) uniform/normal, Kaiming (He) uniform/normal
- **Regularization** — L1/L2 penalties, gradient norm/value clipping
- **Module API** — PyTorch-style `Module`, `Sequential`, `parameters()`, `state_dict()`

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import neograd as ng

# Define a model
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

## Autograd Example

```python
import neograd as ng

x = ng.Tensor([2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()   # y = x0^2 + x1^2
y.backward()
print(x.grad)         # [4.0, 6.0]  (dy/dx = 2x)
```

## Examples

| Example | Description |
|---------|-------------|
| `examples/mnist_mlp.py` | MNIST with 3-layer MLP (97%+ accuracy) |
| `examples/mnist_cnn.py` | MNIST with CNN using Conv2d + BatchNorm |
| `examples/char_rnn.py` | Character-level text generation with RNN |

```bash
python examples/mnist_mlp.py
python examples/mnist_cnn.py
python examples/char_rnn.py
```

## Running Tests

```bash
pytest tests/ -v
```

## Architecture

```
neograd/
├── tensor.py          # Tensor class with autograd
├── nn/
│   ├── module.py      # Module, Sequential, Parameter
│   ├── layers.py      # Linear, Conv2d, BatchNorm, LayerNorm, Dropout, Embedding
│   ├── functional.py  # Softmax, cross_entropy, dropout, etc.
│   └── loss.py        # MSELoss, CrossEntropyLoss, BCELoss, HuberLoss
├── optim/
│   ├── optimizers.py  # SGD, Adam, AdamW, RMSprop
│   └── schedulers.py  # StepLR, CosineAnnealingLR, ReduceLROnPlateau
├── data/
│   └── dataloader.py  # Dataset, TensorDataset, DataLoader
└── utils/
    ├── init.py        # Xavier, Kaiming initialization
    ├── serialization.py  # save/load model weights
    └── regularization.py # L1, L2, gradient clipping
```

## License

MIT

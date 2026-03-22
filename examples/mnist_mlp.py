"""
MNIST classification with a Multi-Layer Perceptron.

Downloads MNIST data, trains a 3-layer MLP, and reports accuracy.
Uses only neograd — no PyTorch or TensorFlow.
"""

import sys
import os
import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import neograd as ng
from neograd.nn.module import Sequential
from neograd.nn.layers import Linear, ReLU, Dropout, Flatten
from neograd.nn.loss import CrossEntropyLoss
from neograd.optim.optimizers import Adam
from neograd.data.dataloader import Dataset, DataLoader


# ---- Data loading ----

MNIST_URL = "http://yann.lecun.com/exdb/mnist/"
DATA_DIR = Path(__file__).parent / "data"


def download_mnist():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    for fname in files:
        fpath = DATA_DIR / fname
        if not fpath.exists():
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(MNIST_URL + fname, fpath)
    return DATA_DIR


def load_mnist_images(path):
    with gzip.open(path, "rb") as f:
        _, num, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
    return data.astype(np.float64) / 255.0


def load_mnist_labels(path):
    with gzip.open(path, "rb") as f:
        _, num = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels.astype(np.float64)


class MNISTDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return (ng.Tensor(self.images[idx]), ng.Tensor(self.labels[idx]))


# ---- Model ----

def build_model():
    return Sequential(
        Linear(784, 256),
        ReLU(),
        Dropout(0.2),
        Linear(256, 128),
        ReLU(),
        Dropout(0.2),
        Linear(128, 10),
    )


def train():
    data_dir = download_mnist()

    train_images = load_mnist_images(data_dir / "train-images-idx3-ubyte.gz")
    train_labels = load_mnist_labels(data_dir / "train-labels-idx1-ubyte.gz")
    test_images = load_mnist_images(data_dir / "t10k-images-idx3-ubyte.gz")
    test_labels = load_mnist_labels(data_dir / "t10k-labels-idx1-ubyte.gz")

    train_ds = MNISTDataset(train_images, train_labels)
    test_ds = MNISTDataset(test_images, test_labels)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256)

    model = build_model()
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001)

    print(f"Model parameters: {model.num_parameters():,}")

    epochs = 5
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.shape[0]
            preds = logits.data.argmax(axis=1)
            correct += (preds == labels.data.flatten()).sum()
            total += images.shape[0]

            if (batch_idx + 1) % 100 == 0:
                print(f"  Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {loss.item():.4f}")

        train_acc = correct / total
        avg_loss = total_loss / total

        # Evaluate
        model.eval()
        test_correct = 0
        test_total = 0
        for images, labels in test_loader:
            logits = model(images)
            preds = logits.data.argmax(axis=1)
            test_correct += (preds == labels.data.flatten()).sum()
            test_total += images.shape[0]

        test_acc = test_correct / test_total
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")

    print("Training complete!")
    return model


if __name__ == "__main__":
    train()

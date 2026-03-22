"""
MNIST classification with a Convolutional Neural Network.

Demonstrates Conv2d, BatchNorm2d, and pooling via strided convolutions.
"""

import sys
import os
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import neograd as ng
from neograd.nn.module import Module, Sequential
from neograd.nn.layers import Conv2d, BatchNorm2d, Linear, ReLU, Dropout, Flatten
from neograd.nn.loss import CrossEntropyLoss
from neograd.optim.optimizers import Adam
from neograd.data.dataloader import Dataset, DataLoader

# Reuse MNIST loading from mlp example
from mnist_mlp import download_mnist, load_mnist_images, load_mnist_labels


class MNISTDatasetCNN(Dataset):
    def __init__(self, images, labels):
        # Reshape to (N, 1, 28, 28)
        self.images = images.reshape(-1, 1, 28, 28)
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return (ng.Tensor(self.images[idx]), ng.Tensor(self.labels[idx]))


class CNN(Module):
    def __init__(self):
        super().__init__()
        # Conv block 1: 1 -> 8 channels, use stride=2 for downsampling
        self.conv1 = Conv2d(1, 8, kernel_size=3, stride=2, padding=1)
        self.bn1 = BatchNorm2d(8)
        self.relu1 = ReLU()
        # Conv block 2: 8 -> 16 channels
        self.conv2 = Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
        self.bn2 = BatchNorm2d(16)
        self.relu2 = ReLU()
        # Flatten and classify
        self.flatten = Flatten()
        self.fc1 = Linear(16 * 7 * 7, 64)
        self.relu3 = ReLU()
        self.drop = Dropout(0.25)
        self.fc2 = Linear(64, 10)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.drop(x)
        x = self.fc2(x)
        return x


def train():
    data_dir = download_mnist()

    train_images = load_mnist_images(data_dir / "train-images-idx3-ubyte.gz")
    train_labels = load_mnist_labels(data_dir / "train-labels-idx1-ubyte.gz")
    test_images = load_mnist_images(data_dir / "t10k-images-idx3-ubyte.gz")
    test_labels = load_mnist_labels(data_dir / "t10k-labels-idx1-ubyte.gz")

    # Use subset for faster demo
    n_train = 10000
    n_test = 2000
    train_ds = MNISTDatasetCNN(train_images[:n_train], train_labels[:n_train])
    test_ds = MNISTDatasetCNN(test_images[:n_test], test_labels[:n_test])
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=128)

    model = CNN()
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001)

    print(f"CNN parameters: {model.num_parameters():,}")

    epochs = 3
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

            if (batch_idx + 1) % 50 == 0:
                print(f"  Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {loss.item():.4f}")

        train_acc = correct / total
        avg_loss = total_loss / total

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

    print("CNN training complete!")
    return model


if __name__ == "__main__":
    train()

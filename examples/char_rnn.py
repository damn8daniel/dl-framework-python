"""
Character-level RNN for text generation.

Trains on a small text corpus and generates new text character by character.
Demonstrates Embedding, manual RNN cell, and sequence modeling with neograd.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import neograd as ng
from neograd.nn.module import Module, Parameter
from neograd.nn.layers import Linear, Embedding
from neograd.nn.loss import CrossEntropyLoss
from neograd.optim.optimizers import Adam
from neograd.utils.regularization import clip_grad_norm


# Sample corpus
CORPUS = """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles,
And by opposing end them. To die: to sleep;
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to, 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep: perchance to dream: ay, there's the rub;
For in that sleep of death what dreams may come
When we have shuffled off this mortal coil,
Must give us pause: there's the respect
That makes calamity of so long life."""


class CharRNN(Module):
    """Simple RNN cell for character-level language modeling."""

    def __init__(self, vocab_size: int, hidden_size: int, embed_size: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = Embedding(vocab_size, embed_size)
        # RNN cell: h_t = tanh(W_ih @ x_t + W_hh @ h_{t-1} + b)
        self.w_ih = Parameter(np.random.randn(embed_size, hidden_size) * 0.01)
        self.w_hh = Parameter(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.b_h = Parameter(np.zeros(hidden_size))
        self.fc = Linear(hidden_size, vocab_size)

    def forward(self, x, h=None):
        """
        x: (batch, seq_len) integer tensor
        h: (batch, hidden_size) or None
        Returns: logits (batch, seq_len, vocab_size), h_last
        """
        batch_size, seq_len = x.shape
        if h is None:
            h = ng.zeros(batch_size, self.hidden_size)

        emb = self.embedding(x)  # (batch, seq_len, embed_size)
        outputs = []
        for t in range(seq_len):
            x_t = emb[:, t, :]  # (batch, embed_size) via __getitem__
            # Manual getitem for 2nd dim
            x_t_data = emb.data[:, t, :]
            x_t = ng.Tensor(x_t_data, requires_grad=emb.requires_grad)

            h_new = (x_t @ self.w_ih + h @ self.w_hh + self.b_h).tanh()
            outputs.append(h_new)
            h = h_new

        # Stack outputs: (batch, seq_len, hidden_size)
        stacked_data = np.stack([o.data for o in outputs], axis=1)
        stacked = ng.Tensor(stacked_data, requires_grad=True, _children=tuple(outputs), _op="rnn_stack")

        # Project to vocab
        logits = self.fc(stacked.reshape(batch_size * seq_len, self.hidden_size))
        logits = logits.reshape(batch_size, seq_len, -1)

        return logits, h.detach()


def prepare_data(text, seq_len=30):
    """Convert text to sequences of character indices."""
    chars = sorted(set(text))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for c, i in char_to_idx.items()}

    encoded = [char_to_idx[c] for c in text]
    inputs, targets = [], []
    for i in range(0, len(encoded) - seq_len, seq_len):
        inputs.append(encoded[i:i + seq_len])
        targets.append(encoded[i + 1:i + seq_len + 1])

    return (
        np.array(inputs),
        np.array(targets),
        char_to_idx,
        idx_to_char,
        len(chars),
    )


def generate(model, seed_text, char_to_idx, idx_to_char, length=200):
    """Generate text autoregressively."""
    model.eval()
    chars = [char_to_idx.get(c, 0) for c in seed_text]
    h = None

    # Process seed
    if len(chars) > 1:
        x = ng.Tensor(np.array([chars[:-1]]))
        _, h = model(x, h)

    result = list(seed_text)
    current_char = chars[-1]

    for _ in range(length):
        x = ng.Tensor(np.array([[current_char]]))
        logits, h = model(x, h)
        probs = logits.data[0, 0, :]
        # Temperature sampling
        probs = np.exp(probs - probs.max())
        probs = probs / probs.sum()
        current_char = np.random.choice(len(probs), p=probs)
        result.append(idx_to_char[current_char])

    return "".join(result)


def train():
    seq_len = 30
    inputs, targets, char_to_idx, idx_to_char, vocab_size = prepare_data(CORPUS, seq_len)

    model = CharRNN(vocab_size, hidden_size=64, embed_size=32)
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.003)

    print(f"Vocab size: {vocab_size}")
    print(f"Sequences: {len(inputs)}")
    print(f"Model parameters: {model.num_parameters():,}")

    epochs = 100
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        # Shuffle sequences
        perm = np.random.permutation(len(inputs))
        for i in perm:
            x = ng.Tensor(np.array([inputs[i]]))
            y = ng.Tensor(np.array([targets[i]]))

            optimizer.zero_grad()
            logits, _ = model(x)
            # Reshape for cross entropy
            logits_flat = logits.reshape(seq_len, vocab_size)
            targets_flat = y.reshape(seq_len)
            loss = criterion(logits_flat, targets_flat)
            loss.backward()
            clip_grad_norm(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(inputs)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
            sample = generate(model, "To ", char_to_idx, idx_to_char, length=100)
            print(f"  Sample: {sample}")
            print()

    print("\nFinal generation:")
    print(generate(model, "To be", char_to_idx, idx_to_char, length=300))


if __name__ == "__main__":
    train()

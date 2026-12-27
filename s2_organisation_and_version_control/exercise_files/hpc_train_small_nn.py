"""Train a small neural network on a synthetic two-circles classification task."""

import numpy as np


def make_circles(n_per_class: int = 200, noise: float = 0.08, seed: int = 42):
    """Generate two concentric circles: class 0 inside, class 1 outside."""
    rng = np.random.default_rng(seed)

    angles_inner = rng.uniform(0, 2 * np.pi, n_per_class)
    inner = 0.5 * np.column_stack([np.cos(angles_inner), np.sin(angles_inner)])
    inner += rng.normal(0, noise, inner.shape)

    angles_outer = rng.uniform(0, 2 * np.pi, n_per_class)
    outer = 1.5 * np.column_stack([np.cos(angles_outer), np.sin(angles_outer)])
    outer += rng.normal(0, noise, outer.shape)

    X = np.vstack([inner, outer])
    y = np.concatenate([np.zeros(n_per_class), np.ones(n_per_class)])[:, None]

    order = rng.permutation(len(X))
    return X[order], y[order]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def main() -> None:
    rng = np.random.default_rng(7)
    X, y = make_circles()
    n_samples, n_features = X.shape
    n_hidden = 16
    learning_rate = 0.5
    epochs = 3000

    # Two-layer MLP: 2 inputs -> 16 tanh units -> 1 sigmoid output.
    W1 = rng.normal(0, np.sqrt(2 / (n_features + n_hidden)), (n_features, n_hidden))
    b1 = np.zeros((1, n_hidden))
    W2 = rng.normal(0, np.sqrt(2 / (n_hidden + 1)), (n_hidden, 1))
    b2 = np.zeros((1, 1))

    print(f"Training samples: {n_samples}")
    print(f"Architecture: {n_features} -> {n_hidden} (tanh) -> 1 (sigmoid)")

    for epoch in range(1, epochs + 1):
        # Forward pass.
        hidden = np.tanh(X @ W1 + b1)
        output = sigmoid(hidden @ W2 + b2)

        eps = 1e-12
        loss = -np.mean(y * np.log(output + eps) + (1 - y) * np.log(1 - output + eps))

        # Backpropagation.
        d_output = (output - y) / n_samples
        dW2 = hidden.T @ d_output
        db2 = d_output.sum(axis=0, keepdims=True)
        d_hidden = (d_output @ W2.T) * (1 - hidden**2)
        dW1 = X.T @ d_hidden
        db1 = d_hidden.sum(axis=0, keepdims=True)

        # Gradient descent update.
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        if epoch == 1 or epoch % 500 == 0 or epoch == epochs:
            accuracy = np.mean((output >= 0.5) == y)
            print(f"epoch {epoch:4d}  loss {loss:.4f}  accuracy {accuracy:.3f}")

    final_accuracy = np.mean((output >= 0.5) == y)
    print(f"Final accuracy: {final_accuracy:.3f}")


if __name__ == "__main__":
    main()

import numpy as np
import struct
from model import (
    init_network, forward,
    save_model, softmax, relu, relu_derivative
)


def load_images(filename):
    with open(filename, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num, rows * cols)
        return images / 255.0  # normalize

def load_labels(filename):
    with open(filename, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels
    

def cross_entropy(y_pred, y_true):
    m = y_true.shape[0]
    return -np.mean(np.log(y_pred[range(m), y_true] + 1e-9))

def accuracy(X, y, weights, biases):
    probs = forward(X, weights, biases)
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y)


def train(X, y, layers, epochs=10, lr=0.01, batch_size=64):
    weights, biases = init_network(layers)

    n = X.shape[0]
    losses = []
    accuracies = []

    for epoch in range(epochs):
        perm = np.random.permutation(n)
        X, y = X[perm], y[perm]

        epoch_loss = 0.0
        batches = 0

        for i in range(0, n, batch_size):
            Xb = X[i:i+batch_size]
            yb = y[i:i+batch_size]
            m = Xb.shape[0]

            # ---------- Forward ----------
            activations = [Xb]
            Zs = []

            for j in range(len(weights)):
                Z = activations[-1] @ weights[j] + biases[j]
                Zs.append(Z)
                A = softmax(Z) if j == len(weights) - 1 else relu(Z)
                activations.append(A)

            # ---------- Loss ----------
            batch_loss = cross_entropy(activations[-1], yb)
            epoch_loss += batch_loss
            batches += 1

            # ---------- Backward ----------
            dZ = activations[-1]
            dZ[range(m), yb] -= 1
            dZ /= m

            for j in reversed(range(len(weights))):
                dW = activations[j].T @ dZ
                db = np.sum(dZ, axis=0, keepdims=True)

                if j > 0:
                    dA = dZ @ weights[j].T
                    dZ = dA * relu_derivative(Zs[j-1])

                weights[j] -= lr * dW
                biases[j] -= lr * db

        # ---------- Epoch metrics ----------
        avg_loss = epoch_loss / batches
        acc = accuracy(X, y, weights, biases)

        losses.append(avg_loss)
        accuracies.append(acc)

        print(
            f"Epoch {epoch+1}/{epochs} "
            f"Loss: {avg_loss:.4f} "
            f"Accuracy: {acc:.4f}"
        )

    save_model(weights, biases, layers)
    return losses, accuracies


layers = [784, 128, 64, 10]

X_train = load_images("Data/train-images.idx3-ubyte")
y_train = load_labels("Data/train-labels.idx1-ubyte")

losses, accuracies = train(X_train, y_train, layers, epochs=50)


import matplotlib.pyplot as plt

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(losses)
plt.title("Training Loss")
plt.xlabel("Epoch")

plt.subplot(1,2,2)
plt.plot(accuracies)
plt.title("Training Accuracy")
plt.xlabel("Epoch")

plt.show()

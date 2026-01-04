import numpy as np
import matplotlib.pyplot as plt
import struct
from model import forward, load_model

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

layers, weights, biases = load_model("model.npz")

X_test = load_images("Data/t10k-images.idx3-ubyte")
y_test = load_labels("Data/t10k-labels.idx1-ubyte")

def show_random_predictions(n=16):
    idxs = np.random.choice(len(X_test), n, replace=False)

    plt.figure(figsize=(8,8))
    for i, idx in enumerate(idxs):
        probs = forward(X_test[idx:idx+1], weights, biases)
        pred = np.argmax(probs)

        plt.subplot(4, 4, i+1)
        plt.imshow(X_test[idx].reshape(28,28), cmap="gray")
        plt.title(f"T:{y_test[idx]} P:{pred}")
        plt.axis("off")

    plt.suptitle("Random Test Predictions")
    plt.show()

show_random_predictions()

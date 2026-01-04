import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def init_network(layers):
    weights = []
    biases = []

    for i in range(len(layers) - 1):
        W = np.random.randn(layers[i], layers[i+1]) * np.sqrt(2 / layers[i])
        b = np.zeros((1, layers[i+1]))
        weights.append(W)
        biases.append(b)

    return weights, biases

def forward(X, weights, biases):
    A = X
    for i in range(len(weights)):
        Z = A @ weights[i] + biases[i]
        A = softmax(Z) if i == len(weights) - 1 else relu(Z)
    return A

def save_model(weights, biases, layers, filename="model.npz"):
    np.savez(
        filename,
        layers=np.array(layers),
        **{f"W{i}": weights[i] for i in range(len(weights))},
        **{f"b{i}": biases[i] for i in range(len(biases))}
    )

def load_model(filename="model.npz"):
    data = np.load(filename, allow_pickle=True)
    layers = data["layers"].tolist()

    weights = []
    biases = []

    for i in range(len(layers) - 1):
        weights.append(data[f"W{i}"])
        biases.append(data[f"b{i}"])

    return layers, weights, biases


import numpy as np


class SimpleANN:

    def __init__(self, input_size, hidden_size, output_size, lr=0.01):
        self.lr = lr

        self.W1 = np.random.randn(hidden_size, input_size) * 0.01
        self.b1 = np.zeros((hidden_size, 1))

        self.W2 = np.random.randn(output_size, hidden_size) * 0.01
        self.b2 = np.zeros((output_size, 1))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def softmax(self, x):
        e = np.exp(x - np.max(x))
        return e / np.sum(e, axis=0, keepdims=True)

    def train(self, X, y, epochs=500):

        n_samples = X.shape[1]
        n_classes = np.max(y) + 1

        Y = np.eye(n_classes)[y].T

        for _ in range(epochs):

            # forward
            Z1 = self.W1 @ X + self.b1
            A1 = self.sigmoid(Z1)

            Z2 = self.W2 @ A1 + self.b2
            A2 = self.softmax(Z2)

            # backward
            dZ2 = A2 - Y
            dW2 = (dZ2 @ A1.T) / n_samples
            db2 = np.mean(dZ2, axis=1, keepdims=True)

            dA1 = self.W2.T @ dZ2
            dZ1 = dA1 * A1 * (1 - A1)

            dW1 = (dZ1 @ X.T) / n_samples
            db1 = np.mean(dZ1, axis=1, keepdims=True)

            # update
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2

    def predict(self, X):
        A1 = self.sigmoid(self.W1 @ X + self.b1)
        A2 = self.softmax(self.W2 @ A1 + self.b2)
        return np.argmax(A2, axis=0)

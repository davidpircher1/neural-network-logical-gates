import numpy as np


# LINEAR LAYER
class Linear:
    def __init__(self, in_features, out_features, use_momentum=False, beta=0.9):
        self.W = np.random.randn(in_features, out_features)
        self.b = np.zeros((1, out_features))
        self.use_momentum = use_momentum
        self.beta = beta

        if self.use_momentum:
            self.vW = np.zeros_like(self.W)
            self.vb = np.zeros_like(self.b)

    def forward(self, x):
        self.x = x  # uložíme pre backward
        return x @ self.W + self.b

    def backward(self, grad_output):
        # gradienty
        self.dW = self.x.T @ grad_output
        self.db = np.sum(grad_output, axis=0, keepdims=True)

        # gradient pre predchádzajúcu vrstvu
        return grad_output @ self.W.T

    def update(self, lr):
        if self.use_momentum:
            # update s momentom
            self.vW = self.beta * self.vW + self.dW
            self.vb = self.beta * self.vb + self.db
            self.W -= lr * self.vW
            self.b -= lr * self.vb
        else:
            # update bez momenta
            self.W -= lr * self.dW
            self.b -= lr * self.db



# More layers

class Sigmoid:
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-x))
        return self.out

    def backward(self, grad_output):
        return grad_output * (self.out * (1 - self.out))


class Tanh:
    def forward(self, x):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad_output):
        return grad_output * (1 - self.out ** 2)


class ReLU:
    def forward(self, x):
        self.x = x
        return np.maximum(0, x)

    def backward(self, grad_output):
        return grad_output * (self.x > 0)


# MSE LOSS

class MSELoss:
    def forward(self, pred, target):
        self.pred = pred
        self.target = target
        return np.mean((pred - target) ** 2)

    def backward(self):
        return 2 * (self.pred - self.target) / self.pred.size


# MODEL

class Model:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update(self, lr):
        for layer in self.layers:
            if isinstance(layer, Linear):
                layer.update(lr)


# TRAIN

# XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([[0], [1], [1], [1]], dtype=float)


epochs = int(input("Zadajte pocet epoch: "))
lr = float(input("Zadajte lr: "))
momentum = bool(int(input("Zadajte momentum 1/0: ")))
beta = 0
if momentum:
    beta = float(input("Zadajte beta: "))

# model: 2 → 4 → 1, s momentom
model = Model([
    Linear(2, 4, momentum, beta),
    Tanh(),
    Linear(4, 1, momentum, beta),
    Sigmoid()
])

loss_fn = MSELoss()

import matplotlib.pyplot as plt

loss_history = []

for epoch in range(epochs):
    # forward
    pred = model.forward(X)
    print("===================")
    print(pred)
    loss = loss_fn.forward(pred, y)
    print(f"Loss: {loss*100}")

    # uloz loss do grafu
    loss_history.append(loss)

    # backward
    grad = loss_fn.backward()
    model.backward(grad)

    # update
    model.update(lr)

print("\nFINAL OUTPUT")
print(model.forward(X))

# GRAF LOSS
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.grid(True)
plt.show()


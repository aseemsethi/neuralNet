import numpy as np
from typing import List, Tuple, Dict


class SimpleNeuralNetwork:
    """A minimal fully-connected feedforward neural network with
    single hidden layers (or more) defined by a list of layer sizes.

    It stores weights and biases in lists and can perform forward
    propagation and a single step of backpropagation for mean squared
    error and a sigmoid activation.
    """

    def __init__(self, layer_sizes: List[int]):
        if len(layer_sizes) < 2:
            raise ValueError("Network must have at least input and output layers")
        self.layer_sizes = layer_sizes
        # weights[i] is an array of shape (layer_sizes[i], layer_sizes[i-1])
        self.weights = [np.random.randn(y, x) * 0.1
                        for x, y in zip(layer_sizes[:-1], layer_sizes[1:])]
        # biases[i] is a column vector of shape (layer_sizes[i+1], 1)
        self.biases = [np.zeros((y, 1)) for y in layer_sizes[1:]]

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def sigmoid_prime(z: np.ndarray) -> np.ndarray:
        s = SimpleNeuralNetwork.sigmoid(z)
        return s * (1 - s)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """Perform a forward pass. Returns output and lists of activations and z vectors."""
        activation = x.reshape(-1, 1)
        activations = [activation]
        zs = []
        for w, b in zip(self.weights, self.biases):
            z = w @ activation + b
            zs.append(z)
            activation = self.sigmoid(z)
            activations.append(activation)
        return activation, activations, zs

    def backprop(self, x: np.ndarray, y: np.ndarray, learning_rate: float = 0.1) -> None:
        """Perform one step of gradient descent using backpropagation for a single example."""
        # forward pass
        output, activations, zs = self.forward(x)
        # compute output error (mean squared error derivative)
        delta = (output - y.reshape(-1, 1)) * self.sigmoid_prime(zs[-1])

        # gradients lists
        nabla_b = [np.zeros_like(b) for b in self.biases]
        nabla_w = [np.zeros_like(w) for w in self.weights]

        nabla_b[-1] = delta
        nabla_w[-1] = delta @ activations[-2].T

        # backpropagate the error
        for l in range(2, len(self.layer_sizes)):
            z = zs[-l]
            sp = self.sigmoid_prime(z)
            delta = (self.weights[-l+1].T @ delta) * sp
            nabla_b[-l] = delta
            nabla_w[-l] = delta @ activations[-l-1].T

        # update parameters
        self.weights = [w - (learning_rate * nw)
                        for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - (learning_rate * nb)
                       for b, nb in zip(self.biases, nabla_b)]

    def to_dict(self) -> Dict:
        # convert weights and biases to nested lists for JSON serialization
        return {
            "layer_sizes": self.layer_sizes,
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "SimpleNeuralNetwork":
        net = cls(data["layer_sizes"])
        net.weights = [np.array(w) for w in data.get("weights", [])]
        net.biases = [np.array(b) for b in data.get("biases", [])]
        return net

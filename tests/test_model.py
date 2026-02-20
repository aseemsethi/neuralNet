import sys
import os
# ensure project root is on path so backend package can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from backend.model import SimpleNeuralNetwork

def test_forward_and_backprop():
    net = SimpleNeuralNetwork([2, 3, 1])
    # simple input and target
    x = np.array([0.5, -0.2])
    y = np.array([0.1])
    out1, _, _ = net.forward(x)
    net.backprop(x, y, learning_rate=0.5)
    out2, _, _ = net.forward(x)
    # after one step with gradient descent on MSE, output should change
    assert not np.allclose(out1, out2)

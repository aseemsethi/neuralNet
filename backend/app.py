from flask import Flask, request, jsonify, abort
from flask_cors import CORS

# when executing this file directly (python backend/app.py) the parent
# directory isn't automatically on sys.path, which makes `import backend`
# fail.  Add the repo root to path so imports work in both test and run
# modes.
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.model import SimpleNeuralNetwork
import numpy as np
import json

# tell Flask where to find static frontend files (the html/js/css)
# we point at the sibling `frontend/` directory so that `app.send_static_file`
# can serve index.html and related assets.  static_url_path set to '' makes
# them available at the root path (`/`).
app = Flask(__name__, static_folder=os.path.abspath(os.path.join(os.path.dirname(__file__), '../frontend')), static_url_path='')
CORS(app)  # allow cross-origin during development when serving separately

# keep a single network instance in memory for simplicity
network: SimpleNeuralNetwork | None = None

@app.route("/api/build_network", methods=["POST"])
def build_network():
    global network
    data = request.get_json()
    if not data or "layers" not in data:
        abort(400, description="JSON body must include 'layers' list")
    layers = data["layers"]
    if not isinstance(layers, list) or len(layers) < 2:
        abort(400, description="'layers' must be a list of at least length 2")
    try:
        network = SimpleNeuralNetwork([int(x) for x in layers])
    except Exception as e:
        abort(400, description=str(e))
    return jsonify({"status": "ok", "network": network.to_dict()})

@app.route("/api/train_step", methods=["POST"])
def train_step():
    global network
    if network is None:
        abort(400, description="Network has not been built")
    # for demo purposes we'll train on random data
    inp = np.random.randn(network.layer_sizes[0])
    target = np.random.randn(network.layer_sizes[-1])
    learning_rate = float(request.args.get("lr", 0.1))
    # capture previous weights before modification
    prev_weights = [w.copy() for w in network.weights]
    # compute output and error before updating weights
    output, _, _ = network.forward(inp)
    error = float(np.mean((output - target.reshape(-1, 1)) ** 2))
    network.backprop(inp, target, learning_rate=learning_rate)
    resp = {"network": network.to_dict(), "error": error,
            "previous_network": {"layer_sizes": network.layer_sizes,
                                  "weights": [w.tolist() for w in prev_weights]}}
    return jsonify(resp)

@app.route("/api/train_full", methods=["POST"])
def train_full():
    global network
    if network is None:
        abort(400, description="Network has not been built")
    steps = int(request.args.get("steps", 100))
    lr = float(request.args.get("lr", 0.1))
    last_error = None
    for _ in range(steps):
        inp = np.random.randn(network.layer_sizes[0])
        target = np.random.randn(network.layer_sizes[-1])
        output, _, _ = network.forward(inp)
        last_error = float(np.mean((output - target.reshape(-1, 1)) ** 2))
        network.backprop(inp, target, learning_rate=lr)
    return jsonify({"network": network.to_dict(), "error": last_error})


@app.route('/')
def index():
    return app.send_static_file('index.html')

if __name__ == "__main__":
    # default port 5000 keeps consistency with earlier docs/web fetches
    app.run(debug=True, port=5000)

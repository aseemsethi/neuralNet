# neuralNet

A simple experimental application demonstrating a **Python backend** with a **D3.js frontend** that lets users build and train toy neural networks in the browser.

## Getting started

1. **Install Python dependencies**:
   ```bash
   python -m venv venv       # create virtual environment
   source venv/bin/activate  # macOS/Linux
   pip install -r requirements.txt
   ```

2. **Run the backend** (from the project root):
   ```bash
   python backend/app.py      # or, equivalently, ``python -m backend.app``
   ```
   Flask is configured to serve the frontend files from `../frontend`.
   After startup you can visit `http://localhost:5000/` (or the forwarded
   address provided by your environment) and the HTML application will load.
   The backend still exposes `/api` endpoints for
   neural network actions and reports JSON responses.

   **Troubleshooting**
   * Make sure the backend process is running before interacting with the
     page; if it isn't reachable the fetch calls will fail silently.  The
     developer console will show network errors such as "Failed to fetch".
   * When the frontend is loaded from a different origin (e.g. via port
     forwarding or `python -m http.server`), the client now uses a relative
     API base (`/api`) instead of hard‑coding `localhost`.  This ensures the
     fetches go to the same host that served the page, which is important in
     remote environments such as Codespaces where `localhost` refers to your
     local machine rather than the server container.

3. **Open the frontend**:
   Serve `frontend/index.html` with any static server, e.g.:
   ```bash
   cd frontend
   python -m http.server 8000
   ```
   Then visit <http://localhost:8000> in your browser.

4. **Train**: Use the form to build a network; then use the "Step Training" or "Run Training" buttons. The current simulation displays link colors (green/red) and thickness proportional to weight magnitude; **numeric weight labels** (slightly enlarged for readability) are also shown on each connection. The visualization area has been expanded to 1600×800 pixels so larger networks are easier to inspect. Layers are now spaced farther apart horizontally to reduce label overlap; labels also receive a tiny vertical shift based on neuron indices to keep them from stacking. The page shows the most recent mean‑squared error value next to the controls.

   *If clicking **Build Network** appears to do nothing, open the browser's developer console (Ctrl+Shift+I) and look for logging or errors.*

After each training step the previous weights are briefly shown as grey lines beneath the current links, allowing you to compare how the weights changed on that step.

The javascript that drives the UI is located in `frontend/app.js` to avoid inline script restrictions in certain hosting environments.
## Development

- Add new endpoints in `backend/app.py` and corresponding logic in `backend/model.py`.
- Frontend logic lives in `frontend/app.js` (loaded by `index.html`); D3 is loaded from CDN.
- Tests are currently under `tests/`; run with `pytest` from the repo root.

The frontend provides controls for specifying the number of layers and neurons, building a fully connected network, and stepping through or running a simulated training process. The backend exposes minimal JSON APIs and contains a tiny `SimpleNeuralNetwork` implementation using NumPy.

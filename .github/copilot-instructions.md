# Repository Overview

`neuralNet` is an experimental toy application with a **Python/NumPy backend** and a **D3.js frontend**. Users specify network architecture through a form, build a fully connected model, and then step or run a training simulation. The backend currently uses Flask and exposes minimal JSON APIs; the frontend is a single `index.html` file that draws the network and interacts with the server.

## Big‑Picture Architecture

- **Backend**: placed under `backend/`. Entry point is `backend/app.py` (Flask). The network logic lives in `backend/model.py` (`SimpleNeuralNetwork`).
- **Frontend**: files live in `frontend/`; `index.html` loads D3.v7 from CDN and contains inline JavaScript for UI and drawing. Static assets are served separately (e.g. via `python -m http.server`) or can be served by the Flask app if extended.
- **Data flow**: UI collects layer counts → POST `/api/build_network` → server instantiates network and returns serialized JSON. Training actions call `/api/train_step` or `/api/train_full`. Responses include updated weight/bias arrays for re‑drawing the network and potentially animating weight changes.

## Key Components & Patterns

- **`SimpleNeuralNetwork`**: supports arbitrary layer lengths, uses sigmoid activation, contains `forward`, `backprop`, and serialization helpers. Numeric arrays are converted to/from nested lists for JSON.
- **API endpoints** in `app.py`: validation occurs on incoming JSON; a global `network` variable holds the single model instance for development simplicity. Training endpoints generate random input/target pairs.
- **Frontend logic**: "build", "step", and "run" buttons are wired to fetch calls. The `drawNetwork` function calculates positions and draws nodes/links with D3, styling links' stroke width and color based on their associated weights and adding text labels with numeric weight values. It also applies a horizontal spacing multiplier to keep layers apart and prevent label collisions. The page shows the most recent training error returned by the backend. `index.html` is the canonical example for future UI work.

## Developer Workflows

1. **Setup**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/macOS
   pip install -r requirements.txt
   ```
2. **Run server**: `python backend/app.py` (debug mode by default on port 5000). CORS is enabled to allow `http://localhost:8000` frontend during development.
3. **Serve frontend**: run `python -m http.server 8000` inside `frontend/` and open `http://localhost:8000`.
4. **Tests**: execute `pytest` from the repo root; current tests live in `tests/`.

Maintain these instructions if new scripts, Dockerfiles, or build tools are added.

## Project‑Specific Conventions

- **Python**: adhere to PEP 8, use type hints, and isolate logic in modules under `backend/`. Keep request handlers simple; heavy computation belongs in `model.py` or new service modules.
- **Frontend**: vanilla JS and D3 only; avoid frameworks (React/Vue) unless explicitly requested later. Place all UI code in `index.html` for now; separate `.js` files if complexity grows. Use global variables (e.g. `currentNetwork`) sparingly and make state explicit in fetch callbacks.
- **Serialization**: always convert NumPy arrays to plain lists before JSONifying. The `to_dict`/`from_dict` helpers in the network class are the pattern to follow.
- **Network state**: stored in-memory; persistence (e.g. saving to disk) is deferred until a real dataset is added. If additional stateful endpoints are created, update this file accordingly.

## Integration Points & Dependencies

- Dependencies: Flask, Flask-CORS, NumPy. Add to `requirements.txt` and pin versions when stability matters.
- No external services are currently used. Rest API is `/api/*`. Frontend fetches use a relative path (`/api`) so they automatically target the host that served the page; adjust base URLs if that changes.

## How to Help as an AI Agent

- **Bootstrap and extend**: start by adding or editing endpoints in `backend/app.py` and corresponding model logic. When you add frontend controls or visualizations, modify `frontend/index.html` or add separate JS/CSS files.
- **Keep README in sync**: any new commands or developer requirements should be added to README.md.
- **Follow existing patterns**: the simplest possible working example is preferred; mimic the structure of `SimpleNeuralNetwork` for any new models and the fetch-based API interactions seen in `index.html`.
- **Explicit assumptions**: since the codebase is small, write comments and commit messages explaining decisions (e.g. why random data is used in training endpoints).
- **Ask the maintainer**: if in doubt about architectural direction (Flask vs FastAPI, CORS policies, adding frontend frameworks), raise questions rather than guessing.

> _This file was generated to help automated coding agents quickly understand the current repository state. Please review and flag any omissions or outdated guidance._

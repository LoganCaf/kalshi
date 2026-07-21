# KalshiPredict

Research code for training and evaluating a Transformer DQN agent on prediction-market time series. The repository includes the environment, model and agent implementations, synthetic-data generation, and a smoke rollout that works without account credentials.

## Engineering Work

- Custom prediction-market environment and reward loop.
- Transformer DQN and replay-based agent implementations in PyTorch.
- Synthetic market generator for deterministic smoke testing.
- GPU-ready training entrypoints and TensorBoard/PyTorch Lightning support.
- Environment-based credential handling for optional market-data collection.

## Quickstart

Generate a small synthetic `markets_by_event.npz` and run a smoke rollout:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/make_sample_markets_npz.py
python scripts/smoke_rollout.py
```

## Training

`main.py` contains the training loop and model definition. Training a meaningful agent requires real market data and compute (GPU recommended).

## Repository Map

- `game.py`: environment state, actions, and reward transitions.
- `agent.py`: DQN agent and replay workflow.
- `main.py`: Transformer DQN training entrypoint.
- `scripts/`: synthetic-data and smoke-test utilities.
- `kalshi-starter-code-python/`: optional API client and data-ingestion utilities.

Credentials, account identifiers, real datasets, model checkpoints, and PEM files are excluded from version control.

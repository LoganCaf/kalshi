# KalshiPredict (Public)

Research code for training an RL agent (Transformer DQN) on prediction-market time series.

This public version intentionally excludes:
- Any private API keys / PEM files
- Trained checkpoints
- Real market datasets

## Quickstart (no real data)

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

## Security

Never commit API keys, private keys, access tokens, or real account identifiers. This repo ships only `.env.example` templates.


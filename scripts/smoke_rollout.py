from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game import Game


def main() -> None:
    env = Game()
    state, _ = env.reset()

    total_reward = 0.0
    steps = 0
    done = False

    while not done:
        action = random.randint(0, 12)
        state, reward, done, _, _ = env.step(action)
        total_reward += float(reward)
        steps += 1

    print(f"Finished episode in {steps} steps. Total reward={total_reward:.4f}, final worth={env.getWorth():.4f}")


if __name__ == "__main__":
    main()

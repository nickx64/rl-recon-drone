"""Wyniki agentów bazowych (losowy, zachłanny) -> results/baselines_<mapa>.csv

    python -m src.evaluate_baselines
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .baselines import GreedyAgent, RandomAgent
from .drone_env import DroneEnv

RESULTS = Path(__file__).resolve().parent.parent / "results"
EVENTS = ["success", "battery", "radar", "patrol", "timeout"]


def run(env, agent, n):
    events, returns, steps = Counter(), [], []
    for _ in range(n):
        env.reset()
        total = 0
        while True:
            _, r, terminated, truncated, info = env.step(agent.act(env))
            total += r
            if terminated or truncated:
                break
        events[info["event"]] += 1
        returns.append(total)
        steps.append(env.t)
    return events, returns, steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", default="easy")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    RESULTS.mkdir(exist_ok=True)
    env = DroneEnv(args.map)
    env.reset(seed=args.seed)
    rows = []
    for name, agent in [("losowy", RandomAgent(args.seed)), ("zachlanny", GreedyAgent())]:
        events, returns, steps = run(env, agent, args.episodes)
        row = {"agent": name, "mean_return": round(float(np.mean(returns)), 2),
               "std_return": round(float(np.std(returns)), 2), "mean_steps": round(float(np.mean(steps)), 1)}
        row.update({e: events[e] / args.episodes for e in EVENTS})
        rows.append(row)
        print(row)

    out = RESULTS / f"baselines_{args.map}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Zapisano {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()

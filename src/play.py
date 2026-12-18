"""Podgląd jednego epizodu w terminalu, krok po kroku.

    python -m src.play --agent random
    python -m src.play --agent greedy
    python -m src.play --agent q --no-battery      # wczytuje results/q_easy_nobattery.npy

Legenda: D dron, P patrol, B baza, 1-3 cele (+ = już sfotografowany),
L ładowarka, R radar, Z korytarz (po zamknięciu #), # przeszkoda.
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np

from .baselines import GreedyAgent, RandomAgent
from .drone_env import ACTION_NAMES, DroneEnv
from .q_learning import epsilon_greedy

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["random", "greedy", "q"], default="greedy")
    p.add_argument("--map", default="easy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--delay", type=float, default=0.25, help="pauza między krokami [s]")
    p.add_argument("--no-battery", dest="battery", action="store_false")
    p.add_argument("--no-radar", dest="radar", action="store_false")
    p.add_argument("--no-patrol", dest="patrol", action="store_false")
    args = p.parse_args()

    env = DroneEnv(args.map, battery=args.battery, radar=args.radar, patrol=args.patrol)
    s = env.reset(seed=args.seed)

    if args.agent == "random":
        agent = RandomAgent(args.seed)
        choose = lambda s: agent.act(env)
    elif args.agent == "greedy":
        agent = GreedyAgent()
        choose = lambda s: agent.act(env)
    else:
        name = "_".join([args.map]
                        + ([] if args.battery else ["nobattery"])
                        + ([] if args.radar else ["noradar"])
                        + ([] if args.patrol else ["nopatrol"]))
        Q = np.load(RESULTS / f"q_{name}.npy")
        rng = random.Random(args.seed)
        choose = lambda s: epsilon_greedy(Q, s, 0.0, rng)

    total = 0
    print(env.render(), "\n")
    while True:
        a = choose(s)
        s, r, terminated, truncated, info = env.step(a)
        total += r
        print(f"akcja: {ACTION_NAMES[a]:7s} nagroda: {r:+d}   suma: {total:+d}")
        print(env.render(), "\n")
        time.sleep(args.delay)
        if terminated or truncated:
            print(f"KONIEC: {info['event']}, zwrot = {total}, kroków = {env.t}")
            break


if __name__ == "__main__":
    main()

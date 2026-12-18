"""Uczenie agenta Q(0)-learning -- odpowiednik pętli głównej z Q_0_learning.py.

Tak jak w laboratorium: REPETITIONS niezależnych powtórzeń (za każdym razem
nowa, wyzerowana tablica Q), w każdym EPISODES epizodów, a na koniec wykres
uśredniony po powtórzeniach.

Przykłady:
    python -m src.train --no-battery                 # szybka wersja uproszczona
    python -m src.train --episodes 300000 --no-radar --no-patrol
    python -m src.train --episodes 1500000           # pełne środowisko (kilka minut)
"""

import argparse
import csv
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .drone_env import DroneEnv
from .q_learning import epsilon_greedy, train

RESULTS = Path(__file__).resolve().parent.parent / "results"


def evaluate(env, Q, n=200, seed=12345):
    """Faza ewaluacji: epsilon = 0 (bez eksploracji), bez uczenia."""
    rng = random.Random(seed)
    env.reset(seed=seed)
    events, returns, steps = Counter(), [], []
    for _ in range(n):
        s, total, k = env.reset(), 0.0, 0
        while True:
            s, r, terminated, truncated, info = env.step(epsilon_greedy(Q, s, 0.0, rng))
            total += r
            k += 1
            if terminated or truncated:
                break
        events[info["event"]] += 1
        returns.append(total)
        steps.append(k)
    return events, float(np.mean(returns)), float(np.mean(steps))


def variant_name(args):
    parts = [args.map]
    if not args.battery:
        parts.append("nobattery")
    if not args.radar:
        parts.append("noradar")
    if not args.patrol:
        parts.append("nopatrol")
    return "_".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", default="easy")
    p.add_argument("--episodes", type=int, default=20000)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-battery", dest="battery", action="store_false")
    p.add_argument("--no-radar", dest="radar", action="store_false")
    p.add_argument("--no-patrol", dest="patrol", action="store_false")
    args = p.parse_args()

    name = variant_name(args)
    RESULTS.mkdir(exist_ok=True)
    env = DroneEnv(args.map, battery=args.battery, radar=args.radar, patrol=args.patrol)
    print(f"Wariant: {name}, stanów: {env.n_states}, akcji: {env.n_actions}")

    R, N = args.repetitions, args.episodes
    returns = np.zeros((R, N))
    steps = np.zeros((R, N))
    success = np.zeros((R, N))
    for rep in range(R):
        t = time.time()
        Q, ret, st, ev = train(env, N, args.alpha, args.gamma, args.epsilon, seed=args.seed + rep)
        returns[rep], steps[rep] = ret, st
        success[rep] = [e == "success" for e in ev]
        events, mean_ret, mean_steps = evaluate(env, Q)
        print(f"  powtórzenie {rep + 1}/{R}: {time.time() - t:.0f} s, "
              f"ewaluacja (ε=0): {dict(events)}, śr. zwrot {mean_ret:.1f}, śr. kroków {mean_steps:.0f}")

    np.save(RESULTS / f"q_{name}.npy", Q)       # tablica Q z ostatniego powtórzenia

    # uśrednianie: po powtórzeniach (jak steps_aver_ w labie) i w blokach epizodów
    block = max(1, N // 100)
    def smooth(x):
        m = x.mean(axis=0)
        return m[: len(m) // block * block].reshape(-1, block).mean(axis=1)
    x = np.arange(len(smooth(returns))) * block

    with open(RESULTS / f"train_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "mean_return", "success_rate", "mean_steps"])
        for row in zip(x, smooth(returns), smooth(success), smooth(steps)):
            w.writerow([int(row[0])] + [round(float(v), 4) for v in row[1:]])

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(x, smooth(returns)); ax[0].set_ylabel("Średni zwrot")
    ax[1].plot(x, smooth(success)); ax[1].set_ylabel("Odsetek sukcesów"); ax[1].set_ylim(-0.02, 1.02)
    ax[2].plot(x, smooth(steps)); ax[2].set_ylabel("Średnia liczba kroków")
    for a in ax:
        a.set_xlabel("Epizod"); a.grid(alpha=0.3)
    fig.suptitle(f"Q(0)-learning, mapa {name}: α={args.alpha}, γ={args.gamma}, ε={args.epsilon}, "
                 f"średnia z {R} powtórzeń (ε-zachłanny, w trakcie uczenia)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"train_{name}.png", dpi=120)
    print(f"Zapisano: results/train_{name}.png, .csv, q_{name}.npy")


if __name__ == "__main__":
    main()

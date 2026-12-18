"""Algorytm Q(0)-learning -- przeniesiony 1:1 ze skryptu Q_0_learning.py z laboratorium.

Różnice w stosunku do laboratorium:
  * get_s_GRID(s, a, ...) i r = rt[k][l]  ->  env.step(a)
  * warunek `s != s_TERMINAL`              ->  flagi terminated / truncated
  * po obcięciu limitem kroków (truncated) dalej korzystamy z max Q(s', .),
    bo stan s' nie jest prawdziwym końcem misji (sekcja 3.6 raportu).
"""

import random

import numpy as np

from .drone_env import ACTIONS, DroneEnv


def epsilon_greedy(Q: np.ndarray, s: int, epsilon: float, rng: random.Random) -> int:
    """Jak w laboratorium: remisy rozstrzygane losowo, z prawd. epsilon akcja losowa."""
    if rng.random() < epsilon:
        return rng.choice(ACTIONS)
    q = Q[s]
    greedy_actions = np.flatnonzero(q == q.max())
    return int(rng.choice(greedy_actions))


def run_episode_q_learning(env, Q, alpha, gamma, epsilon, rng, learn=True):
    """Jeden epizod. Zwraca (zwrot, liczba kroków, zdarzenie końcowe)."""
    s = env.reset()
    total_r, steps = 0.0, 0
    while True:
        a = epsilon_greedy(Q, s, epsilon, rng)          # krok 5 algorytmu 1
        s_prime, r, terminated, truncated, info = env.step(a)   # kroki 6-7

        if learn:
            if not terminated:                            # kroki 8-11
                delta = r + gamma * Q[s_prime].max() - Q[s, a]
            else:
                delta = r - Q[s, a]
            Q[s, a] += alpha * delta                      # krok 12

        total_r += r
        steps += 1
        s = s_prime                                       # krok 13
        if terminated or truncated:
            return total_r, steps, info["event"]


def train(env: DroneEnv, episodes: int, alpha=0.1, gamma=0.99, epsilon=0.1, seed=None):
    rng = random.Random(seed)
    env.reset(seed=seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = np.zeros(episodes)
    steps = np.zeros(episodes, dtype=int)
    events = []
    for ep in range(episodes):
        returns[ep], steps[ep], ev = run_episode_q_learning(env, Q, alpha, gamma, epsilon, rng)
        events.append(ev)
    return Q, returns, steps, events

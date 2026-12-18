"""Agenci bazowi: losowy i zachłanny.

Losowy  -- wybiera akcję z rozkładu jednostajnego; dolna granica wyników.
Zachłanny -- leci najkrótszą drogą (BFS) do najbliższego niesfotografowanego
celu, a po zebraniu wszystkich do bazy. Ignoruje baterię, radary i patrol,
więc reprezentuje "rozsądną" strategię bez uczenia i bez planowania.
"""

import random
from collections import deque

from .drone_env import ACTIONS, MOVES, WAIT, DroneEnv


class RandomAgent:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, env: DroneEnv) -> int:
        return self.rng.choice(ACTIONS)


class GreedyAgent:
    def act(self, env: DroneEnv) -> int:
        m = env.map
        if env.all_photographed():
            goals = {m.base}
        else:
            goals = {t for k, t in enumerate(m.targets) if not env.mask & (1 << k)}
        a = first_step_bfs(env, env.pos, goals)
        return WAIT if a is None else a


def first_step_bfs(env: DroneEnv, start, goals) -> int | None:
    """Pierwsza akcja na najkrótszej drodze ze `start` do najbliższego pola z `goals`."""
    queue = deque([start])
    first = {start: None}          # pole -> pierwsza akcja, którą do niego doszliśmy
    while queue:
        p = queue.popleft()
        if p in goals and p != start:
            return first[p]
        for a in ACTIONS:
            if a == WAIT:
                continue
            di, dj = MOVES[a]
            q = (p[0] + di, p[1] + dj)
            if q not in first and env.is_free(q):
                first[q] = a if p == start else first[p]
                queue.append(q)
    return None


def bfs_distance(env: DroneEnv, start, goal) -> int | None:
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        p, d = queue.popleft()
        if p == goal:
            return d
        for a in ACTIONS[:4]:
            di, dj = MOVES[a]
            q = (p[0] + di, p[1] + dj)
            if q not in seen and env.is_free(q):
                seen.add(q)
                queue.append((q, d + 1))
    return None

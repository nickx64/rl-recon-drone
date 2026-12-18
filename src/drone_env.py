"""Środowisko: dron zwiadowczy na siatce.

Odpowiednik funkcji get_s_GRID + tablicy rt z laboratorium, ale z baterią,
radarami, patrolem i zamykanym korytarzem. Interfejs jak w Gymnasium:

    s = env.reset(seed)
    s_prime, r, terminated, truncated, info = env.step(a)

Stan s jest liczbą całkowitą (patrz state_encoder.py), więc można go wprost
użyć jako indeksu wiersza tablicy Q.
"""

import random

from .map_loader import Map, load_map
from .state_encoder import StateEncoder

# Kolejność akcji jak w laboratorium: moves = [lewo, prawo, góra, dół] + czekaj
LEFT, RIGHT, UP, DOWN, WAIT = 0, 1, 2, 3, 4
ACTIONS = [LEFT, RIGHT, UP, DOWN, WAIT]
ACTION_NAMES = ["lewo", "prawo", "góra", "dół", "czekaj"]
MOVES = {LEFT: (0, -1), RIGHT: (0, 1), UP: (-1, 0), DOWN: (1, 0), WAIT: (0, 0)}

# Nagrody (tabela 3 w raporcie)
R_STEP = -1
R_INVALID = -2
R_TARGET = 10
R_SUCCESS = 50
R_FAIL = -50


class DroneEnv:
    def __init__(self, map_name: str = "easy", battery=True, radar=True, patrol=True):
        """Przełączniki battery/radar/patrol pozwalają budować środowisko
        stopniowo i sprawdzać, który element utrudnia uczenie."""
        self.map: Map = load_map(map_name)
        self.use_battery, self.use_radar, self.use_patrol = battery, radar, patrol
        self.enc = StateEncoder(self.map)
        self.n_states = self.enc.n_states
        self.n_actions = len(ACTIONS)
        self.rng = random.Random()
        self.reset()

    # ------------------------------------------------------------------ API

    def reset(self, seed: int | None = None) -> int:
        if seed is not None:
            self.rng.seed(seed)
        m = self.map
        self.pos = m.base
        self.energy = m.E_max
        self.mask = 0          # bit k-1 ustawiony = cel k sfotografowany
        self.phi = 0           # faza patrolu
        self.t = 0
        return self.state()

    def step(self, a: int):
        m = self.map
        info = {"event": None}
        r = R_STEP
        old_pos = self.pos
        old_patrol = self.patrol_pos()

        # 1. nowa pozycja (akcja niepoprawna = zostajemy w miejscu)
        di, dj = MOVES[a]
        new_pos = (old_pos[0] + di, old_pos[1] + dj)
        if a != WAIT and not self.is_free(new_pos):
            new_pos = old_pos
            r += R_INVALID
            info["invalid"] = True
        self.pos = new_pos

        # 2. energia
        if not self.use_battery:
            pass
        elif a == WAIT and self.pos in m.chargers:
            self.energy = min(self.energy + m.charge_rate, m.E_max)
        else:
            self.energy -= 1

        # 3. ruch patrolu
        if self.use_patrol:
            self.phi = (self.phi + 1) % m.T_p
        self.t += 1
        new_patrol = self.patrol_pos()

        # 4. kolizja z patrolem (to samo pole albo zamiana miejscami)
        if self.use_patrol and (self.pos == new_patrol
                                or (self.pos == old_patrol and old_pos == new_patrol)):
            return self._end(r + R_FAIL, "patrol", info)

        # 5. zdjęcie celu
        for k, target in enumerate(m.targets):
            if self.pos == target and not self.mask & (1 << k):
                self.mask |= 1 << k
                r += R_TARGET
                info["photo"] = k + 1

        # 6. radar
        if self.use_radar and self.pos in m.radars and self.rng.random() < m.p_detect:
            return self._end(r + R_FAIL, "radar", info)

        # 7. warunki końca
        if self.pos == m.base and self.all_photographed():
            return self._end(r + R_SUCCESS, "success", info)
        if self.energy <= 0:
            return self._end(r + R_FAIL, "battery", info)
        truncated = self.t >= m.T_max
        if truncated:
            info["event"] = "timeout"
        return self.state(), r, False, truncated, info

    # ------------------------------------------------------------- pomocnicze

    def state(self) -> int:
        i, j = self.pos
        return self.enc.encode(i, j, self.energy, self.mask, self.phi)

    def patrol_pos(self) -> tuple[int, int] | None:
        return self.map.patrol_route[self.phi] if self.use_patrol else None

    def corridor_closed(self) -> bool:
        return bool(self.mask & 1)        # cel 1 sfotografowany

    def all_photographed(self) -> bool:
        return self.mask == (1 << self.map.K) - 1

    def is_free(self, p: tuple[int, int]) -> bool:
        m = self.map
        i, j = p
        if not (0 <= i < m.H and 0 <= j < m.W):
            return False
        if p in m.walls:
            return False
        if p == m.corridor and self.corridor_closed():
            return False
        return True

    def _end(self, r, event, info):
        info["event"] = event
        # energia może spaść do -1 przy ostatnim kroku; obcinamy, żeby kod stanu był poprawny
        self.energy = max(self.energy, 0)
        return self.state(), r, True, False, info

    def render(self) -> str:
        """Mapa jako tekst: D = dron, P = patrol, Z zamknięty pokazany jako #."""
        m = self.map
        rows = []
        for i in range(m.H):
            row = ""
            for j in range(m.W):
                c = m.grid[i][j]
                if (i, j) == m.corridor and self.corridor_closed():
                    c = "#"
                if c.isdigit() and self.mask & (1 << (int(c) - 1)):
                    c = "+"                       # cel już sfotografowany
                if (i, j) == self.patrol_pos():
                    c = "P"
                if (i, j) == self.pos:
                    c = "D"
                row += c + " "
            rows.append(row)
        done = [k + 1 for k in range(m.K) if self.mask & (1 << k)]
        rows.append(f"t={self.t}  bateria={self.energy}/{m.E_max}  zdjęcia={done}")
        return "\n".join(rows)

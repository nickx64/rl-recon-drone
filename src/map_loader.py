"""Wczytywanie mapy z plików maps/<nazwa>.txt i maps/<nazwa>.json.

Plik .txt to siatka znaków (odpowiednik tablicy `rt` z laboratorium):
    B  baza (start i meta)
    1..9  cele do sfotografowania
    L  stacja ładowania
    R  strefa radarowa
    Z  korytarz zamykany po sfotografowaniu celu 1
    #  przeszkoda
    .  wolne pole

Plik .json zawiera parametry: E_max, charge_rate, p_detect, T_max
oraz trasę patrolu jako listę pól [wiersz, kolumna] (jeden pełny cykl).
"""

import json
from dataclasses import dataclass
from pathlib import Path

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"


@dataclass
class Map:
    name: str
    grid: list[str]            # grid[wiersz][kolumna]
    H: int                     # liczba wierszy
    W: int                     # liczba kolumn
    base: tuple[int, int]
    targets: list[tuple[int, int]]   # targets[0] to cel nr 1
    chargers: set[tuple[int, int]]
    radars: set[tuple[int, int]]
    walls: set[tuple[int, int]]
    corridor: tuple[int, int] | None
    patrol_route: list[tuple[int, int]]
    E_max: int
    charge_rate: int
    p_detect: float
    T_max: int

    @property
    def K(self) -> int:
        return len(self.targets)

    @property
    def T_p(self) -> int:
        return len(self.patrol_route)


def load_map(name: str) -> Map:
    grid = (MAPS_DIR / f"{name}.txt").read_text().split()
    params = json.loads((MAPS_DIR / f"{name}.json").read_text())

    H, W = len(grid), len(grid[0])
    assert all(len(row) == W for row in grid), "wszystkie wiersze mapy muszą mieć tę samą długość"

    base = None
    targets: dict[int, tuple[int, int]] = {}
    chargers, radars, walls = set(), set(), set()
    corridor = None
    for i, row in enumerate(grid):
        for j, c in enumerate(row):
            if c == "B":
                base = (i, j)
            elif c.isdigit():
                targets[int(c)] = (i, j)
            elif c == "L":
                chargers.add((i, j))
            elif c == "R":
                radars.add((i, j))
            elif c == "#":
                walls.add((i, j))
            elif c == "Z":
                corridor = (i, j)
            elif c != ".":
                raise ValueError(f"nieznany znak {c!r} w ({i},{j})")

    assert base is not None, "mapa musi mieć bazę B"
    assert sorted(targets) == list(range(1, len(targets) + 1)), "cele muszą być numerowane 1..K"

    route = [tuple(p) for p in params["patrol_route"]]
    for p in route:
        assert p not in walls, f"trasa patrolu przechodzi przez przeszkodę {p}"

    return Map(
        name=name, grid=grid, H=H, W=W, base=base,
        targets=[targets[k] for k in sorted(targets)],
        chargers=chargers, radars=radars, walls=walls, corridor=corridor,
        patrol_route=route,
        E_max=params["E_max"], charge_rate=params["charge_rate"],
        p_detect=params["p_detect"], T_max=params["T_max"],
    )

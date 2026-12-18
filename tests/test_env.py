"""Testy przypadków brzegowych środowiska (lista kontrolna E2, punkt 3.2).

    python -m pytest
"""

import itertools

from src.baselines import bfs_distance
from src.drone_env import (DOWN, LEFT, R_FAIL, R_INVALID, R_STEP, R_SUCCESS,
                           R_TARGET, RIGHT, UP, WAIT, DroneEnv)
from src.state_encoder import StateEncoder


def make_env(**kw):
    env = DroneEnv("easy", **kw)
    env.reset(seed=0)
    return env


def put(env, pos, energy=None, mask=0, phi=0):
    """Ustawia drona w dowolnym stanie (do testów)."""
    env.pos = pos
    env.energy = env.map.E_max if energy is None else energy
    env.mask = mask
    env.phi = phi


# --------------------------------------------------------------- kodowanie stanu

def test_encoder_is_bijection():
    env = make_env()
    enc = StateEncoder(env.map)
    seen = set()
    m = env.map
    for i, j, e, mask, phi in itertools.product(range(m.H), range(m.W), range(m.E_max + 1),
                                                range(2 ** m.K), range(m.T_p)):
        s = enc.encode(i, j, e, mask, phi)
        assert 0 <= s < enc.n_states
        assert enc.decode(s) == (i, j, e, mask, phi)
        seen.add(s)
    assert len(seen) == enc.n_states == 148_800


# --------------------------------------------------------------- mapa

def test_map_matches_report():
    env = make_env()
    m = env.map
    assert m.base == (0, 0)
    assert bfs_distance(env, m.base, m.targets[0]) == 6      # "cel 1 leży 6 kroków od bazy"
    assert m.T_p == 6


# --------------------------------------------------------------- ruch

def test_move_outside_map_is_invalid():
    env = make_env()
    s0 = env.reset()
    s, r, term, trunc, info = env.step(UP)                   # baza w (0,0), wyżej nie ma mapy
    assert env.pos == (0, 0)
    assert r == R_STEP + R_INVALID
    assert info.get("invalid")
    assert env.energy == env.map.E_max - 1                   # niepoprawny ruch też kosztuje
    assert not term


def test_move_into_wall_is_invalid():
    env = make_env()
    put(env, (0, 3))
    env.step(RIGHT)                                          # (0,4) to przeszkoda
    assert env.pos == (0, 3)


def test_normal_move():
    env = make_env()
    _, r, *_ = env.step(DOWN)
    assert env.pos == (1, 0)
    assert r == R_STEP


# --------------------------------------------------------------- energia

def test_battery_runs_out():
    env = make_env(patrol=False)
    put(env, (1, 0), energy=1)
    _, r, term, _, info = env.step(DOWN)
    assert term and info["event"] == "battery"
    assert r == R_STEP + R_FAIL


def test_charging_on_station():
    env = make_env(patrol=False)
    charger = (3, 2)
    put(env, charger, energy=10)
    env.step(WAIT)
    assert env.energy == 10 + env.map.charge_rate


def test_charging_is_capped():
    env = make_env(patrol=False)
    put(env, (3, 2), energy=env.map.E_max - 1)
    env.step(WAIT)
    assert env.energy == env.map.E_max


def test_wait_outside_station_costs_energy():
    env = make_env(patrol=False)
    put(env, (1, 0), energy=10)
    env.step(WAIT)
    assert env.energy == 9


# --------------------------------------------------------------- radar

def test_radar_detection():
    env = make_env(patrol=False)
    env.map.p_detect = 1.0                                   # wykrycie pewne
    put(env, (2, 4))
    _, r, term, _, info = env.step(RIGHT)                    # (2,5) to radar
    assert term and info["event"] == "radar"
    assert r == R_STEP + R_FAIL


def test_radar_no_detection():
    env = make_env(patrol=False)
    env.map.p_detect = 0.0
    put(env, (2, 4))
    _, _, term, _, _ = env.step(RIGHT)
    assert not term


# --------------------------------------------------------------- patrol

def test_patrol_moves_cyclically():
    env = make_env()
    route = env.map.patrol_route
    positions = []
    for _ in range(2 * len(route)):
        positions.append(env.patrol_pos())
        env.step(WAIT)
    assert positions == route + route


def test_collision_same_cell():
    env = make_env()
    # patrol w fazie 1 stoi w (5,5), w fazie 2 przejdzie na (6,5)
    put(env, (6, 6), phi=1)
    _, r, term, _, info = env.step(LEFT)                     # dron wchodzi na (6,5)
    assert term and info["event"] == "patrol"


def test_collision_swap():
    env = make_env()
    # dron w (5,5), patrol w (4,5); dron idzie w górę, patrol w dół -> mijają się
    put(env, (5, 5), phi=0)
    _, _, term, _, info = env.step(UP)
    assert term and info["event"] == "patrol"


# --------------------------------------------------------------- cele i korytarz

def test_photo_target_and_corridor_closes():
    env = make_env(patrol=False)
    corridor = env.map.corridor
    assert env.is_free(corridor)
    put(env, (5, 0))
    _, r, _, _, info = env.step(DOWN)                        # (6,0) to cel 1
    assert info["photo"] == 1
    assert r == R_STEP + R_TARGET
    assert env.corridor_closed()
    assert not env.is_free(corridor)


def test_photo_only_once():
    env = make_env(patrol=False)
    put(env, (5, 0))
    env.step(DOWN)
    env.step(UP)
    _, r, _, _, info = env.step(DOWN)
    assert "photo" not in info
    assert r == R_STEP


def test_success_requires_all_targets():
    env = make_env(patrol=False)
    put(env, (1, 0), mask=0b011)                             # brakuje celu 3
    _, _, term, _, _ = env.step(UP)
    assert not term
    put(env, (1, 0), mask=0b111)
    _, r, term, _, info = env.step(UP)
    assert term and info["event"] == "success"
    assert r == R_STEP + R_SUCCESS


def test_timeout_is_truncated_not_terminated():
    env = make_env(patrol=False, battery=False)
    for _ in range(env.map.T_max - 1):
        _, _, term, trunc, _ = env.step(WAIT)
        assert not term and not trunc
    _, _, term, trunc, info = env.step(WAIT)
    assert trunc and not term and info["event"] == "timeout"


def test_reset_is_reproducible():
    env = make_env()
    def rollout(seed):
        env.reset(seed=seed)
        out = []
        for a in [DOWN, DOWN, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT] * 3:
            s, r, term, trunc, _ = env.step(a)
            out.append((s, r))
            if term or trunc:
                break
        return out
    assert rollout(7) == rollout(7)

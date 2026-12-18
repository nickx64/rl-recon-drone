"""Zamiana stanu (wiersz, kolumna, energia, maska celów, faza patrolu) na jedną liczbę.

To jest uogólnienie funkcji ij2s / s2ij z laboratorium. Tam stan miał dwie
składowe (wiersz i kolumna), więc s = i * GRIDY + j. Tutaj ma pięć, więc
"doklejamy" kolejne składowe tak, jak cyfry w liczniku:

    s = ((((i * W + j) * (E_max+1) + e) * 2^K + m) * T_p + phi

Dzięki temu tablica Q może być zwykłą tablicą numpy o kształcie
(liczba_stanów, liczba_akcji), dokładnie jak w skryptach z laboratorium.
"""

from .map_loader import Map


class StateEncoder:
    def __init__(self, m: Map):
        self.H, self.W = m.H, m.W
        self.n_e = m.E_max + 1
        self.n_m = 2 ** m.K
        self.n_phi = m.T_p
        self.n_states = self.H * self.W * self.n_e * self.n_m * self.n_phi

    def encode(self, i: int, j: int, e: int, mask: int, phi: int) -> int:
        s = i
        s = s * self.W + j
        s = s * self.n_e + e
        s = s * self.n_m + mask
        s = s * self.n_phi + phi
        return s

    def decode(self, s: int) -> tuple[int, int, int, int, int]:
        s, phi = divmod(s, self.n_phi)
        s, mask = divmod(s, self.n_m)
        s, e = divmod(s, self.n_e)
        i, j = divmod(s, self.W)
        return i, j, e, mask, phi

# rl-recon-drone
Projekt drona poruszającego się po siatce w ramach fotografowania celów wykorzystujący uczenie ze wzmocnienie.


Agent wcielony w role drona musi wykonać kilka zdjęć i wrócić do bazy zanim padnie mu bateria. Każdy ruch zabiera mu baterię a na siatce znajdują się pułapki, powodujące koniec epizodu. Siatka zawiera również patrole poruszające się aktywnie po siatce. Kilka trudności map: łatwa, średnia, zaawansowana.

## Uruchomienie

Wymagany Python 3.11+.

```bash
git clone https://github.com/nickx64/rl-recon-drone.git
cd rl-recon-drone
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                              # testy środowiska
python -m src.evaluate_baselines              # agenci bazowi -> results/baselines_easy.csv
python -m src.train --no-battery              # Q-learning, wersja bez baterii (~25 s)
python -m src.play --agent q --no-battery     # podgląd wyuczonego agenta w terminalu
python -m src.play --agent greedy             # podgląd agenta zachłannego
```

`src.train` zapisuje do `results/` wykres krzywej uczenia (`train_<wariant>.png`),
dane do wykresu (`.csv`) i tablicę Q (`q_<wariant>.npy`). Przełączniki
`--no-battery`, `--no-radar`, `--no-patrol` wyłączają poszczególne elementy
środowiska. Pozostałe parametry: `python -m src.train --help`.

## Struktura

```
maps/            mapy (.txt - siatka, .json - parametry i trasa patrolu)
src/
  map_loader.py      wczytanie mapy
  state_encoder.py   stan (wiersz, kolumna, energia, maska celów, faza patrolu) <-> liczba
  drone_env.py       środowisko: reset() / step()
  baselines.py       agent losowy i zachłanny (BFS)
  q_learning.py      Q(0)-learning (wg skryptu z laboratorium)
  train.py           uczenie, ewaluacja, wykresy
  play.py            podgląd epizodu w terminalu
  evaluate_baselines.py
tests/           testy przypadków brzegowych środowiska
results/         wyniki eksperymentów
raport/          sprawozdanie LaTeX
```

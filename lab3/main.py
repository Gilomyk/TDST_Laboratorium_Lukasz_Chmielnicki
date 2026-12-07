"""Główny punkt wejścia projektu (lab3) łączący wszystkie 6 etapów przetwarzania.

Przykłady uruchomienia z katalogu `lab3/`:
  python main.py                     # uruchamia wszystkie etapy (1 -> 6)
  python main.py --skip-experiments  # uruchamia wyłącznie prototyp bazowy (1 -> 5)
  python main.py --stage 5           # uruchamia wybrany pojedynczy etap (1..6)
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable

from src import data_loader, evaluate, experiments, features, predict, train

STAGES: tuple[tuple[int, str, Callable[[], None]], ...] = (
    (1, "Wczytanie i walidacja danych (data_loader.py)", data_loader.main),
    (2, "Reprezentacja tekstu TF-IDF (features.py)", features.main),
    (3, "Trenowanie modelu bazowego (train.py)", train.main),
    (4, "Klasyfikacja przykładowych wiadomości (predict.py)", predict.main),
    (5, "Ewaluacja na validation.csv (evaluate.py)", evaluate.main),
    (6, "Weryfikacja 5 niewiadomych i eksperymenty (experiments.py)", experiments.main),
)


def _run_stage(stage_num: int, title: str, runner: Callable[[], None]) -> None:
    """Uruchamia pojedynczy etap z czytelnym nagłówkiem i czystym sys.argv."""
    print(f"\n{'=' * 72}")
    print(f"ETAP {stage_num}: {title}")
    print(f"{'=' * 72}")

    saved_argv = sys.argv
    try:
        sys.argv = [f"stage_{stage_num}"]
        runner()
    finally:
        sys.argv = saved_argv


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Uruchomienie całego potoku klasyfikacji spam/ham (Etapy 1-6)."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Pomija Etap 6 (uruchamia wyłącznie Etapy 1-5).",
    )
    group.add_argument(
        "--stage",
        type=int,
        choices=[num for num, _, _ in STAGES],
        help="Uruchamia wyłącznie wskazany pojedynczy etap (1-6).",
    )
    return parser.parse_args()


def main() -> None:
    """Wykonuje wszystkie (lub wybrane) etapy projektu w ustalonej kolejności."""
    args = _parse_args()

    for num, title, runner in STAGES:
        if args.stage is not None and num != args.stage:
            continue
        if args.skip_experiments and num == 6:
            continue
        _run_stage(num, title, runner)


if __name__ == "__main__":
    main()

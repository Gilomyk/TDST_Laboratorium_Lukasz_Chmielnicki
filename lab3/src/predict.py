"""Etap 4: Klasyfikacja nowych wiadomości e-mail (inferencja).

Moduł wczytuje zapisany pipeline (wektoryzator TF-IDF + klasyfikator) z dysku
i zwraca przewidywaną etykietę (`spam` albo `ham`) wraz z prawdopodobieństwem
dla dowolnej nowej wiadomości, bez ponownego dopasowywania słownika.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
from sklearn.pipeline import Pipeline

from src.train import DEFAULT_MODEL_PATH


@dataclass(frozen=True)
class PredictionResult:
    """Wynik klasyfikacji pojedynczej wiadomości."""

    label: str
    spam_probability: float
    threshold: float


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline:
    """Wczytuje wytrenowany pipeline z pliku .joblib."""
    return joblib.load(Path(model_path))


def predict_texts(
    pipeline: Pipeline,
    texts: Iterable[str],
    threshold: float = 0.5,
) -> list[PredictionResult]:
    """Klasyfikuje listę treści wiadomości przy zadanym progu dla klasy `spam`."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Próg klasyfikacji musi należeć do [0.0, 1.0], podano: {threshold}.")

    text_list = list(texts)
    if not text_list:
        return []

    classes = list(pipeline.classes_)
    spam_idx = classes.index("spam")
    probabilities = pipeline.predict_proba(text_list)[:, spam_idx]

    results: list[PredictionResult] = []
    for prob in probabilities:
        spam_prob = float(prob)
        label = "spam" if spam_prob >= threshold else "ham"
        results.append(
            PredictionResult(label=label, spam_probability=spam_prob, threshold=threshold)
        )
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Klasyfikacja nowych wiadomości e-mail jako spam lub ham."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--text",
        type=str,
        help="Treść wiadomości przekazana bezpośrednio w linii poleceń.",
    )
    source.add_argument(
        "--file",
        type=Path,
        help="Ścieżka do pliku tekstowego (UTF-8) z treścią wiadomości.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Próg prawdopodobieństwa dla klasy spam (domyślnie 0.5).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Ścieżka do pliku modelu (domyślnie {DEFAULT_MODEL_PATH.name}).",
    )
    return parser.parse_args()


def main() -> None:
    """Uruchamia klasyfikację wiadomości z CLI lub na dwóch przykładach demonstracyjnych."""
    args = _parse_args()
    pipeline = load_model(args.model)

    if args.text is not None:
        samples = [("tekst z CLI", args.text)]
    elif args.file is not None:
        samples = [(str(args.file), args.file.read_text(encoding="utf-8"))]
    else:
        samples = [
            (
                "przykład 1 (marketingowy)",
                "Subject: FREE membership offer!\n\n"
                "Congratulations! Claim your free money and special offer today. "
                "Click our website now to receive your reward!",
            ),
            (
                "przykład 2 (techniczny)",
                "Subject: Re: RPM build error on Linux\n\n"
                "Hi, I updated the package spec file and checked the URL from yesterday. "
                "Let me know if the patch works on your machine.",
            ),
        ]

    results = predict_texts(
        pipeline,
        [text for _, text in samples],
        threshold=args.threshold,
    )

    for (name, _), res in zip(samples, results):
        print(
            f"[{name}] -> etykieta: {res.label:<4} "
            f"(P(spam)={res.spam_probability:.4f}, próg={res.threshold:.2f})"
        )


if __name__ == "__main__":
    main()

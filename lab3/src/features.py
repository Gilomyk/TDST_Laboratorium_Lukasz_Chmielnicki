"""Etap 2: Reprezentacja tekstu za pomocą TF-IDF z normalizacją L2.

Moduł definiuje bazową konfigurację wektoryzatora TF-IDF zgodnie z planem
ze sprawozdanie.md (`min_df=2`, `max_df=0.5`, unigramy, normalizacja L2).
Słownik i wagi IDF są dopasowywane wyłącznie na zbiorze treningowym.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_loader import TRAIN_CSV_PATH, extract_texts_and_labels, load_dataset


@dataclass(frozen=True)
class TfidfConfig:
    """Bazowe parametry wektoryzacji TF-IDF."""

    lowercase: bool = True
    min_df: int | float = 2
    max_df: int | float = 0.5
    ngram_range: tuple[int, int] = (1, 1)
    norm: str = "l2"
    sublinear_tf: bool = False


def build_vectorizer(config: TfidfConfig | None = None) -> TfidfVectorizer:
    """Tworzy obiekt TfidfVectorizer na podstawie podanej konfiguracji."""
    cfg = config or TfidfConfig()
    return TfidfVectorizer(
        lowercase=cfg.lowercase,
        min_df=cfg.min_df,
        max_df=cfg.max_df,
        ngram_range=cfg.ngram_range,
        norm=cfg.norm,
        sublinear_tf=cfg.sublinear_tf,
    )


def fit_transform_train(
    train_texts: Iterable[str],
    config: TfidfConfig | None = None,
) -> tuple[TfidfVectorizer, csr_matrix]:
    """Dopasowuje wektoryzator wyłącznie na tekstach treningowych i zwraca macierz TF-IDF."""
    vectorizer = build_vectorizer(config)
    matrix = vectorizer.fit_transform(train_texts)
    return vectorizer, matrix


def main() -> None:
    """Uruchamia dopasowanie bazowego wektoryzatora TF-IDF na train.csv i wypisuje statystyki."""
    train_records = load_dataset(TRAIN_CSV_PATH)
    train_texts, _ = extract_texts_and_labels(train_records)

    cfg = TfidfConfig()
    vectorizer, x_train = fit_transform_train(train_texts, cfg)

    n_docs, n_features = x_train.shape
    nnz = x_train.nnz
    density = (nnz / (n_docs * n_features)) * 100
    avg_terms_per_doc = nnz / n_docs

    print("Reprezentacja TF-IDF dopasowana wyłącznie na train.csv.")
    print(f"  Konfiguracja    : min_df={cfg.min_df}, max_df={cfg.max_df}, "
          f"ngram_range={cfg.ngram_range}, norm={cfg.norm}")
    print(f"  Wymiar macierzy : {n_docs} dokumentów x {n_features} cech (tokenów)")
    print(f"  Niezerowe wagi  : {nnz} (gęstość: {density:.2f}%, "
          f"śr. {avg_terms_per_doc:.1f} tokenów/wiadomość)")


if __name__ == "__main__":
    main()

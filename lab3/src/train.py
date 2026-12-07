"""Etap 3: Trenowanie bazowego klasyfikatora (TF-IDF + Regresja Logistyczna L2).

Moduł buduje spójny pipeline łączący wektoryzator TF-IDF (Etap 2) z regresją
logistyczną z regularyzacją L2, uczy go wyłącznie na zbiorze treningowym
(`train.csv`) i zapisuje gotowy artefakt w `artifacts/model.joblib`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_loader import TRAIN_CSV_PATH, extract_texts_and_labels, load_dataset
from src.features import TfidfConfig, build_vectorizer

ARTIFACTS_DIR: Path = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_MODEL_PATH: Path = ARTIFACTS_DIR / "model.joblib"


@dataclass(frozen=True)
class TrainConfig:
    """Bazowe parametry regresji logistycznej z regularyzacją L2."""

    C: float = 1.0
    max_iter: int = 1000
    random_state: int = 2026
    class_weight: str | dict[str, float] | None = None


def build_pipeline(
    tfidf_config: TfidfConfig | None = None,
    train_config: TrainConfig | None = None,
) -> Pipeline:
    """Tworzy pipeline: wektoryzacja TF-IDF -> regresja logistyczna (L2)."""
    cfg = train_config or TrainConfig()
    vectorizer = build_vectorizer(tfidf_config)
    classifier = LogisticRegression(
        C=cfg.C,
        max_iter=cfg.max_iter,
        random_state=cfg.random_state,
        class_weight=cfg.class_weight,
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def train_model(
    train_texts: Iterable[str],
    train_labels: Iterable[str],
    tfidf_config: TfidfConfig | None = None,
    train_config: TrainConfig | None = None,
) -> Pipeline:
    """Dopasowuje pipeline wyłącznie na danych treningowych."""
    pipeline = build_pipeline(tfidf_config=tfidf_config, train_config=train_config)
    pipeline.fit(list(train_texts), list(train_labels))
    return pipeline


def save_model(
    pipeline: Pipeline,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Zapisuje wytrenowany pipeline (wektoryzator + wagi modelu) na dysku."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def main() -> None:
    """Trenuje model bazowy na train.csv i zapisuje go do artifacts/model.joblib."""
    train_records = load_dataset(TRAIN_CSV_PATH)
    train_texts, train_labels = extract_texts_and_labels(train_records)

    tfidf_cfg = TfidfConfig()
    train_cfg = TrainConfig()
    pipeline = train_model(
        train_texts,
        train_labels,
        tfidf_config=tfidf_cfg,
        train_config=train_cfg,
    )
    saved_path = save_model(pipeline, DEFAULT_MODEL_PATH)

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    neg_class, pos_class = classifier.classes_[0], classifier.classes_[1]

    top_pos_idx = weights.argsort()[-5:][::-1]
    top_neg_idx = weights.argsort()[:5]
    top_pos = [f"{feature_names[i]} ({weights[i]:+.2f})" for i in top_pos_idx]
    top_neg = [f"{feature_names[i]} ({weights[i]:+.2f})" for i in top_neg_idx]

    print("Trenowanie modelu bazowego zakończone pomyślnie.")
    print(f"  Dane treningowe : {len(train_texts)} wiadomości (train.csv)")
    print(f"  Rozmiar słownika: {len(feature_names)} tokenów")
    print(f"  Klasy modelu    : {classifier.classes_.tolist()}")
    print(f"  Parametry L2    : C={train_cfg.C}, max_iter={train_cfg.max_iter}, "
          f"class_weight={train_cfg.class_weight}")
    print(f"  Top 5 cech '{pos_class}': {', '.join(top_pos)}")
    print(f"  Top 5 cech '{neg_class}' : {', '.join(top_neg)}")
    print(f"  Zapisano model  : {saved_path} ({saved_path.stat().st_size} B)")


if __name__ == "__main__":
    main()

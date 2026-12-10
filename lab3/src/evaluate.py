"""Etap 5: Ocena wytrenowanego klasyfikatora na zbiorze walidacyjnym (validation.csv).

Moduł wczytuje zapisany model (`artifacts/model.joblib`), generuje predykcje
dla wiadomości z `validation.csv` i wyznacza macierz pomyłek oraz metryki
Precision, Recall i F1-score dla klasy pozytywnej `spam`, a także listę
błędnie sklasyfikowanych wiadomości (`FP` i `FN`). Wyniki zapisuje w
`artifacts/metrics.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.data_loader import (
    EmailRecord,
    VALIDATION_CSV_PATH,
    extract_texts_and_labels,
    load_dataset,
)
from src.predict import PredictionResult, load_model, predict_texts
from src.train import ARTIFACTS_DIR, DEFAULT_MODEL_PATH

DEFAULT_METRICS_PATH: Path = ARTIFACTS_DIR / "metrics.json"
DEFAULT_PREDICTIONS_PATH: Path = ARTIFACTS_DIR / "predictions.csv"


@dataclass(frozen=True)
class MisclassifiedMessage:
    """Opis pojedynczego błędu klasyfikacji (`FP` lub `FN`)."""

    message_id: str
    error_type: str
    true_label: str
    predicted_label: str
    spam_probability: float
    preview: str


@dataclass(frozen=True)
class EvaluationReport:
    """Pełny wynik ewaluacji modelu na zbiorze walidacyjnym."""

    dataset: str
    total_samples: int
    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int
    precision_spam: float
    recall_spam: float
    f1_spam: float
    accuracy: float
    misclassified: list[MisclassifiedMessage]


def _extract_preview(text: str, max_len: int = 80) -> str:
    """Zwraca pierwszą niepustą linię wiadomości (zwykle Subject) skróconą do max_len."""
    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned if len(cleaned) <= max_len else cleaned[: max_len - 3] + "..."
    return ""


def evaluate_model(
    pipeline: Pipeline,
    records: list[EmailRecord],
    threshold: float = 0.5,
    dataset_name: str = "validation.csv",
) -> EvaluationReport:
    """Ocenia model na przekazanych rekordach i zwraca obiekt EvaluationReport."""
    texts, y_true = extract_texts_and_labels(records)
    predictions = predict_texts(pipeline, texts, threshold=threshold)
    y_pred = [pred.label for pred in predictions]

    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    misclassified: list[MisclassifiedMessage] = []
    for rec, pred in zip(records, predictions):
        if rec.label != pred.label:
            error_type = "FP" if pred.label == "spam" else "FN"
            misclassified.append(
                MisclassifiedMessage(
                    message_id=rec.message_id,
                    error_type=error_type,
                    true_label=rec.label,
                    predicted_label=pred.label,
                    spam_probability=round(pred.spam_probability, 4),
                    preview=_extract_preview(rec.text),
                )
            )

    return EvaluationReport(
        dataset=dataset_name,
        total_samples=len(records),
        threshold=threshold,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        precision_spam=float(precision_score(y_true, y_pred, pos_label="spam", zero_division=0)),
        recall_spam=float(recall_score(y_true, y_pred, pos_label="spam", zero_division=0)),
        f1_spam=float(f1_score(y_true, y_pred, pos_label="spam", zero_division=0)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        misclassified=misclassified,
    )


def save_report(
    report: EvaluationReport,
    output_path: Path | str = DEFAULT_METRICS_PATH,
) -> Path:
    """Zapisuje raport ewaluacji w formacie JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def save_predictions_csv(
    records: list[EmailRecord],
    predictions: list[PredictionResult],
    output_path: Path | str = DEFAULT_PREDICTIONS_PATH,
) -> Path:
    """Zapisuje przewidywania dla wszystkich ocenianych wiadomości w formacie CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["message_id", "true_label", "predicted_label", "spam_probability", "is_correct"]
        )
        for rec, pred in zip(records, predictions):
            writer.writerow(
                [
                    rec.message_id,
                    rec.label,
                    pred.label,
                    f"{pred.spam_probability:.4f}",
                    rec.label == pred.label,
                ]
            )
    return path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ewaluacja wytrenowanego klasyfikatora spam/ham na validation.csv."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Ścieżka do pliku modelu (domyślnie {DEFAULT_MODEL_PATH.name}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Próg klasyfikacji dla klasy spam (domyślnie 0.5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help=f"Ścieżka zapisu raportu JSON (domyślnie {DEFAULT_METRICS_PATH.name}).",
    )
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
        help=f"Ścieżka zapisu pełnych przewidywań CSV (domyślnie {DEFAULT_PREDICTIONS_PATH.name}).",
    )
    return parser.parse_args()


def main() -> None:
    """Uruchamia ewaluację zapisanego modelu na validation.csv i zapisuje metryki oraz predykcje."""
    args = _parse_args()
    pipeline = load_model(args.model)
    validation_records = load_dataset(VALIDATION_CSV_PATH)
    validation_texts, _ = extract_texts_and_labels(validation_records)
    predictions = predict_texts(pipeline, validation_texts, threshold=args.threshold)

    report = evaluate_model(
        pipeline,
        validation_records,
        threshold=args.threshold,
        dataset_name=VALIDATION_CSV_PATH.name,
    )
    saved_path = save_report(report, args.output)
    saved_predictions_path = save_predictions_csv(
        validation_records, predictions, args.predictions_output
    )

    print(f"Ewaluacja modelu na {report.dataset} (n={report.total_samples}, próg={report.threshold:.2f}):")
    print("  Macierz pomyłek (wiersze = prawda, kolumny = predykcja):")
    print("                  pred ham   pred spam")
    print(f"    true ham   :  {report.tn:>8}   {report.fp:>9}  (FP = fałszywe alarmy)")
    print(f"    true spam  :  {report.fn:>8}   {report.tp:>9}  (FN = przeoczony spam)")
    print("  Metryki (klasa pozytywna = spam):")
    print(f"    Precision  : {report.precision_spam:.4f}")
    print(f"    Recall     : {report.recall_spam:.4f}")
    print(f"    F1-score   : {report.f1_spam:.4f}")
    print(f"    Accuracy   : {report.accuracy:.4f} (dla porównania: samo 'ham' = 0.6667)")

    if report.misclassified:
        print(f"  Błędne klasyfikacje ({len(report.misclassified)}):")
        for err in report.misclassified:
            print(
                f"    [{err.error_type}] {err.message_id} | "
                f"prawda={err.true_label}, pred={err.predicted_label}, "
                f"P(spam)={err.spam_probability:.4f} | {err.preview}"
            )
    else:
        print("  Błędne klasyfikacje: 0")

    print(f"  Zapisano raport      : {saved_path}")
    print(f"  Zapisano predykcje   : {saved_predictions_path}")


if __name__ == "__main__":
    main()

"""Etap 1: Wczytanie i walidacja zbiorów danych (train.csv, validation.csv).

Moduł odpowiada za bezpieczny odczyt plików CSV w kodowaniu UTF-8 (z obsługą
wieloliniowych treści wiadomości i przecinków wewnątrz pól) oraz podstawową
weryfikację spójności danych bez modyfikowania plików źródłowych.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REQUIRED_COLUMNS: tuple[str, ...] = ("message_id", "text", "label")
VALID_LABELS: frozenset[str] = frozenset({"ham", "spam"})

DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"
TRAIN_CSV_PATH: Path = DATA_DIR / "train.csv"
VALIDATION_CSV_PATH: Path = DATA_DIR / "validation.csv"


@dataclass(frozen=True)
class EmailRecord:
    """Pojedynczy rekord wiadomości e-mail wczytany z pliku CSV."""

    message_id: str
    text: str
    label: str


@dataclass(frozen=True)
class DatasetSummary:
    """Podsumowanie audytu pojedynczego zbioru danych."""

    name: str
    total: int
    ham_count: int
    spam_count: int
    unique_ids: int
    min_text_len: int
    max_text_len: int
    avg_text_len: float


def load_dataset(csv_path: Path | str) -> list[EmailRecord]:
    """Wczytuje i waliduje rekordy wiadomości z pojedynczego pliku CSV."""
    path = Path(csv_path)
    records: list[EmailRecord] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = reader.fieldnames or []
        missing_columns = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing_columns:
            raise ValueError(
                f"Brak wymaganych kolumn w pliku {path.name}: {missing_columns}."
            )

        for row_idx, row in enumerate(reader, start=2):
            message_id = (row.get("message_id") or "").strip()
            text = row.get("text") or ""
            label = (row.get("label") or "").strip()

            if not message_id or not text.strip():
                raise ValueError(
                    f"Puste pole message_id lub text w wierszu {row_idx} pliku {path.name}."
                )
            if message_id in seen_ids:
                raise ValueError(
                    f"Zduplikowany message_id='{message_id}' w pliku {path.name}."
                )
            if label not in VALID_LABELS:
                raise ValueError(
                    f"Nieprawidłowa etykieta '{label}' dla message_id='{message_id}' w {path.name}."
                )

            seen_ids.add(message_id)
            records.append(EmailRecord(message_id=message_id, text=text, label=label))

    if not records:
        raise ValueError(f"Plik {path.name} nie zawiera żadnych rekordów danych.")

    return records


def validate_split_disjointness(
    train_records: Iterable[EmailRecord],
    validation_records: Iterable[EmailRecord],
) -> None:
    """Weryfikuje rozłączność zbiorów treningowego i walidacyjnego po `message_id`."""
    train_ids = {rec.message_id for rec in train_records}
    val_ids = {rec.message_id for rec in validation_records}
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(
            f"Wykryto {len(overlap)} wspólnych message_id między train.csv a validation.csv."
        )


def extract_texts_and_labels(
    records: Iterable[EmailRecord],
) -> tuple[list[str], list[str]]:
    """Rozdziela rekordy na równoległe listy treści (`text`) i etykiet (`label`)."""
    texts: list[str] = []
    labels: list[str] = []
    for rec in records:
        texts.append(rec.text)
        labels.append(rec.label)
    return texts, labels


def summarize_dataset(name: str, records: list[EmailRecord]) -> DatasetSummary:
    """Oblicza podstawowe statystyki kontrolne dla wczytanego zbioru."""
    counts = Counter(rec.label for rec in records)
    lengths = [len(rec.text) for rec in records]
    return DatasetSummary(
        name=name,
        total=len(records),
        ham_count=counts.get("ham", 0),
        spam_count=counts.get("spam", 0),
        unique_ids=len({rec.message_id for rec in records}),
        min_text_len=min(lengths),
        max_text_len=max(lengths),
        avg_text_len=sum(lengths) / len(lengths),
    )


def _format_summary(summary: DatasetSummary) -> str:
    ham_pct = (summary.ham_count / summary.total) * 100
    spam_pct = (summary.spam_count / summary.total) * 100
    return (
        f"[{summary.name}]\n"
        f"  Liczba rekordów : {summary.total} (unikalne ID: {summary.unique_ids})\n"
        f"  Rozkład klas    : ham={summary.ham_count} ({ham_pct:.1f}%), "
        f"spam={summary.spam_count} ({spam_pct:.1f}%)\n"
        f"  Długość tekstu  : min={summary.min_text_len}, "
        f"max={summary.max_text_len}, średnia={summary.avg_text_len:.1f} znaków"
    )


def main() -> None:
    """Uruchamia wczytanie i audyt zbiorów train.csv oraz validation.csv."""
    train_records = load_dataset(TRAIN_CSV_PATH)
    validation_records = load_dataset(VALIDATION_CSV_PATH)
    validate_split_disjointness(train_records, validation_records)

    print("Walidacja danych zakończona pomyślnie.")
    print(_format_summary(summarize_dataset("train.csv", train_records)))
    print(_format_summary(summarize_dataset("validation.csv", validation_records)))
    print("Rozłączność train.csv i validation.csv po message_id: OK (0 wspólnych ID).")


if __name__ == "__main__":
    main()

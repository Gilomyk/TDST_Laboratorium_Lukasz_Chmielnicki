"""Etap 6: Weryfikacja 5 niewiadomych z punktu 5 sprawozdanie.md.

Moduł uruchamia kontrolowane eksperymenty porównawcze (każdy wariant uczony
wyłącznie na `train.csv` i oceniany na `validation.csv`), zapisuje zbiorcze
wyniki do `artifacts/experiments.json` i wypisuje czytelne tabele w konsoli:
  1. Tokenizacja, wielkość liter i znaki specjalne (`$`, `%`, `!`, `>`).
  2. Filtrowanie słownika (`min_df`, `max_df`), n-gramy i gęstość wektorów walidacyjnych.
  3. Próg klasyfikacji (`0.30`..`0.60`) oraz wagi klas (`class_weight="balanced"`).
  4. Wyniki osobno dla wiadomości z powtarzającymi się wątkami/listami vs nowych.
  5. Porównanie regresji logistycznej L2 z Multinomial Naive Bayes.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.data_loader import (
    EmailRecord,
    TRAIN_CSV_PATH,
    VALIDATION_CSV_PATH,
    extract_texts_and_labels,
    load_dataset,
)
from src.evaluate import EvaluationReport, evaluate_model
from src.features import TfidfConfig, build_vectorizer
from src.train import ARTIFACTS_DIR, TrainConfig, train_model

EXPERIMENTS_OUTPUT_PATH: Path = ARTIFACTS_DIR / "experiments.json"
SUBJECT_HEADER_RE = re.compile(r"^subject:\s*(.*)$", re.IGNORECASE)
REPLY_PREFIX_RE = re.compile(r"^(?:(?:re|fwd|fw)(?:\[\d+\])?:\s*)+", re.IGNORECASE)
LEADING_TAG_RE = re.compile(r"^\[([^\]]{2,30})\]\s*")


@dataclass(frozen=True)
class ExperimentRow:
    """Skrócony wiersz wyników pojedynczego wariantu eksperymentu."""

    section: str
    variant: str
    tn: int
    fp: int
    fn: int
    tp: int
    precision_spam: float
    recall_spam: float
    f1_spam: float
    accuracy: float


def _to_row(section: str, variant: str, report: EvaluationReport) -> ExperimentRow:
    return ExperimentRow(
        section=section,
        variant=variant,
        tn=report.tn,
        fp=report.fp,
        fn=report.fn,
        tp=report.tp,
        precision_spam=round(report.precision_spam, 4),
        recall_spam=round(report.recall_spam, 4),
        f1_spam=round(report.f1_spam, 4),
        accuracy=round(report.accuracy, 4),
    )


def _fit_and_eval(
    vectorizer: TfidfVectorizer,
    classifier: object,
    train_texts: list[str],
    train_labels: list[str],
    val_records: list[EmailRecord],
    threshold: float = 0.5,
) -> tuple[Pipeline, EvaluationReport]:
    pipeline = Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
    pipeline.fit(train_texts, train_labels)
    report = evaluate_model(pipeline, val_records, threshold=threshold)
    return pipeline, report


def _extract_subject_and_tag(text: str) -> tuple[str, str | None]:
    """Wyciąga znormalizowany temat i opcjonalny tag listy z nagłówka Subject."""
    subject_raw: str | None = None
    seen_nonempty = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if seen_nonempty:
                break
            continue
        seen_nonempty = True
        match = SUBJECT_HEADER_RE.match(stripped)
        if match:
            subject_raw = match.group(1).strip()
            break

    if not subject_raw:
        return "", None

    cleaned = subject_raw
    tag: str | None = None
    while True:
        prev = cleaned
        cleaned = REPLY_PREFIX_RE.sub("", cleaned)
        tag_match = LEADING_TAG_RE.match(cleaned)
        if tag_match:
            if tag is None:
                tag = tag_match.group(1).strip().lower()
            cleaned = cleaned[tag_match.end() :]
        if cleaned == prev:
            break

    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned, tag


def _print_table(title: str, rows: list[ExperimentRow]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Wariant':<42} | {'TN':>2} {'FP':>2} {'FN':>2} {'TP':>2} | "
        f"{'Prec':>6} {'Rec':>6} {'F1':>6} {'Acc':>6}"
    )
    print("-" * 86)
    for r in rows:
        print(
            f"{r.variant:<42} | {r.tn:>2} {r.fp:>2} {r.fn:>2} {r.tp:>2} | "
            f"{r.precision_spam:>6.4f} {r.recall_spam:>6.4f} "
            f"{r.f1_spam:>6.4f} {r.accuracy:>6.4f}"
        )


def main() -> None:
    train_records = load_dataset(TRAIN_CSV_PATH)
    val_records = load_dataset(VALIDATION_CSV_PATH)
    train_texts, train_labels = extract_texts_and_labels(train_records)
    val_texts, _ = extract_texts_and_labels(val_records)

    base_pipeline = train_model(train_texts, train_labels, TfidfConfig(), TrainConfig())
    base_report = evaluate_model(base_pipeline, val_records, threshold=0.5)
    all_rows: list[ExperimentRow] = []

    # 1. Tokenizacja, wielkość liter i znaki specjalne
    sec1_rows = [_to_row("1_tokenizacja", "Bazowy (lowercase=True, domyślny regex)", base_report)]
    for name, vec in [
        (
            "Zachowane wielkie litery (lowercase=False)",
            TfidfVectorizer(lowercase=False, min_df=2, max_df=0.5, norm="l2"),
        ),
        (
            "Tokeny + znaki specjalne ($ % ! >)",
            TfidfVectorizer(
                lowercase=True,
                min_df=2,
                max_df=0.5,
                norm="l2",
                token_pattern=r"(?u)\b\w\w+\b|[$%!]+|>",
            ),
        ),
    ]:
        _, rep = _fit_and_eval(
            vec,
            LogisticRegression(C=1.0, max_iter=1000, random_state=2026),
            train_texts,
            train_labels,
            val_records,
        )
        sec1_rows.append(_to_row("1_tokenizacja", name, rep))
    _print_table("1. Tokenizacja, wielkość liter i znaki specjalne", sec1_rows)
    all_rows.extend(sec1_rows)

    # 2. Filtrowanie słownika i n-gramy (+ analiza rzadkości wektorów walidacyjnych)
    x_val_base = base_pipeline.named_steps["tfidf"].transform(val_texts)
    nnz_per_val_doc = [int(x_val_base[i].nnz) for i in range(x_val_base.shape[0])]
    zero_val_docs = sum(1 for n in nnz_per_val_doc if n == 0)

    sec2_rows = [_to_row("2_slownik_ngramy", "Bazowy (1-gram, min_df=2, max_df=0.5)", base_report)]
    for name, vec in [
        (
            "Bez filtrowania (min_df=1, max_df=1.0)",
            TfidfVectorizer(min_df=1, max_df=1.0, norm="l2"),
        ),
        (
            "Unigramy + bigramy (1, 2), min_df=2",
            TfidfVectorizer(min_df=2, max_df=0.5, ngram_range=(1, 2), norm="l2"),
        ),
        (
            "N-gramy znakowe char_wb (3, 5), min_df=2",
            TfidfVectorizer(
                analyzer="char_wb", min_df=2, max_df=0.5, ngram_range=(3, 5), norm="l2"
            ),
        ),
    ]:
        _, rep = _fit_and_eval(
            vec,
            LogisticRegression(C=1.0, max_iter=1000, random_state=2026),
            train_texts,
            train_labels,
            val_records,
        )
        sec2_rows.append(_to_row("2_slownik_ngramy", name, rep))
    _print_table("2. Filtrowanie słownika i n-gramy", sec2_rows)
    print(
        f"  Gęstość wektorów validation.csv (bazowy TF-IDF): "
        f"min={min(nnz_per_val_doc)}, śr.={sum(nnz_per_val_doc) / len(nnz_per_val_doc):.1f} "
        f"niezerowych tokenów/wiadomość, pustych wektorów={zero_val_docs}"
    )
    all_rows.extend(sec2_rows)

    # 3. Próg klasyfikacji i wagi klas
    sec3_rows: list[ExperimentRow] = []
    for thr in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        rep = evaluate_model(base_pipeline, val_records, threshold=thr)
        sec3_rows.append(_to_row("3_prog_i_wagi", f"LogReg bazowy, próg={thr:.2f}", rep))

    bal_pipeline = train_model(
        train_texts,
        train_labels,
        TfidfConfig(),
        TrainConfig(class_weight="balanced"),
    )
    bal_report = evaluate_model(bal_pipeline, val_records, threshold=0.50)
    sec3_rows.append(
        _to_row("3_prog_i_wagi", "LogReg class_weight='balanced', próg=0.50", bal_report)
    )
    _print_table("3. Próg klasyfikacji i wagi klas", sec3_rows)
    all_rows.extend(sec3_rows)

    # 4. Wpływ podobnych wątków / tagów list między train.csv a validation.csv
    train_subjects: set[str] = set()
    train_tags: set[str] = set()
    for rec in train_records:
        subj, tag = _extract_subject_and_tag(rec.text)
        if subj:
            train_subjects.add(subj)
        if tag:
            train_tags.add(tag)

    related_val: list[EmailRecord] = []
    novel_val: list[EmailRecord] = []
    for rec in val_records:
        subj, tag = _extract_subject_and_tag(rec.text)
        if subj in train_subjects or (tag is not None and tag in train_tags):
            related_val.append(rec)
        else:
            novel_val.append(rec)

    sec4_rows: list[ExperimentRow] = []
    if related_val:
        rep_rel = evaluate_model(base_pipeline, related_val, threshold=0.50)
        sec4_rows.append(
            _to_row(
                "4_watki_i_listy",
                f"Powiązane tematem/tagiem listy (n={len(related_val)})",
                rep_rel,
            )
        )
    if novel_val:
        rep_nov = evaluate_model(base_pipeline, novel_val, threshold=0.50)
        sec4_rows.append(
            _to_row("4_watki_i_listy", f"Nowe tematy/bez znanego tagu (n={len(novel_val)})", rep_nov)
        )
    _print_table("4. Podobne wątki i tagi list (model bazowy)", sec4_rows)
    all_rows.extend(sec4_rows)

    # 5. Porównanie z Multinomial Naive Bayes
    sec5_rows = [_to_row("5_porownanie_modeli", "Regresja logistyczna L2 (bazowa)", base_report)]
    for alpha in (1.0, 0.5):
        _, nb_rep = _fit_and_eval(
            build_vectorizer(TfidfConfig()),
            MultinomialNB(alpha=alpha),
            train_texts,
            train_labels,
            val_records,
        )
        sec5_rows.append(
            _to_row("5_porownanie_modeli", f"MultinomialNB (alpha={alpha})", nb_rep)
        )
    _print_table("5. Porównanie regresji logistycznej z Multinomial Naive Bayes", sec5_rows)
    all_rows.extend(sec5_rows)

    EXPERIMENTS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS_OUTPUT_PATH.write_text(
        json.dumps(
            {
                "validation_tfidf_sparsity": {
                    "min_nonzero_tokens": min(nnz_per_val_doc),
                    "avg_nonzero_tokens": round(sum(nnz_per_val_doc) / len(nnz_per_val_doc), 2),
                    "zero_vector_docs": zero_val_docs,
                },
                "results": [asdict(r) for r in all_rows],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nZapisano wyniki eksperymentów: {EXPERIMENTS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()

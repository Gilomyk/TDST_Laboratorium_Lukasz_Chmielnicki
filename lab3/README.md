# Klasyfikator wiadomości e-mail (spam / ham) — Laboratorium 3

Lokalny prototyp binarnego klasyfikatora wiadomości e-mail rozpoznającego `spam` i prawidłową pocztę (`ham`) na podstawie samej treści wiadomości, zbudowany zgodnie z planem z Laboratorium 2 oraz opisem danych w [data/README.md](data/README.md). Sprawozdanie z realizacji znajduje się w [sprawozdanie.md](sprawozdanie.md).

---

## Wymagania i instalacja zależności

- **Python:** 3.10+ *(zweryfikowano na Python 3.14.5)*
- **Biblioteki zewnętrzne** (zdefiniowane w `requirements.txt`):
  - `scikit-learn>=1.5` *(instaluje również `numpy` i `scipy`)* — wektoryzacja TF-IDF, regresja logistyczna L2, `MultinomialNB`, `Pipeline`, metryki ewaluacji,
  - `joblib>=1.4` — zapis i odczyt wytrenowanego pipeline'u modelu.

Instalacja zależności (z katalogu `lab3/`):

```bash
pip install -r requirements.txt
```

---

## Struktura projektu

```text
lab3/
├── data/                       # Oryginalne, niemodyfikowane dane (Apache SpamAssassin)
│   ├── train.csv               # 180 wiadomości do uczenia (120 ham, 60 spam)
│   ├── validation.csv          # 60 wiadomości wyłącznie do oceny (40 ham, 20 spam)
│   ├── README.md               # Opis kolumn, pochodzenia i ograniczeń zbioru
│   └── manifest.json           # Pochodzenie wiadomości i sumy kontrolne SHA-256
├── src/                        # Moduły odpowiadające kolejnym etapom przetwarzania
│   ├── __init__.py             # Oznaczenie katalogu jako pakietu Pythona
│   ├── data_loader.py          # Etap 1: odczyt UTF-8 CSV i walidacja spójności danych
│   ├── features.py             # Etap 2: konfiguracja reprezentacji TF-IDF (L2)
│   ├── train.py                # Etap 3: trening Pipeline (TF-IDF + LogReg L2) i zapis modelu
│   ├── predict.py              # Etap 4: inferencja dla nowych wiadomości (CLI / plik / próg)
│   ├── evaluate.py             # Etap 5: ewaluacja na validation.csv (macierz pomyłek, P/R/F1)
│   └── experiments.py          # Etap 6: weryfikacja 5 niewiadomych ze sprawozdania
├── artifacts/                  # Wygenerowany model i pliki wynikowe
│   ├── model.joblib            # Końcowy zapisany pipeline (wektoryzator TF-IDF + model L2)
│   ├── predictions.csv         # Przewidywania modelu bazowego dla wszystkich 60 wiadomości z validation.csv
│   ├── metrics.json            # Raport ewaluacji modelu bazowego na validation.csv
│   └── experiments.json        # Zbiorcze wyniki eksperymentów porównawczych z Etapu 6
├── main.py                     # Główny punkt wejścia łączący wszystkie 6 etapów
├── requirements.txt            # Zależności projektu
├── sprawozdanie.md             # Sprawozdanie z realizacji Laboratorium 3
└── README.md                   # Dokumentacja projektu
```

---

## Przepływ danych w `main.py`

Plik `main.py` uruchamia kolejno 6 etapów przy zachowaniu ścisłego rozdziału zbioru treningowego (`train.csv`) i walidacyjnego (`validation.csv` — brak wycieku danych):

1. **Etap 1 — `src/data_loader.py`:** wczytuje `data/train.csv` i `data/validation.csv` (UTF-8, poprawna obsługa wieloliniowych treści i przecinków), weryfikuje obecność kolumn (`message_id`, `text`, `label`), brak pustych pól, poprawność etykiet, unikalność ID oraz rozłączność obu zbiorów.
2. **Etap 2 — `src/features.py`:** dopasowuje wektoryzator **TF-IDF z normalizacją L2** (`lowercase=True`, `min_df=2`, `max_df=0.5`, unigramy) **wyłącznie na `train.csv`** i prezentuje wymiary oraz gęstość macierzy cech.
3. **Etap 3 — `src/train.py`:** buduje `Pipeline` (`TfidfVectorizer` → `LogisticRegression` z regularyzacją L2, `C=1.0`, `max_iter=1000`, `random_state=2026`), uczy go wyłącznie na `train.csv` i zapisuje cały pipeline do `artifacts/model.joblib`.
4. **Etap 4 — `src/predict.py`:** wczytuje `artifacts/model.joblib` i wykonuje predykcję na przykładowych wiadomościach tekstowych bez użycia ich etykiet i bez ponownego uczenia słownika TF-IDF.
5. **Etap 5 — `src/evaluate.py`:** ocenia zapisany model na `data/validation.csv`, wyznacza macierz pomyłek (`TN`, `FP`, `FN`, `TP`), `Precision`, `Recall`, `F1-score` (dla klasy pozytywnej `spam`), `Accuracy` oraz listę błędów (`FP`/`FN`), zapisując raport do `artifacts/metrics.json` i pełne 60 przewidywań do `artifacts/predictions.csv`.
6. **Etap 6 — `src/experiments.py`:** weryfikuje 5 niewiadomych ze sprawozdania (tokenizacja i znaki specjalne `$ % ! >`, filtrowanie słownika i n-gramy, progi decyzyjne `0.30`–`0.60` i `class_weight="balanced"`, podział na znane wątki/tagi list vs nowe wiadomości oraz porównanie z `MultinomialNB`) i zapisuje wyniki do `artifacts/experiments.json`.

---

## Jak uruchomić projekt

Wszystkie polecenia wykonuj z katalogu `lab3/`:

### Pełny przebieg przez `main.py`
```bash
# Uruchomienie wszystkich 6 etapów po kolei (1 -> 6)
python main.py

# Uruchomienie wyłącznie potoku bazowego (Etapy 1 -> 5, bez eksperymentów)
python main.py --skip-experiments

# Uruchomienie wybranego pojedynczego etapu (1..6)
python main.py --stage 5
```

### Uruchamianie pojedynczych modułów
```bash
python -m src.data_loader
python -m src.features
python -m src.train
python -m src.predict
python -m src.evaluate
python -m src.experiments
```

### Przykłady klasyfikacji własnej wiadomości (`predict.py`) i zmiany progu (`evaluate.py`)
```bash
# Klasyfikacja tekstu podanego bezpośrednio w terminalu
python -m src.predict --text "Subject: FREE offer! Claim your cash prize today!"

# Klasyfikacja treści z pliku tekstowego (UTF-8) z niestandardowym progiem
python -m src.predict --file wiadomosc.txt --threshold 0.45

# Ewaluacja modelu na validation.csv przy progu 0.45
python -m src.evaluate --threshold 0.45
```

---

## Końcowy model i pliki wynikowe

Wszystkie artefakty wynikowe znajdują się w katalogu `artifacts/`:

- **`artifacts/model.joblib`** — końcowy wytrenowany `sklearn.pipeline.Pipeline` zawierający wyuczony słownik TF-IDF, wagi IDF oraz wagi regresji logistycznej L2 (gotowy do bezpośredniego wczytania w `src/predict.py` i `src/evaluate.py`).
- **`artifacts/predictions.csv`** — tabela przewidywań modelu bazowego dla wszystkich 60 wiadomości ze zbioru `data/validation.csv` (`message_id`, `true_label`, `predicted_label`, `spam_probability`, `is_correct`).
- **`artifacts/metrics.json`** — pełny raport ewaluacji modelu bazowego na `data/validation.csv` (próg `0.50`: `TN=40`, `FP=0`, `FN=5`, `TP=15`, `Precision=1.0000`, `Recall=0.7500`, `F1=0.8571`, `Accuracy=0.9167`) wraz ze szczegółową listą błędnie sklasyfikowanych wiadomości.
- **`artifacts/experiments.json`** — zestawienie statystyk gęstości wektorów walidacyjnych oraz wyników wszystkich wariantów z Etapu 6 (w tym najlepszego wariantu z wagami klas `class_weight="balanced"`: `Precision=1.0000`, `Recall=0.9500`, `F1=0.9744`).

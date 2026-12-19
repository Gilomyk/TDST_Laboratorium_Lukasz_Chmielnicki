[Repozytorium GitHub](https://github.com/Gilomyk/TDST_Laboratorium_Lukasz_Chmielnicki)

# Wojskowa Akademia Techniczna

**Przedmiot:** Teoria Decyzji Statystycznych

**Laboratorium nr 4**

**Łukasz Chmielnicki WCY25IV1S4**

**Prowadzący:** Przemysław Czuba

**Narzędzie agenta AI wykorzystane w zadaniu:**

Google Antigravity -- Gemini 4 Neon (Medium)

## 1. Cel i oceniany rezultat

Rozwiązanie zadania miało posłużyć do lokalnej klasyfikacji wiadomości e-mail na grupę prawidłową (`ham`) oraz spamową (`spam`), bez łączenia się z rzeczywistą skrzynką pocztową.

Na podstawie planu z [lab2/sprawozdanie.md](../lab2/sprawozdanie.md) oraz przebiegu delegacji z [lab3/sprawozdanie.md](../lab3/sprawozdanie.md) uzgodniono następujące kluczowe zachowania:
- poprawny odczyt danych CSV w UTF-8 (z obsługą przecinków i wieloliniowych treści) bez modyfikowania oryginalnych zbiorów `train.csv` i `validation.csv` oraz z zachowaniem ich rozłączności,
- dopasowanie reprezentacji TF-IDF (unigramy, `min_df=2`, `max_df=0.5`, normalizacja L2) i regresji logistycznej L2 wyłącznie na `train.csv` oraz zapisanie gotowego modelu wraz ze słownikiem i wagami,
- klasyfikowanie nowych wiadomości zapisanym modelem bez ponownego uczenia i bez etykiety na wejściu,
- ocenę na `validation.csv` dopiero po treningu (macierz pomyłek, `Precision`, `Recall`, `F1-score` dla klasy `spam`) oraz sprawdzenie 5 niewiadomych z planu (tokenizacja i znaki specjalne, filtrowanie słownika i n-gramy, próg i wagi klas, podobne wątki, porównanie z `MultinomialNB`),
- podział kodu na 6 etapów spiętych w `main.py`, utrzymywanie `requirements.txt` oraz uproszczenie wczytywania CSV do jednej funkcji `load_dataset`.

Oceniany rezultat znajduje się w katalogu `projekt/` i obejmuje:
- dokumentację i uruchomienie: [projekt/README.md](../projekt/README.md), [projekt/requirements.txt](../projekt/requirements.txt), [projekt/main.py](../projekt/main.py),
- moduły implementacji: [projekt/src/data_loader.py](../projekt/src/data_loader.py), [projekt/src/features.py](../projekt/src/features.py), [projekt/src/train.py](../projekt/src/train.py), [projekt/src/predict.py](../projekt/src/predict.py), [projekt/src/evaluate.py](../projekt/src/evaluate.py), [projekt/src/experiments.py](../projekt/src/experiments.py),
- dane i artefakty wynikowe: [projekt/data/manifest.json](../projekt/data/manifest.json), [projekt/artifacts/model.joblib](../projekt/artifacts/model.joblib), [projekt/artifacts/predictions.csv](../projekt/artifacts/predictions.csv), [projekt/artifacts/metrics.json](../projekt/artifacts/metrics.json), [projekt/artifacts/experiments.json](../projekt/artifacts/experiments.json).

## 2. Ustalenia code review

Przegląd kodu przeprowadzono początkowo w trybie wyłącznie do odczytu. **Nie znaleziono błędów krytycznych**, które uniemożliwiałyby uruchomienie prototypu lub unieważniały główne wyniki na dostarczonym zbiorze 180 + 60 wiadomości. Zidentyfikowano natomiast potwierdzone błędy logiczne w module eksperymentalnym oraz ograniczenia odporności na przypadki brzegowe.

**Potwierdzone problemy logiczne (w [projekt/src/experiments.py](../projekt/src/experiments.py)):**
1. **Niespójne parsowanie nagłówka `Subject:` i tagów list (`_extract_subject_and_tag`)** — pierwotna wersja zakładała, że pierwsza niepusta linia wiadomości to zawsze `Subject:`, nie usuwała prefiksu `Re:` występującego po tagu listy (np. `[ILUG] Re: Topic`), a luźne `.search()` dla `[...]` mogło traktować dowolny tekst w nawiasach jako tag listy. Skutek: błędny podział na wiadomości powiązane i nowe przy szerszym zbiorze. **Problem naprawiono w trakcie przeglądu** (commit `c485575`, zmiana w [projekt/src/experiments.py](../projekt/src/experiments.py)) przez skanowanie bloku nagłówków pod kątem `^subject:` oraz iteracyjne zdejmowanie zakotwiczonych prefiksów i tagów. Poprawkę zweryfikowano testami brzegowymi i ponownym uruchomieniem `python -m src.experiments` (na obecnym zbiorze podział pozostał bez zmian: `n=18` powiązanych, `n=42` nowych).
2. **Zbyt szeroki regex dla znaku cytowania `>` (`src/experiments.py`, Eksperyment 1)** — wzorzec `token_pattern=r"(?u)\b\w\w+\b|[$%!]+|>"` nie kotwiczy `>` na początku linii, więc dopasowuje także zamykające nawiasy tagów HTML (`<br>`, `</a>`) i adresów. Dodatkowa analiza potwierdziła, że cały wzrost `F1` (`0.8571` → `0.9189`) pochodził z tokenu `>` (mimo `0` linii cytowań w błędach `FN`), a dodanie tych znaków obniżyło `ROC-AUC` (`0.9975` → `0.9938`). Skutek: zniekształcona interpretacja wpływu cytowań w Eksperymencie 1 (bez wpływu na sam zapisany model bazowy).
3. **Zmiana dwóch parametrów naraz w Eksperymencie 2 (`min_df=1, max_df=1.0`)** — uniemożliwiała rozdzielenie wpływu dolnego i górnego progu filtrowania słownika (rozstrzygnięte w dodatkowej analizie: za poprawę jakości odpowiada `min_df=2`).

**Pozostałe uwagi techniczne i ryzyka brzegowe (nieblokujące obecnego prototypu):**
- **Odporność wejścia i wyjścia:** w [projekt/src/data_loader.py](../projekt/src/data_loader.py) brak obsługi UTF-8 BOM (`utf-8-sig`), sprawdzania nadmiarowych kolumn (`row[None]`) i podniesienia `csv.field_size_limit`, a `validate_split_disjointness` jest wywoływane tylko w Etapie 1 (nie w `train.py`/`evaluate.py`/`experiments.py`). W [projekt/src/predict.py](../projekt/src/predict.py) pusty tekst lub tekst spoza słownika (OOV) bez ostrzeżenia dostaje etykietę `ham` przez wyraz wolny (`intercept = -0.9757`).
- **Architektura i dokumentacja:** [projekt/src/evaluate.py](../projekt/src/evaluate.py) w `main()` wywołuje predykcję dwukrotnie i nie używa `strict=True` w `zip(...)`, [projekt/main.py](../projekt/main.py) podmienia globalne `sys.argv`, [projekt/requirements.txt](../projekt/requirements.txt) nie przypina dokładnych wersji bibliotek dla `joblib.load`, a [projekt/README.md](../projekt/README.md) i docstring `main.py` zawierają nieaktualne odwołania do katalogu `lab3/` oraz martwy link `sprawozdanie.md`.

## 3. Zgodność z celem i dowody

Wszystkie 6 etapów uruchomiono ponownie przez [projekt/main.py](../projekt/main.py) (kod wyjścia `0`), a wyniki porównano z artefaktami w `projekt/artifacts/` oraz uzupełniono dodatkową analizą (bez modyfikacji plików projektu).

| Wymagane zachowanie | Konkretny wynik sprawdzenia | Co potwierdza | Czego nie obejmuje |
|---|---|---|---|
| Nienaruszone, rozłączne dane CSV (`train`/`validation`) | [projekt/data/manifest.json](../projekt/data/manifest.json) + Etap 1 `main.py`: 180 i 60 unikalnych ID, 0 wspólnych, 100% zgodności SHA-256 | Poprawny odczyt wieloliniowych CSV, brak modyfikacji danych i brak wycieku po `message_id` | Plików spoza dostarczonego zbioru (np. z UTF-8 BOM, >128 KB lub uszkodzonych wierszy) |
| Trening TF-IDF + LogReg L2 wyłącznie na `train.csv` i zapis modelu | [projekt/artifacts/model.joblib](../projekt/artifacts/model.joblib) (81 380 B), Etapy 2–3 `main.py`: słownik `2839` tokenów (gęstość `3.51%`) | Pełny potok dopasowany wyłącznie na `train.csv` i zapisany do ponownego użycia | Kompatybilności pliku `joblib` między różnymi wersjami `scikit-learn` |
| Inferencja zapisanym modelem bez ponownego uczenia i etykiety | Etap 4 `main.py` ([projekt/src/predict.py](../projekt/src/predict.py)): próbka marketingowa → `spam` (`0.6412`), techniczna → `ham` (`0.2633`) | Działanie zapisanego pipeline'u na nowym tekście bez użycia etykiety | Wykrywania pustych wejść, tekstów obcojęzycznych (OOV) i kodowań innych niż UTF-8 |
| Ewaluacja na `validation.csv` po treningu i porównanie z etykietami | [projekt/artifacts/metrics.json](../projekt/artifacts/metrics.json) i [projekt/artifacts/predictions.csv](../projekt/artifacts/predictions.csv) (`src/evaluate.py`): `TN=40, FP=0, FN=5, TP=15`; `Precision=1.0000`, `Recall=0.7500`, `F1=0.8571`, `Acc=0.9167` | Spójne porównanie predykcji z etykietami tych samych 60 wiadomości i dobrą separację klas (`ham`: `0.16–0.35`, wykryty `spam`: `0.51–0.74`) | Skuteczności na współczesnej poczcie oraz przyczyn samych błędów `FN` (zbadane dopiero w dodatkowej analizie) |
| Weryfikacja 5 niewiadomych z planu | [projekt/artifacts/experiments.json](../projekt/artifacts/experiments.json) + dodatkowa analiza w sesji (5-fold CV na `train.csv`, `ROC-AUC`, izolacja `min_df`/`max_df`, podobieństwo cosinusowe) | Potwierdzenie doboru cech (`min_df=2`, `max_df=0.5`, `ROC-AUC=0.9975`) oraz wpływu nierównowagi klas (`class_weight="balanced"`: `CV F1=0.9214`, `Val F1=0.9744`, `FP=0, FN=1`) | Ewaluacji na osobnym, nowszym zbiorze testowym (poza SpamAssassin) |

**Ocena kluczowego dowodu ([projekt/artifacts/metrics.json](../projekt/artifacts/metrics.json) i [projekt/artifacts/predictions.csv](../projekt/artifacts/predictions.csv)):**
Zestawienie macierzy pomyłek (`TN=40, FP=0, FN=5, TP=15`) z prawdopodobieństwami dla wszystkich 60 wiadomości walidacyjnych pozwala uznać wymaganie poprawnej oceny prototypu za spełnione, ponieważ potwierdza, że zapisany model działa bez wycieku danych, nie generuje fałszywych alarmów i dobrze rozdziela klasy (`ROC-AUC = 0.9975`). Ten sam dowód **nie wystarcza** jednak do uznania gotowości na współczesnej poczcie: zbiór walidacyjny jest mały (60 wiadomości), dodatkowa analiza podobieństwa cosinusowego wykazała powtarzalne szablony spamowe między `train.csv` i `validation.csv` (do `cos = 0.982`, 17/60 wiadomości z `cos >= 0.50`), a jedyny wyraźnie odstający błąd `FN` (`017f0817d4c92951`, `P(spam)=0.2845`) to długi francuskojęzyczny newsletter, z którym angielski słownik nie radzi sobie w żadnym z testowanych wariantów przy progu `0.50`.

## 4. Decyzja z uzasadnieniem

**Decyzja: przyjmuję rozwiązanie w uzgodnionym zakresie lokalnego prototypu dydaktycznego.**

Podstawą przyjęcia jest spełnienie wszystkich kluczowych wymagań z planu (Lab 2) i delegacji (Lab 3): poprawny podział i rozłączność danych, brak wycieku podczas uczenia, ponowne użycie zapisanego modelu bez trenowania, rzetelne porównanie predykcji z etykietami w [projekt/src/evaluate.py](../projekt/src/evaluate.py) oraz powtarzalne uruchomienie wszystkich 6 etapów w [projekt/main.py](../projekt/main.py). Zlecona w trakcie przeglądu poprawka parsowania nagłówka `Subject:` w [projekt/src/experiments.py](../projekt/src/experiments.py) (commit `c485575`) wyeliminowała potwierdzony błąd logiczny w podziale wątków bez pogorszenia wyników.

**Nowe ustalenia z dodatkowej analizy (wyłącznie do odczytu):**
- 5-krotna walidacja krzyżowa na `train.csv` potwierdziła, że przewaga `LogisticRegression(class_weight="balanced")` (`CV F1 = 0.9214`, `Val F1 = 0.9744`, `FP=0, FN=1`) oraz `MultinomialNB(alpha=0.5)` (`CV F1 = 0.9461`, `Val ROC-AUC = 1.0000`) nad modelem bazowym (`CV F1 = 0.7538`, `Val F1 = 0.8571`) nie jest artefaktem małego zbioru walidacyjnego.
- Wyjaśniono przyczynę 5 błędów `FN` modelu bazowego (4 wynikają z przesunięcia progu przez nierównowagę klas 2:1 i wyraz wolny `-0.9757`, a 1 z obcego języka), potwierdzono wartość `min_df=2` oraz wyjaśniono drobną różnicę rozmiaru słownika względem Lab 2 (`2839` vs `2834` tokeny — inny wzorzec tokenizacji we wstępnej eksploracji).

**Pozostające ograniczenia (akceptowane dla prototypu, wymagane do poprawy przed użyciem produkcyjnym):**
- W [projekt/artifacts/model.joblib](../projekt/artifacts/model.joblib) pozostawiono model bazowy (`class_weight=None`, próg `0.50`), co stanowi konserwatywny kompromis (`0` fałszywych alarmów kosztem `5` przeoczonych spamów) bez strojenia pod mały zbiór walidacyjny; w dalszym rozwoju warto wdrożyć `class_weight="balanced"` lub obniżyć próg do `0.40–0.45`.
- Brak walidacji na współczesnej poczcie (HTML/CSS/MIME, inne języki niż angielski) oraz zawyżający wpływ powtarzalnych szablonów spamowych (`cos` do `0.982`).
- Nienaprawione drobniejsze kwestie techniczne i dokumentacyjne: regex `>` w Eksperymencie 1 (`src/experiments.py`), obsługa UTF-8 BOM / długich pól / wejść OOV, przypięcie wersji w `requirements.txt` oraz aktualizacja ścieżek i martwego linku w `projekt/README.md`.

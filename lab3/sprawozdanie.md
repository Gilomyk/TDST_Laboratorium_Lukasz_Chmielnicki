[Repozytorium GitHub](https://github.com/Gilomyk/TDST_Laboratorium_Lukasz_Chmielnicki)

# Wojskowa Akademia Techniczna

**Przedmiot:** Teoria Decyzji Statystycznych

**Laboratorium nr 3**

**Łukasz Chmielnicki WCY25IV1S4**

**Prowadzący:** Przemysław Czuba

**Narzędzie agenta AI wykorzystane w zadaniu:**

Google Antigravity -- Gemini 4 Neon (Medium)

## 1. Delegacja

Treść głównego zapytania dotyczącego realizacji zadania i podziału pracy:

> „Realizacja etapu będzie się odbywała w poniższy sposób:
> 1. Zezwalam na wykonania etapu
> 2. Implementujesz rozwiązanie. W trakcie implementacji sprawdzasz uważnie czy nie popełniłeś błędów w kodzie i czy jest on zgodny z poprzednimi etapami
> 3. Po skońćzeniu mówisz gdzie został umieszczony kod, co zawiera i jak po kolei przetwarza dane
> 4. W razie moich dodatkowych pytań wyjaśnij niejasności
> 5. Po mojej akceptacji możesz zatwierdzić zmiany commitem "lab3: {treść commita}" i wypchnąć na repozytorium https://github.com/Gilomyk/TDST_Laboratorium_Lukasz_Chmielnicki na główną gałąź.
>
> Powiedz czy zrozumiałeś plan działania i czy go akceptujesz.”

W późniejszych krokach dodano dodatkowe polecenia:

> „Tak. Dodatkowo dodaj i modyfikuj plik requirements.txt przy każdej zmianie kodu, żebym mógł szybko zainstalować biblioteki przy ręcznym testowaniu.”

> „Myślę że możemy dorzucić ostatni plik main.py, który łączy wszystkie etapy wykonane do tej pory. Zezwalam”

## 2. Uzasadnienie organizacji pracy

Na początku pracy agent posłużył do pomocy w ustaleniu jakie etapy zostaną wykonane podczas pisania programu. Etapy miały być związane z przepływem danych w modelu klasyfikacji i ewaluacji modelu. Podczas wykonywania etapu agent mógł posłużyć się własnym kodem testowym do sprawdzenia poprawności działania.

Po wykonaniu miał za zadanie przedstawić wykonaną pracę, przekazując informacje na temat trzech wyznaczonych zagadnień:
- miejsce kodu (nazwa pliku i lokalizacja),
- jego zawartość (dodane zmienne i funkcje oraz ich zastosowanie),
- przepływ danych (co bierze na wejście, jak je przetwarza i z użyciem jakich funkcji, co zwraca na wyjściu).

W ten sposób agent tłumaczył wykonaną pracę w prosty i zwięzły sposób bez wchodzenia w szczegóły implementacji, żeby użytkownik łatwo zrozumiał ogólny zamysł danego etapu i mógł samemu przeanalizować ewentualne szczegóły.

Każdy etap został wykonany oddzielnie, żeby użytkownik mógł przeglądać mniejsze bloki kodu, korygować pracę agenta między etapami oraz utrzymać zrozumienie działania programu.

## 3. Jeden moment wykorzystania feedbacku

Agent w pierwszym etapie stworzył funkcję `load_dataset`, która wczytywała i przeprowadzała walidację rekordów wiadomości dla pojedynczego pliku CSV. Żeby nie odwoływać się do ładowanych plików `.csv` wiele razy, agent stworzył dwie nakładki dla pliku `train.csv` i pliku `validation.csv`. Uznałem, że jest to zbędne i wystarczy podać dwie ścieżki jako argumenty, bez wymyślania dodatkowych kroków. Dodatkowo w funkcji agent umieścił bardzo dużo przypadków `raise ...Error`. Spytałem, czy wszystkie są potrzebne i po sprawdzeniu okazało się, że można zmniejszyć ich ilość.

Odpowiedzi agenta na moje pytania:

> „1. Czy `load_train_data` i `load_validation_data` są potrzebne?
> Zgadzam się z Tobą — nie są potrzebne. To jednoliniowe nakładki (`thin wrappers`), które nie dodają żadnej nowej logiki...”

> „2. Czy każdy `raise ...Error` w `load_dataset` jest potrzebny?
> Nie wszystkie są niezbędne — część z nich to nadmiarowy kod defensywny...”

Po przeanalizowaniu obu informacji agent za moją zgodą poprawił program przez pozbycie się nadmiernego kodu.

## 4. Rezultat i ograniczenia

**Linki do projektu, dokumentacji i wyników:**
- Dokumentacja i instrukcja uruchomienia: [README.md](README.md)
- Zależności projektu: [requirements.txt](requirements.txt)
- Główny punkt wejścia (Etapy 1–6): [main.py](main.py)
- Moduły implementacji:
  - [src/data_loader.py](src/data_loader.py) — Etap 1 (odczyt i walidacja CSV)
  - [src/features.py](src/features.py) — Etap 2 (reprezentacja TF-IDF z normalizacją L2)
  - [src/train.py](src/train.py) — Etap 3 (trenowanie regresji logistycznej L2)
  - [src/predict.py](src/predict.py) — Etap 4 (klasyfikacja nowych wiadomości)
  - [src/evaluate.py](src/evaluate.py) — Etap 5 (ewaluacja na `validation.csv`)
  - [src/experiments.py](src/experiments.py) — Etap 6 (weryfikacja 5 niewiadomych z planu)
- Zapisany model i pliki wynikowe:
  - [artifacts/model.joblib](artifacts/model.joblib) — wytrenowany pipeline (TF-IDF + regresja logistyczna L2)
  - [artifacts/predictions.csv](artifacts/predictions.csv) — przewidywania modelu bazowego dla wszystkich 60 wiadomości z `validation.csv`
  - [artifacts/metrics.json](artifacts/metrics.json) — wyniki ewaluacji modelu bazowego na `validation.csv`
  - [artifacts/experiments.json](artifacts/experiments.json) — wyniki eksperymentów porównawczych z Etapu 6

**Odstępstwa od planu:**
Agent na samym końcu stworzył plik `main.py` do sklejenia wszystkich etapów w jeden plik wykonywalny. Podczas samego wykonywania etapów nie było dużo odstępstw poza lekkimi korektami i wyjaśnieniami. Ponieważ plan realizacji projektu był dobrze ułożony, a etapy zapewniły moją kontrolę nad agentem, nie trzeba było zmieniać głównego przebiegu pracy.

W projekcie nie sprawdzono czy klasyfikator dobrze przydziela klasy dla prawdziwych maili we współczesnej poczcie. Nie wykorzystano też małego historycznego zbioru maili dla dodatkowych testów.
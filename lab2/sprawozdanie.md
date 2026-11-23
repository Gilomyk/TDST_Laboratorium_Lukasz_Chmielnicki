[Repozytorium
GitHub](https://github.com/Gilomyk/TDST_Laboratorium_Lukasz_Chmielnicki)

# Wojskowa Akademia Techniczna

**Przedmiot:** Teoria Decyzji Statystycznych

**Laboratorium nr 2**

**Łukasz Chmielnicki WCY25IV1S4**

**Prowadzący:** Przemysław Czuba

**Narzędzie agenta AI wykorzystane w zadaniu:**

Google Antigravity -- Gemini 4 Argon (Medium)

## 1. Jaki jest cel i zakres przygotowywanego prototypu?

Celem projektu jest przygotowanie lokalnego prototypu, który na
podstawie tekstu wiadomości e-mail rozpoznaje, czy jest ona spamem
(`spam`), czy prawidłową wiadomością (`ham`). Na wejściu prototyp
otrzymuje treść wiadomości, a wynikiem jest przypisana jej jedna z dwóch
etykiet. Rozwiązanie ma służyć do wstępnej klasyfikacji poczty, bez
łączenia się z rzeczywistą skrzynką i wykonywania na niej jakichkolwiek
operacji.

W ramach laboratorium należało poznać dostarczone dane, wybrać
odpowiednie podejście i przygotować uzasadniony plan budowy oraz oceny
prototypu. Zadanie kończy się na etapie planowania i nie wymaga
implementacji całego rozwiązania ani wytrenowania końcowego modelu.

## 2. Jakie podejście wybrano i dlaczego?

### Analiza danych

Dane pochodzą z historycznego podzbioru Apache SpamAssassin. Otrzymaliśmy dwa pliki: `train.csv`, przeznaczony do uczenia, oraz `validation.csv`, przeznaczony do późniejszej oceny. Każdy rekord zawiera identyfikator wiadomości (`message_id`), jej treść (`text`) oraz etykietę (`label`).

Analiza danych wykonana przez agenta wykazała następujące liczebności:

- **Zbiór treningowy:** 180 wiadomości - 120 `ham` i 60 `spam`.
- **Zbiór walidacyjny:** 60 wiadomości - 40 `ham` i 20 `spam`.

W obu zbiorach występuje przewaga prawidłowych wiadomości w proporcji 2:1. Nie stwierdzono pustych pól, brakujących etykiet ani powtarzających się identyfikatorów. Dokumentacja wskazuje również na historyczny charakter danych i ostrzega, że wynik uzyskany na tym zbiorze nie potwierdza skuteczności na współczesnej poczcie.

### Reprezentacja tekstu

Do reprezentacji treści wiadomości agent zaproponował wykorzystać metodę **TF-IDF** z normalizacją wektorów L2. Pozwala ona zamienić tekst na wektor liczbowy, w którym większe znaczenie mają słowa charakterystyczne dla danej wiadomości, a mniejsze te występujące często w wielu wiadomościach.

Wstępna próba na zbiorze treningowym pokazała, że surowy słownik zawiera 7653 tokeny, z czego 4798 występuje tylko w jednej wiadomości. Zastosowanie progu `min_df=2` ograniczyło słownik do 2855 tokenów, a dodatkowe ograniczenie `max_df=50%` do 2834. Jest to punkt wyjścia do dalszej pracy, a nie ustawienie potwierdzone jako najlepsze.

Przyjęta reprezentacja zachowuje informację o występowaniu słów i ich względnym znaczeniu, ale w podstawowej wersji pomija część informacji o kolejności słów, znakach specjalnych i formatowaniu. Filtrowanie rzadkich słów może też usunąć wyrazy, które okażą się przydatne w innych wiadomościach.

### Wybór modelu

Jako główny model agent zaproponował **regresję logistyczną z regularyzacją L2**. Jest to klasyfikator pasujący do liczbowej reprezentacji tekstu, który uczy się wag przypisanych poszczególnym cechom. Regularyzacja ogranicza nadmierny wpływ pojedynczych cech, co jest istotne przy małym zbiorze treningowym i dużej liczbie tokenów.

Rozważaną alternatywą jest **Multinomial Naive Bayes**. Jest prosty i często stosowany w klasyfikacji tekstu, jednak opiera się na założeniu warunkowej niezależności cech. Ostatecznie wybieram regresję logistyczną jako rozwiązanie bazowe, natomiast skuteczność obu modeli będzie można porównać dopiero podczas późniejszego trenowania.

## 3. Jak będzie przebiegał plan rozwiązania?

Planowane działania powinny zostać wykonane w następującej kolejności:

1.  **Przygotowanie danych.** Odczytanie plików CSV z zachowaniem
    poprawnej obsługi przecinków i nowych linii w treści wiadomości.
    Oryginalne pliki oraz przygotowany podział na `train.csv` i
    `validation.csv` pozostają bez zmian. Na etapie uczenia
    wykorzystujemy treść i etykiety ze zbioru treningowego.
2.  **Przygotowanie reprezentacji tekstu.** Ujednolicenie tekstu,
    tokenizacja i utworzenie słownika na podstawie wyłącznie danych
    treningowych. Następnie obliczenie wag TF-IDF i normalizacja L2.
    Zapisanie wyuczonego słownika oraz wartości IDF jest konieczne, aby
    nowe wiadomości były przekształcane w taki sam sposób.
3.  **Uczenie klasyfikatora.** Dopasowanie regresji logistycznej do
    wektorów TF-IDF i etykiet ze zbioru treningowego. W wyniku powstają
    wagi modelu, które razem z ustawieniami i elementami wektoryzatora
    należy zachować.
4.  **Klasyfikowanie nowych wiadomości.** Treść nowej wiadomości
    przechodzi przez ten sam proces przygotowania i przekształcenia
    TF-IDF. Następnie model zwraca przewidywaną etykietę `spam` albo
    `ham`. Do samego klasyfikowania nowej wiadomości jej etykieta nie
    jest potrzebna.
5.  **Ocena.** Dopiero po zakończeniu uczenia wykorzystujemy
    `validation.csv`. Model otrzymuje treść wiadomości, generuje
    przewidywania, a następnie porównujemy je z etykietami zapisanymi w
    zbiorze walidacyjnym.

Najważniejsze jest zachowanie rozdziału między uczeniem i oceną.
Wektoryzator, słownik oraz model muszą być dopasowane wyłącznie na
`train.csv`. Wykorzystanie informacji ze zbioru walidacyjnego podczas
uczenia mogłoby skutkować fałszywą oceną jakości rozwiązania.

## 4. Jak zostanie oceniony model?

Do oceny wykorzystamy `validation.csv`, który zawiera 60 wiadomości. Sam
wskaźnik Accuracy nie będzie wystarczający, ponieważ model uzyskujący
wynik około 66,7% mógłby po prostu przypisywać każdej wiadomości
etykietę `ham`, nie wykrywając żadnego spamu.

Podstawą oceny będzie **macierz pomyłek**, pokazująca liczbę poprawnych
i błędnych klasyfikacji. Dodatkowo wykorzystamy trzy miary, traktując
`spam` jako klasę pozytywną:

-   **Precision (precyzja)** - określa, jaka część wiadomości
    oznaczonych przez model jako spam rzeczywiście jest spamem.
    Uwzględnia fałszywe alarmy (`FP`), czyli prawidłowe wiadomości `ham`
    błędnie oznaczone jako spam.
-   **Recall (czułość)** - określa, jaką część wszystkich wiadomości
    spamowych model wykrył. Uwzględnia przeoczony spam (`FN`), czyli
    wiadomości spamowe uznane za `ham`.
-   **F1-score** - łączy Precision i Recall, pozwalając ocenić równowagę
    między wykrywaniem spamu a ograniczaniem fałszywych alarmów.

Dzięki temu będzie można ocenić nie tylko ogólną liczbę poprawnych
odpowiedzi, ale również rodzaj popełnianych błędów. Znaczenie błędów
`FP` i `FN` zależy od zastosowania prototypu, dlatego nie należy
optymalizować jednej miary bez uwzględnienia drugiej.

## 5. Jakie niewiadome mogą wymagać korekty planu?

Przedstawione podejście jest propozycją bazową. Podczas późniejszej
implementacji i trenowania należy sprawdzić kilka założeń:

1. **Tokenizacja i znaki specjalne** - Należy sprawdzić, czy pomijanie wielkich liter, znaków takich jak `$`, `%`, `!` oraz oznaczeń cytowanych wiadomości nie powoduje błędów. Jeśli takie elementy będą widoczne w błędnie sklasyfikowanych wiadomościach, można zmienić tokenizację lub dodać proste cechy opisujące formatowanie.

2. **Filtrowanie słownika i unigramy** - Ustawienia `min_df=2`, `max_df=50%` oraz wykorzystanie pojedynczych słów mogą okazać się zbyt ograniczające. Warto sprawdzić, czy wiadomości walidacyjne nie otrzymują zbyt rzadkich wektorów oraz porównać unigramy z bigramami lub n-gramami znakowymi.

3. **Próg klasyfikacji i proporcje klas** - Należy sprawdzić, czy domyślny próg 0,50 zapewnia odpowiednią równowagę Precision i Recall. Przy zbyt wielu fałszywych alarmach można podnieść próg, a przy zbyt dużej liczbie przeoczonych wiadomości spamowych rozważyć jego obniżenie lub zastosowanie wag klas.

4. **Podobne wątki i szablony wiadomości** - W danych występują podobne tematy i szablony pomiędzy zbiorem treningowym i walidacyjnym. Nie oznacza to automatycznie wykorzystania walidacji podczas uczenia, ale może sprawić, że wynik będzie zbyt optymistyczny w porównaniu z klasyfikacją zupełnie nowych wiadomości. Warto sprawdzić wyniki osobno dla wiadomości powiązanych i nowych, a w razie dużych różnic rozważyć walidację krzyżową grupowaną według wątków.

5. **Porównanie z alternatywnym modelem** - Regresję logistyczną warto porównać z Multinomial Naive Bayes na tych samych danych i przy tych samych miarach. Jeżeli alternatywa zapewni lepszy kompromis między Precision i Recall, można rozważyć zmianę klasyfikatora.

Powyższe punkty są planowanymi sprawdzeniami na etapie dalszej
realizacji projektu. Nie wykonywano ich w ramach laboratorium, ponieważ
jego celem było przygotowanie planu, a nie trenowanie i ocenianie
końcowego modelu.

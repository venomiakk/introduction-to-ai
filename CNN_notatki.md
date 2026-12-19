# Notatki do odpowiedzi: Sieć Konwolucyjna (CNN) dla MNIST (TensorFlow / Keras)

## 1. Cel zadania i struktura projektu

Zadanie ([6_cnn/IAI_6.MD](file:///e:/Repositories/introduction-to-ai/6_cnn/IAI_6.MD)) polega na zbudowaniu i wytrenowaniu w **TensorFlow** sieci konwolucyjnej (**CNN**, *Convolutional Neural Network*) do klasyfikacji zbioru **MNIST** oraz na umiejętności wyjaśnienia szczegółów implementacji i uzasadnienia podjętych decyzji.

### Podział na moduły w `6_cnn/`
* [data_loader.py](file:///e:/Repositories/introduction-to-ai/6_cnn/data_loader.py) – wczytanie MNIST, normalizacja pikseli `[0, 255] -> [0.0, 1.0]`, dodanie wymiaru kanału `(28, 28, 1)` oraz stratyfikowany podział na `train / val / test`.
* [cnn.py](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn.py) – budowa modelu (`build_cnn`), trening z `EarlyStopping` (`train_cnn`) oraz ewaluacja na zbiorze testowym (`evaluate_cnn`).
* [plotter.py](file:///e:/Repositories/introduction-to-ai/6_cnn/plotter.py) – generowanie i zapis 3 wykresów do `6_cnn/plots/` (krzywe uczenia, macierz pomyłek, przykłady błędnych predykcji).
* [experiments.py](file:///e:/Repositories/introduction-to-ai/6_cnn/experiments.py) – eksperymenty hiperparametrowe (zmiana jednego parametru naraz, cache'owanie konfiguracji bazowej) i eksport wyników do Excela [cnn_experiment_results.xlsx](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn_experiment_results.xlsx).
* [main.py](file:///e:/Repositories/introduction-to-ai/6_cnn/main.py) – punkt wejścia z obsługą CLI (`--epochs`, `--batch-size`, `--experiments`, `--seed`).

---

## 2. Teoria CNN — wszystko, o co może zapytać prowadzący

### 2.1 Dlaczego CNN zamiast sieci w pełni połączonej (MLP z Lab 5)?
W Lab 5 spłaszczaliśmy obrazek `28×28` do wektora `784` liczb. Ma to trzy poważne wady przy obrazach:
1. **Utrata struktury przestrzennej 2D:** piksele sąsiadujące w pionie (np. `(5, 5)` i `(6, 5)`) lądują w płaskim wektorze 28 pozycji od siebie — MLP nie wie, że są obok siebie.
2. **Eksplozja liczby parametrów:** przy dużych obrazach (np. `256×256×3 = 196 608` wejść) jedna warstwa `Dense(256)` miałaby ponad 50 milionów wag.
3. **Brak odporności na przesunięcia:** jeśli MLP nauczyło się rozpoznawać kreskę w lewym rogu, to ta sama kreska przesunięta o 3 piksele w prawo trafia w zupełnie inne neurony i sieć musi się jej uczyć od nowa.

**CNN rozwiązuje wszystkie trzy problemy** dzięki trzem własnościom:
* **Lokalne połączenia (*local receptive field*):** każdy neuron warstwy konwolucyjnej patrzy tylko na mały fragment obrazu (np. okno `3×3`), wykorzystując fakt, że sąsiednie piksele są silnie skorelowane.
* **Współdzielenie wag (*weight sharing*):** ten sam filtr (kernel) przesuwa się po całym obrazie — ten sam zestaw 9 wag szuka danej cechy (np. pionowej krawędzi) w każdym miejscu obrazu. Drastycznie zmniejsza to liczbę parametrów i daje **ekwiwariancję na przesunięcia** (*translation equivariance*: przesunięcie obiektu na wejściu powoduje identyczne przesunięcie jego aktywacji na mapie cech).
* **Hierarchiczna ekstrakcja cech:**
  * 1. warstwa konwolucyjna wykrywa proste wzorce niskiego poziomu (krawędzie poziome/pionowe/ukośne, plamki),
  * 2. warstwa składa je w bardziej złożone kształty (łuki, narożniki, pętle),
  * głębsze warstwy rozpoznają fragmenty całych cyfr, a klasyfikator `Dense` na końcu podejmuje decyzję o klasie.

---

### 2.2 Jak działa warstwa konwolucyjna (`Conv2D`)?
Warstwa `Conv2D(filters, kernel_size, strides, padding, activation)` posiada zestaw uczonych małych macierzy wag zwanych **filtrami** lub **jądrami** (*kernels*).

1. **Operacja splotu (technicznie: korelacji krzyżowej):**
   * Filtr (np. `3×3`) przesuwa się po obrazie wejściowym pozycja po pozycji.
   * W każdej pozycji mnożymy elementy filtra przez odpowiadające piksele pod oknem, sumujemy wszystko, dodajemy **bias** $b$, a następnie przepuszczamy przez funkcję aktywacji (**ReLU**).
   * Wynikiem przesunięcia **jednego** filtra po całym obrazie jest jedna **mapa cech** (*feature map* — macierz 2D pokazująca, gdzie dana cecha wystąpiła).
   * Jeśli warstwa ma `filters=32`, to uczy się **32 różnych filtrów** (każdy wykrywa inną cechę), a wyjście ma głębokość **32 kanały**.
   * Jeśli wejście ma więcej niż 1 kanał (np. `32` mapy cech po pierwszej warstwie), to **każdy** filtr w kolejnej warstwie ma kształt `(K_h, K_w, C_in)` (np. `3×3×32`) — sumuje po wszystkich kanałach wejściowych naraz, produkując 1 kanał wyjściowy.

2. **Kluczowe hiperparametry `Conv2D`:**
   * **`kernel_size` (rozmiar filtra, np. `3×3` vs `5×5`):** decyduje o rozmiarze lokalnego okna. W nowoczesnych CNN preferuje się małe filtry **`3×3`**, ponieważ dwa ułożone po sobie bloki `3×3` mają takie samo pole recepcyjne jak jeden `5×5`, ale mniej parametrów ($2 \times 9 = 18 < 25$) i dodatkową nieliniowość ReLU pomiędzy nimi.
   * **`strides` (krok przesuwania, domyślnie `(1, 1)`):** o ile pikseli przesuwamy filtr w każdym kroku. `stride=1` zachowuje pełną rozdzielczość; `stride=2` zmniejsza mapę dwukrotnie.
   * **`padding` (dopełnienie brzegów zerami):**
     * `padding="valid"` (brak dopełnienia): filtr mieści się tylko w całości wewnątrz obrazu, więc obraz kurczy się z każdą warstwą (dla `3×3` o 2 piksele na wymiar: `28 -> 26`), a piksele na brzegach są analizowane rzadziej.
     * `padding="same"` (użyte u nas): dopisuje ramkę zer (dla `3×3` po 1 pikselu z każdej strony), dzięki czemu mapa cech zachowuje identyczny rozmiar przestrzenny (`28 -> 28`), a za redukcję wymiaru odpowiada wyłącznie `MaxPooling2D`.

3. **Wzór na rozmiar przestrzenny wyjścia `Conv2D`:**
   $$W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} - K + 2P}{S} \right\rfloor + 1$$
   gdzie $W_{\text{in}}$ – rozmiar wejścia, $K$ – rozmiar kernela, $P$ – padding, $S$ – stride.
   * Dla `padding="same"` i $S=1$: $W_{\text{out}} = W_{\text{in}}$.
   * Dla `padding="valid"`, $K=3$, $S=1$, $W_{\text{in}}=28$: $W_{\text{out}} = 28 - 3 + 1 = 26$.

4. **Wzór na liczbę parametrów `Conv2D` (BARDZO CZĘSTE PYTANIE NA OBRONIE!):**
   $$\text{Params} = (K_h \cdot K_w \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}$$
   * $K_h \cdot K_w \cdot C_{\text{in}}$ – wagi jednego filtra (rozmiar okna $\times$ liczba kanałów wejściowych),
   * $+ 1$ – jeden bias na filtr,
   * $\cdot\, C_{\text{out}}$ – liczba filtrów w warstwie.
   * **Uwaga:** liczba parametrów `Conv2D` **nie zależy od rozmiaru obrazu** (`28×28` vs `256×256` ma tyle samo wag!), zależy wyłącznie od rozmiaru kernela i liczby kanałów!

---

### 2.3 Warstwa pooling (`MaxPooling2D`)
`MaxPooling2D(pool_size=(2, 2))` dzieli każdą mapę cech na rozłączne bloki `2×2` (domyślny `stride = pool_size = 2`) i z każdego bloku wybiera **wartość maksymalną**.

**Po co stosujemy MaxPooling?**
1. **Redukcja wymiarów przestrzennych o połowę** (`28×28 -> 14×14 -> 7×7`) — 4× mniej elementów po każdej warstwie poolingu, czyli mniej obliczeń i znacznie mniej parametrów po `Flatten()`.
2. **Zwiększenie efektywnego pola recepcyjnego (*receptive field*):** kolejny filtr `3×3` na mapie po poolingu „widzi” znacznie większy obszar oryginalnego obrazu.
3. **Lokalna niezmienniczość na drobne przesunięcia (*local translation invariance*):** jeśli krawędź przesunie się o 1 piksel w obrębie okienka `2×2`, maksimum w tym okienku pozostaje takie samo.
4. **Brak uczonych parametrów (`Param # = 0`):** pooling to czysta operacja agregacji, nie ma wag ani biasów.

*Alternatywy:*
* `AveragePooling2D` – liczy średnią zamiast maksimum (rozmywa silne aktywacje; dla krawędzi w MNIST `MaxPooling` lepiej zachowuje najwyraźniejsze cechy).
* `GlobalAveragePooling2D` – uśrednia całą mapę cech do 1 liczby na kanał (np. `7×7×64 -> 64`), zastępując `Flatten()` i radykalnie redukując liczbę parametrów w klasyfikatorze.

---

### 2.4 Przejście do klasyfikatora (`Flatten` → `Dense` → `Dropout` → `Softmax`)
Sieć CNN dzieli się na dwie logiczne części:
1. **Ekstraktor cech (*feature extractor*):** bloki `Conv2D + MaxPooling2D` zamieniają surowy obraz `(28, 28, 1)` w kompaktową mapę wysokopoziomowych cech `(7, 7, 64)`.
2. **Głowica klasyfikacyjna (*classification head*):**
   * `Flatten()` – rozwija tensor 3D `(7, 7, 64)` w wektor 1D długości `3136` (0 parametrów).
   * `Dense(64, activation="relu")` – łączy wyekstrahowane cechy przestrzenne w kombinacje charakterystyczne dla konkretnych cyfr.
   * `Dropout(0.3)` – regularyzacja: podczas treningu losowo zeruje 30% neuronów (reszta skalowana przez $\frac{1}{1 - 0.3}$ – *inverted dropout*), podczas walidacji/testu wyłączony. Umieszczony za warstwą `Dense`, bo to właśnie ona skupia ponad 91% parametrów i jest najbardziej podatna na przeuczenie.
   * `Dense(10, activation="softmax")` – zwraca rozkład prawdopodobieństwa na 10 wzajemnie wykluczających się klas (`0–9`), sumujący się do `1.0`.

---

## 3. Przygotowanie danych i architektura naszego modelu

### 3.1 Dane ([data_loader.py](file:///e:/Repositories/introduction-to-ai/6_cnn/data_loader.py))
* **Kształt danych:**
  * `Train`: `(54000, 28, 28, 1)` (90% z 60k, stratyfikowany podział `stratify=y_train_full`),
  * `Val`: `(6000, 28, 28, 1)` (10% z 60k, do `EarlyStopping` i strojenia hiperparametrów),
  * `Test`: `(10000, 28, 28, 1)` (nietknięty do końcowej oceny).
* **Dlaczego kształt `(28, 28, 1)` zamiast `(28, 28)` lub `(784,)`?**
  * `Conv2D` wymaga tensora 4D `(batch, height, width, channels)`. Obrazy MNIST są w skali szarości, więc dodajemy ostatni wymiar `1` przez `np.expand_dims(..., axis=-1)` (dla obrazów kolorowych RGB byłoby `3`).
* **Normalizacja:** `astype("float32") / 255.0` → wartości w `[0.0, 1.0]` dla stabilnych gradientów i szybkiej zbieżności.

### 3.2 Dokładna architektura i obliczenie parametrów ([cnn.py](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn.py))

Domyślny model (`conv_filters=(32, 64)`, `kernel_size=(3, 3)`, `dense_units=64`, `dropout_rate=0.3`):

$$\text{Input}(28,28,1) \rightarrow \text{Conv2D}(32) \rightarrow \text{MaxPool}(2\times2) \rightarrow \text{Conv2D}(64) \rightarrow \text{MaxPool}(2\times2) \rightarrow \text{Flatten} \rightarrow \text{Dense}(64) \rightarrow \text{Dropout}(0.3) \rightarrow \text{Dense}(10)$$

| Warstwa | Kształt wyjścia | Wzór na parametry | Liczba parametrów | % całości |
| :--- | :---: | :---: | :---: | :---: |
| `conv2d` (`32`, `3×3`, `same`) | `(28, 28, 32)` | $(3 \cdot 3 \cdot 1 + 1) \cdot 32$ | **320** | 0.15% |
| `max_pooling2d` (`2×2`) | `(14, 14, 32)` | brak wag | **0** | 0% |
| `conv2d_1` (`64`, `3×3`, `same`) | `(14, 14, 64)` | $(3 \cdot 3 \cdot 32 + 1) \cdot 64$ | **18 496** | 8.40% |
| `max_pooling2d_1` (`2×2`) | `(7, 7, 64)` | brak wag | **0** | 0% |
| `flatten` | `(3136,)` | $7 \cdot 7 \cdot 64 = 3136$ | **0** | 0% |
| `dense` (`64`, `ReLU`) | `(64,)` | $3136 \cdot 64 + 64$ | **200 768** | **91.16%** |
| `dropout` (`0.3`) | `(64,)` | brak wag | **0** | 0% |
| `dense_1` (`10`, `Softmax`) | `(10,)` | $64 \cdot 10 + 10$ | **650** | 0.30% |
| **RAZEM** | — | — | **220 234** | **100%** |

> **Świetny punkt na obronę:** Zwróć uwagę, że **obie warstwy konwolucyjne razem mają tylko `18 816` parametrów (8.5% sieci)**, a aż **91.2%** wag siedzi w pierwszej warstwie `Dense(64)` po `Flatten()`. Dlatego głębsza sieć z 3 poolingami (`(32, 64, 128)`) ma paradoksalnie **mniej** parametrów niż płytsza sieć z 1 poolingiem (`(32,)`)!

### 3.3 Kompilacja i trening
* **Optymalizator:** `Adam(learning_rate=1e-3)` – adaptacyjny krok uczenia (łączy Momentum + RMSProp), szybka i stabilna zbieżność.
* **Funkcja straty:** `sparse_categorical_crossentropy` – entropia krzyżowa dla etykiet całkowitych `0..9` (bez potrzeby tworzenia macierzy one-hot).
* **Batch size:** `128` (422 aktualizacje wag na epokę).
* **Callback:** `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` – przerywa trening po 3 epokach bez poprawy `val_loss` i przywraca wagi z najlepszej epoki.

---

## 4. Wyniki modelu bazowego i analiza wykresów

### 4.1 Wyniki ogólne i porównanie z MLP (Lab 5)

| Model | Liczba parametrów | Test Accuracy | Liczba błędów (na 10 000) | Test Loss |
| :--- | :---: | :---: | :---: | :---: |
| **MLP (Lab 5: `256 -> 128`)** | 235 146 | 98.03% | 197 | 0.0618 |
| **CNN bazowy (Lab 6: `32 -> 64`)** | **220 234** | **99.09%** | **91** | **0.0268** |
| **CNN kompaktowy (`16 -> 32`)** | **105 866** | **99.08%** | **92** | **0.0295** |
| **CNN 3-blokowy (`32 -> 64 -> 128`)** | **167 114** | **99.37%** | **63** | **0.0205** |

* **Kluczowy wniosek:** CNN przy **mniejszej liczbie parametrów** niż MLP zmniejsza liczbę błędów **ponad dwukrotnie** (z 197 do 91 dla baseline'u, a dla wersji 3-blokowej ponad trzykrotnie — do 63 błędów!). To najlepiej dowodzi wyższości ekstrakcji cech przestrzennych 2D nad spłaszczaniem obrazu.

### 4.2 Wyniki per klasa (arkusz `CNN_Per_Class` w Excelu)

| Cyfra | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0.9969 | 0.9918 | **0.9944** | 980 |
| **1** | 0.9938 | 0.9965 | **0.9952** | 1135 |
| **2** | 0.9903 | 0.9932 | 0.9918 | 1032 |
| **3** | 0.9921 | 0.9911 | 0.9916 | 1010 |
| **4** | 0.9879 | 0.9959 | 0.9919 | 982 |
| **5** | 0.9899 | 0.9888 | 0.9893 | 892 |
| **6** | 0.9937 | 0.9906 | 0.9922 | 958 |
| **7** | 0.9893 | 0.9874 | 0.9883 | 1028 |
| **8** | 0.9857 | 0.9918 | 0.9887 | 974 |
| **9** | 0.9890 | 0.9812 | **0.9851** | 1009 |

### 4.3 Co widać na wykresach (`6_cnn/plots/`)
1. **[cnn_training.png](file:///e:/Repositories/introduction-to-ai/6_cnn/plots/cnn_training.png) (krzywe uczenia):**
   * Sieć uczy się błyskawicznie — już po 2. epoce osiąga >98% `val_accuracy`.
   * Najlepszy wynik `val_loss` przypada na **7. epokę** (`best_epoch = 7`). W epokach 8–10 `train_loss` nadal spada, ale `val_loss` lekko rośnie — zaczyna się delikatne przeuczenie i `EarlyStopping` zatrzymuje trening po 10. epoce, przywracając wagi z epoki 7.
   * **Częste pytanie: dlaczego w epokach 1–4 `val_accuracy` jest wyższe niż `train_accuracy` (a `val_loss < train_loss`)?** Z dwóch powodów: (1) `Dropout(0.3)` osłabia sieć podczas treningu, a na walidacji działa 100% neuronów; (2) `train_accuracy` to średnia z całej epoki (wliczając początek epoki ze słabszymi wagami), a `val_accuracy` liczone jest na samym końcu epoki po wszystkich 422 aktualizacjach.
2. **[cnn_confusion_matrix.png](file:///e:/Repositories/introduction-to-ai/6_cnn/plots/cnn_confusion_matrix.png) (macierz pomyłek):**
   * Aż **9 909 / 10 000** poprawnych klasyfikacji (przekątna bardzo czysta, poza przekątną pojedyncze wartości `0–8`).
   * Najłatwiejsze cyfry: **`1`** (F1 = 0.9952) i **`0`** (F1 = 0.9944).
   * Najczęstsze pomyłki: **`9` → `4`** (8 razy), **`7` → `2`** (6 razy), **`3` → `5`** (5 razy), **`9` → `7`** (5 razy), **`5` → `3`** (4 razy).
3. **[cnn_misclassified.png](file:///e:/Repositories/introduction-to-ai/6_cnn/plots/cnn_misclassified.png) (przykłady błędów):**
   * Błędne próbki to w większości skrajnie niestaranne pismo, trudne nawet dla człowieka (np. `9` z niedomkniętą pętlą przypominające `4`, `3` z płaską górą wyglądające jak `5`, rozbite `8` wyglądające jak `2` lub `9`).

---

## 5. Eksperymenty hiperparametrowe i ich wyniki ([cnn_experiment_results.xlsx](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn_experiment_results.xlsx))

Wszystkie eksperymenty wykonano metodą **OFAT** (*One Factor At a Time*) — zmieniamy jeden hiperparametr względem konfiguracji bazowej (`conv_filters=(32, 64)`, `kernel_size=(3, 3)`, `dropout_rate=0.3`, `learning_rate=0.001`, `batch_size=128`), z ustalonym ziarnem losowości `seed=42`.

### 5.1 Architektura konwolucyjna (`conv_filters`)

| `conv_filters` | Parametry | Best Epoch | Train Acc | Val Acc | Test Acc | Test Loss | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(32,)` | **402 442** | 9 / 12 | 98.57% | 98.45% | 98.54% | 0.0455 | 34.16 |
| `(16, 32)` | **105 866** | 7 / 10 | 98.59% | 98.58% | 99.08% | 0.0295 | 22.23 |
| `(32, 64)` *(bazowy)* | 220 234 | 7 / 10 | 98.88% | 98.80% | 99.09% | 0.0268 | 41.93 |
| **`(32, 64, 128)`** | **167 114** | 9 / 12 | 99.38% | **99.08%** | **99.37%** | **0.0205** | 65.59 |

**Wnioski:**
* **Jedna warstwa konwolucyjna `(32,)` wypada najgorzej (`98.54%`) i ma NAJWIĘCEJ parametrów (`402k`)!** Dlaczego? Po jednym poolingu mapa ma aż `14×14×32 = 6272` elementów, więc `Dense(64)` dostaje ogromną macierz wag (`401k`), a sieć nie buduje hierarchii cech.
* **Dodanie 2. bloku (`(16, 32)` i `(32, 64)`)** daje ogromny skok dokładności (+0.55 pp, do ~`99.09%`) przy znacznie mniejszej liczbie parametrów (`106k` i `220k`).
* **3 bloki (`(32, 64, 128)`)** osiągają najlepszy wynik ze wszystkich eksperymentów (**99.37%**, `Test Loss = 0.0205`) i mają **mniej parametrów** (`167k`) niż model 2-blokowy (`220k`), ponieważ trzeci pooling redukuje mapę do `3×3×128 = 1152` przed `Flatten()`. Koszt to dłuższy czas treningu na CPU (`65.6 s` vs `41.9 s`).

### 5.2 Rozmiar filtra (`kernel_size`)

| `kernel_size` | Parametry | Best Epoch | Train Acc | Val Acc | Test Acc | Test Loss | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`(3, 3)`** *(bazowy)* | 220 234 | 7 / 10 | 98.88% | 98.80% | 99.09% | **0.0268** | **41.93** |
| `(5, 5)` | 253 514 | 5 / 8 | 98.90% | 98.85% | **99.14%** | 0.0306 | 49.46 |

**Wnioski:**
* Kernel `5×5` daje minimalnie wyższe `Test Acc` (+0.05 pp, zaledwie 5 obrazków różnicy na 10 000), ale ma wyższy `Test Loss` (`0.0306` vs `0.0268`), o `+33 280` więcej parametrów w warstwach konwolucyjnych (bo $5^2 = 25$ vs $3^2 = 9$ wag na kanał — prawie 2.8× więcej w `Conv2D`) i wolniejszy trening (`49.5 s` vs `41.9 s`).
* Wybór `3×3` jest w pełni uzasadniony jako lepszy kompromis jakości, liczby parametrów i szybkości.

### 5.3 Regularyzacja `Dropout` (`dropout_rate`)

| `dropout_rate` | Best Epoch | Train Acc | Val Acc | Test Acc | Test Loss | Overfit Gap (`Train - Test`) | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` (brak) | 5 / 8 | **99.31%** | 98.65% | 98.93% | 0.0332 | **+0.38%** *(przeuczenie)* | 33.81 |
| **`0.3`** *(bazowy)* | 7 / 10 | 98.88% | **98.80%** | **99.09%** | **0.0268** | `-0.21%` | 41.93 |
| `0.5` | 5 / 8 | 97.63% | 98.73% | 98.92% | 0.0338 | `-1.29%` *(mocna regularyzacja)* | 33.72 |

**Wnioski:**
* **Bez Dropoutu (`0.0`):** najwyższa dokładność treningowa (`99.31%`), ale **dodatni overfit gap (`+0.38%`)** i gorszy wynik na teście (`98.93%`, `loss = 0.0332`) — sieć szybciej zapamiętuje dane treningowe i `EarlyStopping` musi ją zatrzymać już na 5. epoce.
* **Zbyt silny Dropout (`0.5`):** wyłącza połowę z 64 neuronów w `Dense`, utrudniając uczenie (niskie `Train Acc = 97.63%`, wyższy `Test Loss = 0.0338`).
* **`Dropout(0.3)`:** złoty środek — najwyższe `Val Acc` (`98.80%`), najwyższe `Test Acc` (`99.09%`) i najniższy `Test Loss` (`0.0268`).

### 5.4 Współczynnik uczenia (`learning_rate` dla Adam)

| `learning_rate` | Epochs Run | Best Epoch | Train Acc | Val Acc | Test Acc | Test Loss | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0001` (`1e-4`) | 15 | 15 | 98.15% | 98.47% | 98.78% | 0.0367 | 62.56 |
| **`0.001` (`1e-3`)** *(bazowy)* | 10 | 7 | **98.88%** | **98.80%** | **99.09%** | **0.0268** | 41.93 |
| `0.01` (`1e-2`) | 5 | 2 | 97.36% | 98.07% | 98.30% | 0.0538 | 21.42 |

**Wnioski:**
* **`1e-4` (za mały):** uczy się bardzo wolno — nawet po pełnych 15 epokach wciąż nie osiągnął plateau (`best_epoch = 15`) i kończy na `98.78%` w `62.6 s`.
* **`1e-2` (za duży):** kroki są zbyt agresywne, wagi „przeskakują” dobre minima; `val_loss` przestaje spadać już po **2. epoce**, a `Test Acc` spada do najgorszego wyniku w całej tabeli (**98.30%**, `Test Loss = 0.0538`).
* **`1e-3`:** domyślna wartość Adama daje najlepszą zbieżność i najniższą stratę.

### 5.5 Rozmiar mini-batcha (`batch_size`)

| `batch_size` | Epochs Run | Best Epoch | Train Acc | Val Acc | Test Acc | Test Loss | Overfit Gap | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32` | 11 | 8 | 99.29% | **98.95%** | **99.11%** | 0.0284 | `+0.18%` | 74.82 |
| **`128`** *(bazowy)* | 10 | 7 | 98.88% | 98.80% | 99.09% | 0.0268 | `-0.21%` | **41.93** |
| `512` | 15 | 12 | 98.92% | 98.73% | 99.08% | **0.0259** | `-0.16%` | 60.52 |

**Wnioski:**
* Wszystkie trzy wartości dają niemal identyczną dokładność testową (`99.08%–99.11%`), ale różnią się **dynamiką i czasem treningu**:
  * `batch_size=32`: aż `1688` aktualizacji na epokę → słabsza wektoryzacja na CPU, prawie **2× dłuższy czas** (`74.8 s` vs `41.9 s`) za zysk zaledwie `+0.02 pp`.
  * `batch_size=512`: tylko `106` aktualizacji na epokę → potrzebuje aż `15` epok (`best_epoch = 12`), przez co sumarycznie też trwa dłużej (`60.5 s`).
  * **`batch_size=128`:** najszybszy całkowity czas treningu (`41.9 s`) przy praktycznie identycznej skuteczności (`99.09%`).

---

## 6. Szybka ściągawka — najczęstsze pytania na obronę (Q&A)

1. **Ile parametrów ma pierwsza i druga warstwa `Conv2D` w Twoim modelu? Jak to policzyłeś?**
   * Wzór: $(K_h \cdot K_w \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}$.
   * 1. warstwa (`32` filtry `3×3`, wejście 1 kanał): $(3 \cdot 3 \cdot 1 + 1) \cdot 32 = 320$.
   * 2. warstwa (`64` filtry `3×3`, wejście 32 kanały): $(3 \cdot 3 \cdot 32 + 1) \cdot 64 = 18\,496$.

2. **Dlaczego zwiększając liczbę bloków z `(32,)` na `(32, 64, 128)` spadła całkowita liczba parametrów (z `402k` do `167k`)?**
   * Ponieważ każdy blok kończy się warstwą `MaxPooling2D(2×2)`, która zmniejsza rozmiar przestrzenny mapy cech 4-krotnie (`14×14 -> 7×7 -> 3×3`). Przez to wektor po `Flatten()` maleje z `6272` do `1152`, co drastycznie zmniejsza liczbę wag w warstwie `Dense(64)`, gdzie znajduje się większość parametrów sieci.

3. **Dlaczego użyłeś `padding="same"` zamiast `"valid"`?**
   * Żeby zachować pełny rozmiar mapy cech po konwolucji (`28×28`, `14×14`) i nie tracić informacji z pikseli na krawędziach obrazu; za kontrolowane zmniejszanie wymiarów odpowiada wyłącznie `MaxPooling2D`.

4. **Co by się stało, gdyby usunąć funkcję aktywacji `ReLU` z warstw `Conv2D`?**
   * Konwolucja jest operacją liniową — bez nieliniowej aktywacji (ReLU) złożenie wielu warstw konwolucyjnych zredukowałoby się matematycznie do jednej operacji liniowej i sieć nie byłaby w stanie uczyć się złożonych, nieliniowych kształtów cyfr.

5. **Dlaczego `MaxPooling2D` ma 0 parametrów?**
   * Bo nie mnoży wejścia przez żadne wagi — wykonuje wyłącznie stałą operację wyboru maksimum z okienka `2×2`.

6. **Dlaczego w CNN rośnie liczba filtrów w kolejnych warstwach (`32 -> 64 -> 128`) podczas gdy rozmiar przestrzenny maleje (`28 -> 14 -> 7 -> 3`)?**
   * W pierwszych warstwach obraz ma dużą rozdzielczość, ale wystarczy mało prostych filtrów (krawędzie w kilku kierunkach). Głębiej rozdzielczość przestrzenna jest mniejsza, ale kombinacji kształtów (łuki, pętle, skrzyżowania kresek) jest znacznie więcej, więc potrzeba więcej filtrów (kanałów), żeby je reprezentować.

7. **Czy `Dropout` można dawać też po warstwach `Conv2D`?**
   * Można (najlepiej `SpatialDropout2D`, który zeruje całe mapy cech zamiast pojedynczych pikseli, bo sąsiednie piksele są skorelowane), ale warstwy `Conv2D` mają u nas mało parametrów (`8.5%` sieci) i już są naturalnie regularyzowane przez współdzielenie wag. Największe ryzyko przeuczenia jest w warstwie `Dense(64)` (`91%` parametrów), więc `Dropout(0.3)` umieszczony właśnie tam daje najlepszy efekt.

8. **Jak można by jeszcze poprawić wynik naszego CNN (ponad 99.4%)?**
   * Dodać **Data Augmentation** (lekkie losowe obroty ±10°, przesunięcia, skalowanie), **`BatchNormalization`** (stabilizacja rozkładu aktywacji i szybsza zbieżność), zastąpić `Flatten() -> Dense(64)` przez **`GlobalAveragePooling2D`** albo użyć harmonogramu `learning_rate` (np. `ReduceLROnPlateau`).

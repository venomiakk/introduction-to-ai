# Notatki do odpowiedzi: Klasyfikator i Autoenkoder MNIST (TensorFlow / Keras)

## 1. Cel zadania i struktura projektu

Zadanie ([5_mnist/IAI_5.MD](file:///home/adrian/stud/introduction-to-ai/5_mnist/IAI_5.MD)) polega na zbudowaniu i wytrenowaniu w **TensorFlow** dwóch **niezależnych** sieci neuronowych złożonych wyłącznie z **warstw w pełni połączonych (*fully connected* / `Dense`)** dla zbioru **MNIST**:
1. **Klasyfikator** (uczenie nadzorowane) – rozpoznawanie odręcznych cyfr `0–9`.
2. **Autoenkoder** (uczenie samonadzorowane / nienadzorowane) – kompresja obrazu do przestrzeni ukrytej (*latent space*) i rekonstrukcja z powrotem do `28×28`.

### Podział na moduły w `5_mnist/`
* `data.py` – wczytanie MNIST, normalizacja, spłaszczenie, stratyfikowany podział `train / val / test`.
* `classifier.py` – definicja, trening (`EarlyStopping`) i ewaluacja klasyfikatora FC.
* `autoencoder.py` – definicja enkodera, dekodera i pełnego autoenkodera (Keras Functional API), trening i ewaluacja rekonstrukcji.
* `plotter.py` – generowanie i zapis wykresów do `5_mnist/plots/` (backend `Agg`, bez okien GUI).
* `experiments.py` – seria eksperymentów hiperparametrowych dla obu modeli + eksport wyników do wieloarkuszowego Excela `mnist_experiment_results.xlsx`.
* `main.py` – punkt wejścia z obsługą flag CLI (`--only`, `--epochs`, `--batch-size`, `--latent-dim`, `--skip-2d`, `--experiments`, `--seed`).

---

## 2. Zbiór danych MNIST i przygotowanie danych (`5_mnist/data.py`)

**MNIST** zawiera **70 000** obrazów w skali szarości `28×28` pikseli (60 000 treningowych + 10 000 testowych), 10 klas (`0–9`).

Funkcja `load_mnist_data()` wykonuje 3 kluczowe kroki:

1. **Normalizacja pikseli (`[0, 255] -> [0.0, 1.0]`, typ `float32`)**:
   ```python
   x_train_full = x_train_full.astype("float32") / 255.0
   ```
   * **Dlaczego normalizujemy?** Duże wartości wejściowe (`0..255`) powodują duże wartości aktywacji i niestabilne gradienty, co spowalnia zbieżność. Przeskalowanie do `[0, 1]` stabilizuje uczenie.
   * **Dlaczego `[0, 1]`, a nie standaryzacja Z-score (`(x - mean)/std`) jak w lab 3 (Iris)?** W Iris każda cecha miała inną skalę i jednostkę (długość vs szerokość płatka). W obrazku wszystkie 784 piksele mają identyczną, znaną skalę `[0, 255]`. Co więcej, wyjście dekodera autoenkodera używa funkcji **Sigmoid** z zakresem `(0, 1)` – normalizacja do `[0, 1]` gwarantuje zgodność zakresów wejścia i wyjścia!
   * **Dlaczego `float32`?** Jest domyślnym typem wag w TensorFlow (2× mniejsze zużycie pamięci i szybsze obliczenia wektorowe niż `float64`, przy w pełni wystarczającej precyzji).

2. **Spłaszczenie obrazków (`(N, 28, 28) -> (N, 784)`)**:
   * Warstwa w pełni połączona (`Dense`) przyjmuje płaski wektor cech 1D, więc każdy obrazek `28×28` zamieniamy na wektor długości **784**.
   * **Ważne ograniczenie (częste pytanie):** spłaszczenie niszczy informację o sąsiedztwie przestrzennym 2D (piksel `(5, 5)` i `(6, 5)` sąsiadują ze sobą na obrazku, ale w wektorze są oddalone o 28 pozycji). W praktyce do obrazów stosuje się sieci konwolucyjne (**CNN**), ale MNIST jest wycentrowany i prosty, więc nawet zwykłe MLP osiąga ~98% skuteczności.

3. **Stratyfikowany podział na `train / val / test`**:
   * `Train`: **54 000** (90% z 60k) – na tych danych aktualizowane są wagi.
   * `Validation`: **6 000** (10% z 60k) – służy do monitorowania przeuczenia (`EarlyStopping`) i doboru hiperparametrów.
   * `Test`: **10 000** – całkowicie nietknięty podczas treningu i strojenia; służy wyłącznie do końcowej, bezstronnej oceny generalizacji (brak *data leakage*).
   * `stratify=y_train_full` gwarantuje zachowanie identycznych proporcji każdej z 10 cyfr w `train` i `val`.

---

## 3. Część 1: Klasyfikator w pełni połączony (`5_mnist/classifier.py`)

### Architektura i liczba parametrów
$$\text{Input}(784) \rightarrow \text{Dense}(256, \text{ReLU}) \rightarrow \text{Dropout}(0.2) \rightarrow \text{Dense}(128, \text{ReLU}) \rightarrow \text{Dropout}(0.2) \rightarrow \text{Dense}(10, \text{Softmax})$$

Liczba trenowalnych parametrów (dla warstwy `Dense`: $\text{in} \times \text{out} + \text{out}$ biasów):
* `dense_1`: $784 \times 256 + 256 = \mathbf{200\,960}$
* `dropout_1`: $0$ (brak wag)
* `dense_2`: $256 \times 128 + 128 = \mathbf{32\,896}$
* `dropout_2`: $0$
* `class_probs`: $128 \times 10 + 10 = \mathbf{1\,290}$
* **Łącznie:** **`235 146` parametrów** (~918 KB w `float32`).

### Uzasadnienie decyzji implementacyjnych
1. **Dwie malejące warstwy ukryte (`256 -> 128`):** tworzą hierarchię cech – pierwsza warstwa wyłapuje prostsze wzorce pikseli (kreski, łuki), a druga łączy je w bardziej abstrakcyjne kształty cyfr, stopniowo redukując wymiar z `784` do `10`.
2. **Funkcja aktywacji `ReLU` ($\max(0, z)$) w warstwach ukrytych:**
   * Wprowadza nieliniowość (bez niej złożenie warstw liniowych zredukowałoby się do jednej macierzy).
   * Nie nasyca się dla $z > 0$ (pochodna = 1), co przeciwdziała zanikaniu gradientu (*vanishing gradient*), w przeciwieństwie do `sigmoid`/`tanh`.
3. **Regularyzacja `Dropout(0.2)`:**
   * Podczas **treningu** w każdym kroku losowo zeruje 20% wyjść neuronów (pozostałe są skalowane przez $\frac{1}{1 - 0.2} = 1.25$ – tzw. *inverted dropout*, żeby wartość oczekiwana sygnału pozostała niezmieniona).
   * Zmusza sieć do rozproszenia wiedzy na wiele neuronów zamiast polegania na pojedynczych „zapamiętanych” pikselach (zapobiega *co-adaptation* i przeuczeniu).
   * Podczas **walidacji i testowania** Dropout jest **automatycznie wyłączany** (aktywne jest 100% sieci) – dlatego czasem `val_acc`/`test_acc` bywa wyższe niż `train_acc`!
4. **Wyjście `Dense(10, activation="softmax")`:**
   * Klasy cyfr się wzajemnie wykluczają (każdy obrazek to dokładnie jedna cyfra).
   * Softmax zamienia 10 surowych logitów $z_k$ na rozkład prawdopodobieństwa $\hat{y}_k = \frac{e^{z_k}}{\sum_j e^{z_j}} \in (0, 1)$ sumujący się do `1.0`.
5. **Funkcja straty `sparse_categorical_crossentropy`:**
   * Matematycznie jest to dokładnie ta sama entropia krzyżowa co `categorical_crossentropy`: $L = -\frac{1}{N} \sum_{i=1}^{N} \log(\hat{y}_{i, y_i})$.
   * Różnica jest wyłącznie techniczna: `sparse` przyjmuje etykiety jako liczby całkowite `0..9`, oszczędzając pamięć (nie trzeba tworzyć macierzy one-hot `(54000, 10)`).
6. **Optymalizator `Adam(learning_rate=1e-3)`:**
   * Łączy zalety **Momentum** (wykładnicza średnia gradientów – wygładza oscylacje) i **RMSProp** (wykładnicza średnia kwadratów gradientów – indywidualnie dostosowuje krok uczenia dla każdej wagi).
   * Znacznie szybsza i stabilniejsza zbieżność niż zwykły SGD bez ręcznego harmonogramu kroku uczenia.
7. **Mini-batch (`batch_size=128`):**
   * Zbiór treningowy ma 54 000 próbek, więc jedna epoka to $\lceil 54000 / 128 \rceil = 422$ aktualizacje wag.
   * Daje kompromis między szybkością wektoryzacji CPU a lekkim „szumem” gradientu, który pomaga wydostawać się z płytkich minimów lokalnych (w przeciwieństwie do full-batch GD z lab 3).
8. **`EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)`:**
   * Monitoruje stratę na zbiorze walidacyjnym; jeśli przez 4 kolejne epoki `val_loss` nie poprawia najlepszego wyniku, przerywa trening i przywraca wagi z najlepszej epoki (`best_epoch`).

### Wyniki domyślnego klasyfikatora
* **Test Accuracy:** **98.03%** (`Test Loss: 0.0618`), zatrzymanie po 11 epokach (~15 s na CPU).
* **Wyniki per klasa (ze zbioru testowego, arkusz `Classifier_Per_Class` w Excelu):**

| Cyfra | Precision | Recall | F1-Score | Support |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0.9877 | 0.9857 | 0.9867 | 980 |
| **1** | 0.9894 | 0.9912 | **0.9903** | 1135 |
| **2** | 0.9770 | 0.9874 | 0.9822 | 1032 |
| **3** | 0.9641 | 0.9842 | 0.9740 | 1010 |
| **4** | 0.9876 | 0.9705 | 0.9789 | 982 |
| **5** | 0.9908 | 0.9675 | 0.9790 | 892 |
| **6** | 0.9822 | 0.9802 | 0.9812 | 958 |
| **7** | 0.9813 | 0.9718 | 0.9765 | 1028 |
| **8** | 0.9756 | 0.9846 | 0.9801 | 974 |
| **9** | 0.9686 | 0.9772 | **0.9729** | 1009 |

* **Obserwacje z macierzy pomyłek (`classifier_confusion_matrix.png`) i błędnych predykcji (`classifier_misclassified.png`):**
  * Najłatwiejsze do rozpoznania: **`1`** (F1 = 0.9903) i **`0`** (F1 = 0.9867) – najbardziej charakterystyczne, proste kształty.
  * Najtrudniejsze / najczęstsze pomyłki: **`4` mylona z `9`** (15 razy), **`5` mylona z `3`** (15 razy), **`7` mylona z `2`** (12 razy) – cyfry naturalnie podobne wizualnie przy niestarannym piśmie odręcznym (co wyraźnie widać na wykresie `classifier_misclassified.png`).

---

## 4. Część 2: Autoenkoder w pełni połączony (`5_mnist/autoencoder.py`)

### Idea i zasada działania
Autoenkoder uczy się w trybie **samonadzorowanym (*self-supervised*)** – nie dostaje etykiet klas (`y`), lecz próbuje odtworzyć własne wejście (`model.fit(x_train, x_train)`). Składa się z dwóch symetrycznych części:
1. **Enkoder** $z = f_\theta(x)$ – mapuje wejście $x \in [0, 1]^{784}$ do niskowymiarowej przestrzeni ukrytej (*latent space / bottleneck*) $z \in \mathbb{R}^d$.
2. **Dekoder** $\hat{x} = g_\phi(z)$ – odtwarza obraz $\hat{x} \in (0, 1)^{784}$ wyłącznie na podstawie skompresowanego wektora $z$.

### Architektura i liczba parametrów (domyślnie `latent_dim = 32`)
$$\underbrace{784 \rightarrow 256\text{ (ReLU)} \rightarrow 64\text{ (ReLU)} \rightarrow 32\text{ (Linear)}}_{\text{Enkoder}} \;\longrightarrow\; \underbrace{64\text{ (ReLU)} \rightarrow 256\text{ (ReLU)} \rightarrow 784\text{ (Sigmoid)}}_{\text{Dekoder}}$$

Liczba parametrów:
* **Enkoder:** $(784 \cdot 256 + 256) + (256 \cdot 64 + 64) + (64 \cdot 32 + 32) = 200\,960 + 16\,448 + 2\,080 = \mathbf{219\,488}$
* **Dekoder:** $(32 \cdot 64 + 64) + (64 \cdot 256 + 256) + (256 \cdot 784 + 784) = 2\,112 + 16\,640 + 201\,488 = \mathbf{220\,240}$
* **Łącznie:** **`439 728` parametrów** (lekka asymetria między enkoderem a dekoderem wynika z różnej liczby biasów na wyjściu: `32` vs `784`).
* **Współczynnik kompresji:** $784 / 32 = \mathbf{24.5\times}$ (obraz zajmuje 24.5 razy mniej liczb niż oryginał).

### Uzasadnienie decyzji implementacyjnych
1. **Keras Functional API zamiast `Sequential`:**
   * Pozwala zbudować oddzielne, współdzielące wagi obiekty `encoder`, `decoder` oraz złożony `autoencoder = Model(inp, decoder(encoder(inp)))`.
   * Po wytrenowaniu `autoencoder` mamy osobny dostęp do samego kodowania (`encoder.predict(x)`) oraz generowania obrazów z kodów (`decoder.predict(z)`).
2. **Dlaczego wąskie gardło (*bottleneck*) musi mieć $d \ll 784$?**
   * Gdyby warstwa ukryta miała $d \ge 784$, sieć mogłaby nauczyć się trywialnej **funkcji tożsamościowej** ($\hat{x} = x$) – kopiując piksele 1:1 bez odkrywania żadnych istotnych cech danych (*overcomplete autoencoder* bez dodatkowej regularyzacji).
   * Silne zwężenie (`784 -> 32`) wymusza wyekstrahowanie globalnej struktury cyfr (pętle, skosy, grubość kresek).
3. **Aktywacja `linear` na warstwie `latent_space`:**
   * Gdyby użyć `ReLU` na warstwie bottlenecku, wszystkie współrzędne kodu ukrytego musiałyby być $\ge 0$ (odcinałoby to całą ujemną część przestrzeni, a przy 2D zbiło punkty wyłącznie do I ćwiartki układu współrzędnych).
   * Aktywacja liniowa pozwala wykorzystać pełną przestrzeń $\mathbb{R}^d$ (wartości dodatnie i ujemne).
4. **Aktywacja `sigmoid` na wyjściu dekodera:**
   * Ponieważ piksele wejściowe są znormalizowane do `[0, 1]`, funkcja `sigmoid` ($\sigma(z) = \frac{1}{1+e^{-z}}$) naturalnie ogranicza rekonstruowane piksele dokładnie do tego samego zakresu `(0, 1)`.
5. **Funkcja straty `MSE` (Mean Squared Error) + dodatkowa metryka `MAE`:**
   $$L_{\text{MSE}}(x, \hat{x}) = \frac{1}{784} \sum_{j=1}^{784} (x_j - \hat{x}_j)^2$$
   * Intuicyjna geometrycznie (średni kwadrat błędu jasności piksela); mocno karze duże rozbieżności pojedynczych pikseli.
   * W eksperymentach porównano ją też z **Binary Cross-Entropy (`binary_crossentropy`)** – obie dały niemal identyczne Test MSE (`0.00619` vs `0.00620`), przy czym MSE uczyło się szybciej (39 s vs 49 s) i jest bezpośrednio interpretowalne jako błąd rekonstrukcji.
6. **Brak `Dropout` w autoenkoderze:**
   * Samo wąskie gardło (`784 -> 32`) jest już bardzo silną regularyzacją strukturalną – strata treningowa i walidacyjna idą praktycznie równo (`0.0060` vs `0.0062`), brak istotnego przeuczenia.
7. **Pomocniczy autoenkoder 2D (`latent_dim = 2`):**
   * Przestrzeni 32D nie da się bezpośrednio narysować, więc dodatkowo wytrenowano autoenkoder ściskający obraz do zaledwie 2 liczb `(z1, z2)` (kompresja **392×**).
   * Na wykresie `autoencoder_latent_2d.png` widać wyraźne klastry cyfr (zwłaszcza `0`, `1`, `2`, `7`, `3`), choć sieć **nigdy nie widziała etykiet** – etykiety posłużyły wyłącznie do pokolorowania punktów po treningu.
   * Wykres `autoencoder_reconstructions_2d.png` (`MSE: 0.0373`) stanowi doskonały kontrast dla `latent_dim=32` (`MSE: 0.0060`) – pokazuje cenę zbyt agresywnej kompresji (wyraźne rozmycie cyfr).

---

## 5. Analiza wyników eksperymentów (`5_mnist/mnist_experiment_results.xlsx`)

Wszystkie eksperymenty zostały przeprowadzone metodą *one-factor-at-a-time* (zmiana jednego hiperparametru względem konfiguracji bazowej, z ustalonym `seed=42`) w pliku [experiments.py](file:///home/adrian/stud/introduction-to-ai/5_mnist/experiments.py) i zapisane w [mnist_experiment_results.xlsx](file:///home/adrian/stud/introduction-to-ai/5_mnist/mnist_experiment_results.xlsx).

### 5.1 Eksperymenty klasyfikatora (`Classifier_Experiments`)
Konfiguracja bazowa: `hidden_units=(256, 128)`, `dropout_rate=0.2`, `learning_rate=0.001`, `batch_size=128`, `epochs=15`, `patience=3`.

| Grupa eksperymentu | Wartość | Parametry | Train Acc | Val Acc | Test Acc | Overfit Gap (`Train-Test`) | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Architektura** | `(64,)` | 50 890 | 97.48% | 97.33% | 97.48% | +0.00% | 8.44 |
| | `(128, 64)` | 109 386 | 97.88% | 97.58% | 97.76% | +0.12% | 11.80 |
| | **`(256, 128)`** *(bazowa)* | 235 146 | 98.34% | 97.83% | **98.03%** | +0.31% | 12.87 |
| | `(512, 256)` | 535 818 | 98.98% | 97.92% | 98.18% | +0.80% | 20.40 |
| **Dropout** | `0.0` (brak) | 235 146 | 98.55% | 97.42% | 97.57% | **+0.98%** | 8.96 |
| | **`0.2`** *(bazowa)* | 235 146 | 98.34% | 97.83% | **98.03%** | +0.31% | 12.87 |
| | `0.5` | 235 146 | 96.98% | 97.68% | 97.88% | -0.90% | 18.03 |
| **Learning Rate** | `0.0001` | 235 146 | 97.04% | 97.22% | 97.37% | -0.33% | 19.64 |
| | **`0.001`** *(bazowa)* | 235 146 | 98.34% | 97.83% | **98.03%** | +0.31% | 12.87 |
| | `0.01` | 235 146 | 95.10% | 96.47% | 96.71% | -1.61% | 8.19 |
| **Batch Size** | `32` | 235 146 | 97.46% | 97.63% | 97.87% | -0.41% | 25.07 |
| | **`128`** *(bazowa)* | 235 146 | 98.34% | 97.83% | **98.03%** | +0.31% | 12.87 |
| | `512` | 235 146 | 98.53% | 98.07% | 97.96% | +0.57% | 8.00 |

**Kluczowe wnioski do uzasadnienia wyborów:**
* **Architektura `(256, 128)`** to najlepszy kompromis: wyraźnie przewyższa mniejsze sieci (`+0.55 pp` względem `(64,)`), natomiast powiększenie jej 2.3-krotnie do `(512, 256)` daje zysk zaledwie `+0.15 pp` przy znacznie większej luce przeuczenia (`+0.80%`) i dłuższym czasie treningu (*diminishing returns*).
* **Dropout `0.2`** empirycznie udowadnia sens regularyzacji: bez Dropoutu (`0.0`) sieć przeucza się najbardziej (Train `98.55%`, ale Test spada do `97.57%`, luka `+0.98%`). Dropout `0.2` podnosi wynik testowy o **+0.46 pp** do `98.03%`. Z kolei `0.5` jest zbyt agresywne jak na sieć tej wielkości (spowalnia uczenie i obniża skuteczność).
* **Learning rate `0.001`** (domyślny dla Adama) wypada zdecydowanie najlepiej: `0.0001` uczy się zbyt wolno w 15 epokach (`97.37%`), a `0.01` powoduje przeskakiwanie minimum i spadek dokładności do `96.71%`.
* **Batch size `128`** daje najwyższe Test Accuracy (`98.03%`) i jest 2× szybsze od `32` (przy `512` trening jest jeszcze szybszy, ale rośnie lekko overfitting).

---

### 5.2 Eksperymenty autoenkodera (`Autoencoder_Experiments`)
Konfiguracja bazowa: `hidden_units=(256, 64)`, `latent_dim=32`, `loss="mse"`, `learning_rate=0.001`, `batch_size=128`, `epochs=20`, `patience=3`.

| Grupa eksperymentu | Wartość | Parametry | Kompresja | Test MSE | Test MAE | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bottleneck (`latent_dim`)** | `2` | 435 858 | 392.00× | 0.03758 | 0.08925 | 38.65 |
| | `8` | 436 632 | 98.00× | 0.01685 | 0.04689 | 40.43 |
| | `16` | 437 664 | 49.00× | 0.01038 | 0.03381 | 40.32 |
| | **`32`** *(bazowa)* | 439 728 | **24.50×** | **0.00619** | **0.02484** | 38.95 |
| | `64` | 443 856 | 12.25× | 0.00532 | 0.02297 | 42.79 |
| **Funkcja straty** | **`mse`** *(bazowa)* | 439 728 | 24.50× | **0.00619** | 0.02484 | 38.95 |
| | `binary_crossentropy` | 439 728 | 24.50× | 0.00620 | 0.02461 | 49.32 |
| **Architektura enkodera/dekodera** | `(128,)` | 209 968 | 24.50× | 0.00693 | 0.02665 | 28.82 |
| | **`(256, 64)`** *(bazowa)* | 439 728 | 24.50× | **0.00619** | 0.02484 | 38.95 |
| | `(512, 128)` | 944 176 | 24.50× | 0.00505 | 0.02210 | 54.42 |

**Kluczowe wnioski do uzasadnienia wyborów:**
* **Rozmiar bottlenecku `latent_dim = 32` to wyraźny „łokieć” krzywej** (patrz wykres `autoencoder_latent_dim_comparison.png`):
  * Zwiększanie wymiaru z `2 -> 8 -> 16 -> 32` przynosi ogromny spadek błędu (`0.0376 -> 0.0169 -> 0.0104 -> 0.0062`).
  * Natomiast podwojenie z `32 -> 64` dwukrotnie pogarsza stopień kompresji (`24.5× -> 12.25×`), a błąd spada już tylko symbolicznie (o `0.00087`). Dlatego `32` jest optymalnym punktem równowagi między kompresją a jakością rekonstrukcji.
* **MSE vs Binary Cross-Entropy:** osiągają praktycznie identyczne Test MSE (`0.00619` vs `0.00620`); BCE ma minimalnie niższe MAE (ostrzej wypycha tło do `0` i kreski do `1`), ale uczy się ~25% wolniej.
* **Głębokość `(256, 64)`:** w porównaniu do 1-warstwowego `(128,)` obniża MSE z `0.00693` do `0.00619`; dalsze ponad 2-krotne zwiększenie liczby parametrów do `(512, 128)` (`944k` parametrów) daje już mniejszy relatywny zysk kosztem znacznie dłuższego treningu.

---

## 6. Typowe pytania prowadzącego na obronie (Q&A)

1. **Dlaczego użyto sieci w pełni połączonych (FC), a nie konwolucyjnych (CNN), i co przez to tracimy?**
   * Wymóg zadania zakłada warstwy *fully connected*. Wadą FC dla obrazów jest brak niezmienniczości na przesunięcia (*translation invariance*) i utrata relacji przestrzennych 2D przez spłaszczenie `28×28 -> 784` oraz duża liczba parametrów (każdy piksel ma osobne wagi do każdego neuronu). CNN współdzielą filtry w całym obrazie i na MNIST osiągają >99.2% przy mniejszej liczbie wag, ale na wycentrowanym MNIST nawet FC daje 98.03%.
2. **Czym różni się autoenkoder od PCA (Analizy Głównych Składowych)?**
   * Jeśli w autoenkoderze usuniemy wszystkie nieliniowe funkcje aktywacji (zostawimy same warstwy liniowe) i użyjemy straty MSE, to autoenkoder nauczy się dokładnie tej samej podprzestrzeni liniowej co **PCA**. Dodanie warstw ukrytych z **ReLU** i **Sigmoid** sprawia, że autoenkoder jest **nieliniowym uogólnieniem PCA** – potrafi odwzorować zakrzywione rozmaitości (*manifolds*) w danych.
3. **Co by się stało, gdyby `latent_dim >= 784`?**
   * Sieć bez dodatkowej regularyzacji (np. kary za rzadkość – *sparse AE* lub zaszumiania – *denoising AE*) mogłaby nauczyć się funkcji tożsamościowej (macierzy jednostkowej), osiągając MSE ≈ 0 bez nauczenia się jakiejkolwiek użytecznej reprezentacji cech.
4. **Dlaczego przy `dropout_rate=0.5` dokładność treningowa (`96.98%`) jest niższa niż testowa (`97.88%`)?**
   * Bo `Dropout` działa **tylko podczas treningu** (losowo wyłącza 50% neuronów, utrudniając zadanie sieci), natomiast podczas ewaluacji na zbiorze testowym i walidacyjnym wyłączany jest całkowicie – wtedy cała sieć współpracuje naraz (działa jak uśredniony zespół wielu podsieci).
5. **Jak rozpoznać overfitting i underfitting na wykresach treningu?**
   * **Overfitting (przeuczenie):** `train_loss` nadal spada, a `val_loss` zaczyna rosnąć (rozjeżdżają się krzywe). Zapobiegamy temu przez `Dropout`, `EarlyStopping`, więcej danych lub mniejszą sieć.
   * **Underfitting (niedouczenie):** zarówno `train_loss`, jak i `val_loss` pozostają wysokie – sieć ma zbyt małą pojemność, za krótko się uczy lub ma źle dobrany `learning_rate`.
6. **Czy zwykłym autoenkoderem można generować zupełnie nowe cyfry (jak w VAE/GAN)?**
   * Słabo. Zwykły autoenkoder nie wymusza ciągłego, ustrukturyzowanego rozkładu w przestrzeni ukrytej (między klastrami są „dziury” – co widać na `autoencoder_latent_2d.png`). Losowy punkt z takiej dziury po przejściu przez dekoder da bezsensowny szum. Do generowania nowych próbek służą **VAE (*Variational Autoencoder*)**, które wymuszają, by przestrzeń ukryta miała rozkład bliski normalnemu $\mathcal{N}(0, I)$ (przez dywergencję KL).
7. **Jakie są praktyczne zastosowania autoenkoderów?**
   * Redukcja wymiarowości i wizualizacja danych, **odszumianie obrazów** (*Denoising Autoencoder*: na wejście dajemy $x + \text{szum}$, a jako cel czyste $x$), **wykrywanie anomalii** (wysoki błąd rekonstrukcji oznacza obiekt spoza rozkładu treningowego), wstępne uczenie ekstraktora cech (*pretraining*), gdy mamy dużo danych bez etykiet i mało etykietowanych.
8. **Dlaczego użyto stratyfikowanego podziału i osobnego zbioru walidacyjnego zamiast walidować na zbiorze testowym?**
   * Ponieważ `EarlyStopping` i wybór hiperparametrów podejmują decyzje na podstawie zbioru walidacyjnego. Gdybyśmy użyli do tego zbioru testowego, nastąpiłby **wyciek danych (*data leakage*)** i końcowa metryka na teście byłaby nadmiernie optymistyczna.

---

## 7. Słownik kluczowych pojęć i mechanizmów (intuicja + szczegóły techniczne)

### 7.1 `batch_size`, `epoch` i krok (*step / iteration*)
* **Batch (paczka danych, `batch_size = 128`):** liczba obrazków, które sieć przetwarza **naraz** przed wykonaniem **jednej aktualizacji wag**.
  * Zamiast liczyć błąd po 1 obrazku (**Stochastic GD**, bardzo zaszumiony gradient, wolne na CPU) albo po wszystkich 54 000 naraz (**Full-Batch GD** jak w lab 3, ogromne zużycie RAM i tylko 1 krok na epokę), dzielimy zbiór na paczki po 128 obrazków (**Mini-batch GD**).
* **Step / Iteration (krok):** przetworzenie jednego batcha (forward pass $\rightarrow$ loss $\rightarrow$ backpropagation $\rightarrow$ aktualizacja wag).
  * W naszym MNIST: $54\,000 / 128 = 421.875 \implies \mathbf{422\text{ kroki}}$ w jednej epoce (ostatni batch jest nieco mniejszy).
* **Epoch (epoka):** jedno pełne przejście przez **cały** zbiór treningowy (wszystkie 54 000 obrazków, czyli 422 aktualizacje wag).
* **Wpływ rozmiaru `batch_size`:**
  * **Za mały (np. 16–32):** wolniejszy trening (słabsza wektoryzacja CPU/GPU), bardziej „skaczący” gradient (co czasem działa lekko regularyzująco, ale utrudnia dokładne zbieganie).
  * **Za duży (np. 512–2048):** szybkie epoki, ale mniej aktualizacji wag w epoce i większa skłonność do trafiania w „ostre” minima, które gorzej generalizują (wyższy overfitting).
  * **`128`:** klasyczny złoty środek (potęga dwójki optymalna sprzętowo).

### 7.2 `Dropout` (regularyzacja)
* **Analogia:** zespół robiący projekt, w którym na każdych zajęciach losowo wysyłamy 20% osób na przerwę — nikt nie może przerzucać całej pracy na jednego „eksperta”, każdy musi umieć rozwiązać zadanie samodzielnie; na egzaminie (testowanie) wracają wszyscy.
* **Jak działa w treningu (`Dropout(0.2)`):**
  * W każdym kroku losowo zeruje 20% wyjść neuronów z poprzedniej warstwy.
  * Pozostałe 80% aktywnych wyjść mnoży przez $\frac{1}{1 - 0.2} = 1.25$ (**inverted dropout**), aby wartość oczekiwana sygnału do kolejnej warstwy nie spadła.
  * Zapobiega zjawisku **co-adaptation** (zbytniemu uzależnieniu neuronów od siebie i zapamiętywaniu pojedynczych pikseli ze zbioru treningowego).
* **Jak działa w ewaluacji / predykcji:** jest **całkowicie wyłączony** (działa 100% sieci bez losowania i bez skalowania).
* **Skutek uboczny:** przy dużym Dropoucie (np. `0.5`) dokładność treningowa bywa niższa niż testowa, bo na treningu sieć jest „osłabiana”, a na teście pracuje w pełnym składzie.

### 7.3 `learning_rate` (współczynnik uczenia, $\eta$)
* **Analogia:** schodzenie z góry we mgle do najniższej doliny (minimum funkcji straty). Gradient mówi, w którą stronę jest w dół, a `learning_rate` to **długość pojedynczego kroku**.
* **Za mały (np. `0.0001`):** bardzo małe kroczki — sieć schodzi stabilnie, ale strasznie wolno i często nie zdąży dotrzeć do minimum w zadanej liczbie epok (u nas `97.37%` zamiast `98.03%`).
* **Za duży (np. `0.01`):** za długie kroki — sieć „przeskakuje” przez dolinę na drugie zbocze, oscyluje i nie potrafi osiąść w minimum (u nas spadek do `96.71%`).
* **Optymalny (`0.001`):** domyślna i najlepiej sprawdzona wartość startowa dla optymalizatora Adam.

### 7.4 Optymalizator `Adam` (*Adaptive Moment Estimation*)
* W lab 3 używaliśmy zwykłego SGD: $W \leftarrow W - \eta \cdot g$, gdzie każda waga ma identyczny stały krok $\eta$.
* **Adam** utrzymuje dla **każdej wagi z osobna** dwie wykładnicze średnie kroczące:
  1. **Pierwszy moment ($m_t$ – jak Momentum):** średnia kierunków poprzednich gradientów — daje „rozpęd” w stałym kierunku i tłumi zygzakowanie.
  2. **Drugi moment ($v_t$ – jak RMSProp):** średnia kwadratów gradientów — dzieli krok przez $\sqrt{v_t} + \epsilon$, więc wagi z dużymi/częstymi gradientami dostają mniejszy krok, a wagi z małymi gradientami większy krok.
* Dzięki temu uczy się dużo szybciej niż czysty SGD i jest znacznie mniej wrażliwy na ręczne dobieranie `learning_rate`.

### 7.5 `EarlyStopping` (`monitor`, `patience`, `restore_best_weights`)
* **Problem:** skąd wiedzieć, czy trenować 5, 15 czy 50 epok? Za mało = niedouczenie (*underfitting*), za dużo = przeuczenie (*overfitting*).
* **Jak działa:** po każdej epoce sprawdza metrykę `monitor="val_loss"`.
  * `patience=4`: pozwala na 4 kolejne epoki bez pobicia najlepszego dotychczasowego wyniku (chroni przed przedwczesnym przerwaniem przez chwilowy losowy szum).
  * Jeśli przez 4 epoki brak poprawy $\rightarrow$ przerywa trening.
  * `restore_best_weights=True`: **cofa wagi modelu** do tej epoki, w której `val_loss` było najniższe (a nie zostawia wag z ostatniej, już lekko przeuczonej epoki!).

### 7.6 Zbiory `Train` / `Validation` / `Test` (analogia egzaminacyjna)
* **Train (`54 000`):** zadania z ćwiczeń z odpowiedziami — sieć na nich liczy gradienty i zmienia swoje wagi.
* **Validation (`6 000`):** próbne kolokwium po każdej epoce — sieć **nie zmienia** na nim wag, ale my (i `EarlyStopping`) używamy go, żeby zdecydować kiedy przerwać trening i które hiperparametry (`dropout`, `lr`, `latent_dim`) są najlepsze.
* **Test (`10 000`):** prawdziwy egzamin końcowy — otwierany **tylko raz na samym końcu**, żeby uczciwie zmierzyć, jak model radzi sobie z zupełnie nowymi danymi.

### 7.7 Funkcje aktywacji w projekcie — szybkie porównanie

| Funkcja | Wzór | Zakres wyjścia | Gdzie użyta w `5_mnist/` | Dlaczego akurat ta? |
| :--- | :---: | :---: | :--- | :--- |
| **ReLU** | $\max(0, z)$ | $[0, +\infty)$ | Warstwy ukryte klasyfikatora i autoenkodera | Szybka, wprowadza nieliniowość, nie powoduje zanikającego gradientu dla $z > 0$. |
| **Softmax** | $\frac{e^{z_k}}{\sum_j e^{z_j}}$ | $(0, 1)$, suma $= 1$ | Wyjście klasyfikatora (10 neuronów) | Zamienia logity na rozkład prawdopodobieństwa dla wzajemnie wykluczających się klas `0–9`. |
| **Sigmoid** | $\frac{1}{1 + e^{-z}}$ | $(0, 1)$ | Wyjście dekodera autoenkodera (784 neurony) | Ogranicza jasność odtworzonych pikseli do `[0, 1]`, zgodnie z normalizacją wejścia. |
| **Linear** | $z$ | $(-\infty, +\infty)$ | Bottleneck `latent_space` autoenkodera | Nie ucina ujemnych współrzędnych — pozwala wykorzystać całą przestrzeń ukrytą symetrycznie. |

### 7.8 Funkcje straty i metryki rekonstrukcji
* **SparseCategoricalCrossentropy (klasyfikator):** $-\log(\hat{y}_{\text{poprawna klasa}})$ uśrednione po batchu; karze tym mocniej, im mniejsze prawdopodobieństwo model przypisał prawdziwej cyfrze. Słowo `Sparse` oznacza po prostu, że etykiety podajemy jako liczby `0..9` zamiast wektorów one-hot `[0,0,1,0,...]`.
* **MSE (*Mean Squared Error*, autoenkoder):** średni kwadrat różnicy między oryginalnym a odtworzonym pikselem: $\frac{1}{784}\sum(x_j - \hat{x}_j)^2$. Przez kwadrat mocniej karze duże błędy na pojedynczych pikselach.
* **MAE (*Mean Absolute Error*, dodatkowa metryka):** średnia wartość bezwzględna różnicy $\frac{1}{784}\sum|x_j - \hat{x}_j|$. Łatwo ją zinterpretować bezpośrednio w skali jasności: `MAE = 0.024` oznacza, że średnio piksel różni się od oryginału o zaledwie **2.4%** pełnej skali jasności (ok. 6 jednostek z 255)!
* **Binary Cross-Entropy (BCE, w eksperymentach autoenkodera):** traktuje każdy znormalizowany piksel $x_j \in [0, 1]$ jak prawdopodobieństwo „bycia białym” — często lekko wyostrza kontrast między tłem (`0`) a kreską (`1`).

### 7.9 `Latent Space` / `Bottleneck` (przestrzeń ukryta / wąskie gardło)
* **Analogia:** opisywanie obrazka koledze przez telefon z limitem 5 słów — musisz przekazać samą esencję kształtu, a nie piksel po pikselu.
* **W kodzie (`latent_dim`):** rozmiar środkowej, najwęższej warstwy autoenkodera.
  * `latent_dim = 32` $\rightarrow$ obrazek `784` liczb zamieniany jest na wektor `32` liczb (kompresja `24.5×`), z którego dekoder potrafi bardzo wiernie odtworzyć cyfrę (`MSE = 0.006`).
  * `latent_dim = 2` $\rightarrow$ obrazek zamieniany jest na parę współrzędnych `(x, y)` (kompresja `392×`), co pozwala narysować wszystkie 10 000 obrazków testowych na płaskiej mapie (`autoencoder_latent_2d.png`) i zobaczyć klastry cyfr utworzone bez nadzoru.

### 7.10 Metryki klasyfikacji (`Accuracy`, `Precision`, `Recall`, `F1-Score`)
* **Accuracy (dokładność):** odsetek wszystkich poprawnie zaklasyfikowanych cyfr ($\frac{\text{poprawne}}{\text{wszystkie}}$; u nas `9803 / 10000 = 98.03%`). Dobrze działa na MNIST, bo wszystkie 10 klas jest zbalansowanych (~900–1135 próbek na klasę).
* **Precision (precyzja dla danej cyfry, np. `5`):** spośród wszystkich obrazków, które model nazwał `5`, jaki ułamek to naprawdę `5` ($\frac{TP}{TP + FP}$). Wysoka precyzja = mało fałszywych alarmów.
* **Recall (czułość dla danej cyfry, np. `5`):** spośród wszystkich prawdziwych `5` w zbiorze testowym, jaki ułamek model wykrył ($\frac{TP}{TP + FN}$). Wysoki recall = mało przeoczonych próbek.
* **F1-Score:** średnia harmoniczna Precision i Recall ($\frac{2 \cdot P \cdot R}{P + R}$) — jedna liczba łącząca obie metryki (spada, jeśli którakolwiek z nich jest słaba).
* **Support:** faktyczna liczba próbek danej cyfry w zbiorze testowym.
* **Confusion Matrix (macierz pomyłek):** tabela `10×10`, gdzie wiersze to prawdziwe cyfry, a kolumny to predykcje modelu — na przekątnej stoją trafienia, a poza przekątną dokładnie widać, które pary cyfr model myli najczęściej.


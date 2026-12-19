# Notatki do odpowiedzi: Sieć Konwolucyjna (CNN) dla MNIST (TensorFlow / Keras)

## 1. Cel zadania i struktura projektu

Zadanie ([6_cnn/IAI_6.MD](file:///e:/Repositories/introduction-to-ai/6_cnn/IAI_6.MD)) polega na zbudowaniu i wytrenowaniu w **TensorFlow / Keras** sieci konwolucyjnej (**CNN**, *Convolutional Neural Network*) do klasyfikacji zbioru **MNIST** oraz na umiejętności wyjaśnienia szczegółów implementacji i uzasadnienia podjętych decyzji.

### Podział na moduły w `6_cnn/`
* [data_loader.py](file:///e:/Repositories/introduction-to-ai/6_cnn/data_loader.py) – wczytanie MNIST, normalizacja pikseli `[0, 255] -> [0.0, 1.0]` w `float32`, dodanie wymiaru kanału `(28, 28, 1)` oraz stratyfikowany podział na `train / val / test`.
* [cnn.py](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn.py) – budowa modelu (`build_cnn`), trening z `EarlyStopping` (`train_cnn`) oraz ewaluacja na zbiorze testowym (`evaluate_cnn`).
* [plotter.py](file:///e:/Repositories/introduction-to-ai/6_cnn/plotter.py) – generowanie i zapis 3 wykresów do katalogu `6_cnn/plots/` (krzywe uczenia, macierz pomyłek, przykłady błędnych predykcji).
* [experiments.py](file:///e:/Repositories/introduction-to-ai/6_cnn/experiments.py) – eksperymenty hiperparametrowe OFAT (zmiana jednego parametru naraz, cache'owanie konfiguracji bazowej) i eksport wyników do Excela [cnn_experiment_results.xlsx](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn_experiment_results.xlsx).
* [main.py](file:///e:/Repositories/introduction-to-ai/6_cnn/main.py) – punkt wejścia z obsługą CLI (`--epochs`, `--batch-size`, `--experiments`, `--seed`).

---

## 2. Teoria CNN — kompletne podstawy matematyczne i intuicja

### 2.1 Dlaczego CNN zamiast sieci w pełni połączonej (MLP z Lab 5)?
W Lab 5 spłaszczaliśmy obrazek `28×28` do płaskiego wektora `784` liczb. Przy przetwarzaniu obrazów ma to trzy poważne wady:
1. **Utrata struktury przestrzennej 2D:** piksele sąsiadujące w pionie (np. `(5, 5)` i `(6, 5)`) lądują w płaskim wektorze 28 pozycji od siebie — MLP nie ma wbudowanej wiedzy o sąsiedztwie 2D.
2. **Eksplozja liczby parametrów:** dla dużego obrazu RGB `256×256×3 = 196 608` wejść już jedna warstwa `Dense(256)` miałaby ponad 50 milionów wag.
3. **Brak odporności na przesunięcia:** jeśli MLP nauczyło się wykrywać pionową kreskę w kolumnie 10, to ta sama kreska przesunięta o 3 piksele w prawo trafia w zupełnie inne neurony i sieć musi uczyć się jej od nowa.

**CNN rozwiązuje te problemy** dzięki trzem własnościom architektonicznym (*inductive biases*):
* **Lokalne połączenia (*local receptive field*):** każdy neuron warstwy konwolucyjnej patrzy tylko na małe sąsiedztwo (np. okno `3×3`), wykorzystując silną korelację pobliskich pikseli.
* **Współdzielenie wag (*weight sharing*):** ten sam filtr (jądro, *kernel*) przesuwa się po całym obrazie — ten sam zestaw 9 wag szuka tej samej cechy (np. ukośnej krawędzi) w dowolnym miejscu obrazu. Drastycznie zmniejsza to liczbę wag.
* **Hierarchiczna ekstrakcja cech:**
  * 1. warstwa konwolucyjna wykrywa wzorce niskiego poziomu (krawędzie pionowe, poziome, ukośne, plamki),
  * 2. warstwa składa je w struktury średniego poziomu (łuki, narożniki, rozwidlenia),
  * głębsze warstwy rozpoznają fragmenty i całe kształty cyfr, a głowica `Dense` podejmuje decyzję klasyfikacyjną.

**Ważne rozróżnienie teoretyczne — ekwiwariancja vs niezmienniczość na przesunięcia:**
* Sama warstwa **`Conv2D`** jest **ekwiwariantna na przesunięcia (*translation equivariant*)**: $f(T(x)) = T(f(x))$ — przesunięcie cyfry o 2 piksele w prawo przesuwa jej aktywacje na mapie cech dokładnie o 2 piksele w prawo.
* Warstwa **`MaxPooling2D`** wprowadza **lokalną niezmienniczość (*local translation invariance*)**: $f(T(x)) \approx f(x)$ — jeśli krawędź przesunie się o 1 piksel wewnątrz okienka `2×2`, maksimum w tym okienku pozostaje identyczne. Kilka warstw `Conv + MaxPool` z klasyfikatorem `Dense` (lub `GlobalAveragePooling`) zapewnia globalną odporność na drobne przesunięcia cyfry.

---

### 2.2 Jak działa warstwa konwolucyjna (`Conv2D`)?

Warstwa `Conv2D(filters, kernel_size, strides, padding, activation)` uczy się zestawu małych tensorów wag zwanych **filtrami** lub **jądrami** (*kernels*).

1. **Wzór matematyczny (technicznie: korelacja krzyżowa 2D):**
   Dla wejściowego tensora $I$ o kształcie $(H, W, C_{\text{in}})$ oraz $c_{\text{out}}$-tego filtra $K$ o kształcie $(K_h, K_w, C_{\text{in}})$ z biasem $b_{c_{\text{out}}}$ wartość piksela $(i, j)$ w $c_{\text{out}}$-tej mapie cech przed aktywacją wynosi:
   $$Z(i, j, c_{\text{out}}) = b_{c_{\text{out}}} + \sum_{c=0}^{C_{\text{in}}-1} \sum_{m=0}^{K_h-1} \sum_{n=0}^{K_w-1} I(i \cdot S + m,\; j \cdot S + n,\; c) \cdot K(m, n, c, c_{\text{out}})$$
   a po aktywacji ReLU: $A(i, j, c_{\text{out}}) = \max\!\big(0,\; Z(i, j, c_{\text{out}})\big)$.
   * **Uwaga (korelacja krzyżowa vs matematyczny splot):** w ścisłym splocie matematycznym jądro obraca się o $180^\circ$ ($I(i-m, j-n)$). W bibliotekach deep learningowych (TensorFlow, PyTorch) wykonuje się korelację krzyżową bez obracania, bo wagi $K$ są uczone od zera — sieć po prostu nauczy się potrzebnej orientacji filtra.
   * **Wielokanałowość:** gdy wejście ma $C_{\text{in}} = 32$ mapy cech (po 1. warstwie), to **każdy pojedynczy** filtr w 2. warstwie jest prostopadłościanem `3×3×32` — sumuje naraz po wszystkich 32 kanałach wejściowych i wytwarza **1** mapę cech wyjściowych. Przy `filters=64` mamy 64 takie prostopadłościany, co daje 64 kanały wyjściowe.

2. **Krótki przykład liczbowy (detekcja pionowej krawędzi filtrem `3×3`):**
   Załóżmy fragment obrazu $4\times 4$ (lewa połowa jasna `1`, prawa ciemna `0`) oraz filtr wykrywający pionową krawędź (`bias = 0`):
   $$I = \begin{bmatrix} 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 0 & -1 \\ 1 & 0 & -1 \\ 1 & 0 & -1 \end{bmatrix}$$
   * Dla lewego górnego okna `3×3` (kolumny 1–3): suma iloczynów $= (1+1+1) + (0+0+0) + (0+0+0) = \mathbf{3}$ (silna aktywacja krawędzi!).
   * Dla okna przesuniętego o 1 w prawo (kolumny 2–4): $(1+1+1) + (0+0+0) + (0+0+0) = \mathbf{3}$.
   * Na jednolitym obszarze samych jedynek lub samych zer wynik wynosi **`0`** — filtr reaguje wyłącznie tam, gdzie jest pionowa krawędź! W CNN sieć **sama uczy się** takich wartości wag metodą propagacji wstecznej.

3. **Kluczowe hiperparametry `Conv2D`:**
   * **`kernel_size` (np. `3×3` vs `5×5`):** rozmiar lokalnego okna. W nowoczesnych architekturach (od czasów VGG) preferuje się stos małych filtrów **`3×3`**, ponieważ dwa kolejne `3×3` dają takie samo pole recepcyjne jak jeden `5×5`, ale mają mniej parametrów ($2 \times 9 = 18 < 25$ na kanał) oraz dodatkową nieliniowość ReLU pomiędzy nimi.
   * **`strides` (krok, domyślnie `(1, 1)`):** o ile pikseli przesuwamy filtr. `stride=1` zachowuje pełną rozdzielczość przestrzenną.
   * **`padding` (dopełnienie brzegów zerami):**
     * `"valid"` – brak dopełnienia; filtr mieści się w całości wewnątrz obrazu, więc mapa kurczy się po każdej konwolucji (`28 -> 26` dla `3×3`), a piksele brzegowe uczestniczą w mniejszej liczbie okien.
     * `"same"` *(użyte w naszym kodzie)* – dodaje ramkę zer wokół wejścia (dla `3×3` po 1 pikselu z każdej strony, dla `5×5` po 2), dzięki czemu przy `stride=1` rozmiar przestrzenny pozostaje niezmieniony (`28 -> 28`, `14 -> 14`), a za kontrolowane zmniejszanie wymiarów odpowiada wyłącznie `MaxPooling2D`.

4. **Wzór na rozmiar przestrzenny wyjścia `Conv2D`:**
   $$W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} - K + 2P}{S} \right\rfloor + 1$$
   gdzie $W_{\text{in}}$ – szerokość wejścia, $K$ – rozmiar kernela, $P$ – liczba pikseli paddingu z jednej strony, $S$ – stride.
   * Dla `padding="same"`, $S=1$: $W_{\text{out}} = W_{\text{in}}$.
   * Dla `padding="valid"` ($P=0$), $K=3$, $S=1$, $W_{\text{in}}=28$: $W_{\text{out}} = 28 - 3 + 1 = 26$.

5. **Wzór na liczbę trenowalnych parametrów `Conv2D` (BARDZO CZĘSTE PYTANIE NA OBRONIE!):**
   $$\text{Params}_{\text{Conv2D}} = (K_h \cdot K_w \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}$$
   * $K_h \cdot K_w \cdot C_{\text{in}}$ – wagi jednego filtra, $+1$ – jeden bias na filtr, $\cdot\, C_{\text{out}}$ – liczba filtrów.
   * **Kluczowy fakt:** liczba parametrów `Conv2D` **nie zależy od rozmiaru obrazu** (`28×28` i `512×512` mają identyczną liczbę wag w `Conv2D`!), a jedynie od rozmiaru kernela oraz liczby kanałów wejściowych i wyjściowych.

---

### 2.3 Warstwa pooling (`MaxPooling2D`)

`MaxPooling2D(pool_size=(2, 2))` (domyślnie `strides=(2, 2)`, `padding="valid"`) dzieli każdą mapę cech niezależnie (kanał po kanale) na rozłączne okienka `2×2` i wybiera z każdego **wartość maksymalną**:

$$\begin{bmatrix} \mathbf{4} & 1 & 2 & 0 \\ 2 & 3 & \mathbf{7} & 1 \\ 0 & 1 & 3 & 2 \\ \mathbf{6} & 2 & 1 & \mathbf{5} \end{bmatrix} \xrightarrow{\text{MaxPool } 2\times 2} \begin{bmatrix} 4 & 7 \\ 6 & 5 \end{bmatrix}$$

**Co daje `MaxPooling2D`?**
1. **Redukcja wymiarów przestrzennych o połowę** (`28×28 -> 14×14 -> 7×7`) — 4× mniej elementów po każdym poolingu, czyli mniej obliczeń w głębszych warstwach i drastycznie mniej wag po `Flatten()`.
2. **Szybki wzrost pola recepcyjnego (*receptive field*):** każdy filtr w kolejnej warstwie `Conv2D` „widzi” dwukrotnie szerszy obszar oryginalnego obrazu.
3. **Lokalna niezmienniczość na przesunięcia** i zachowanie najsilniejszych aktywacji krawędzi.
4. **Zero uczonych parametrów (`Param # = 0`):** czysta operacja agregacji bez wag i biasów.
5. **Zachowanie dla wymiarów nieparzystych (ważne przy modelu 3-blokowym!):** ponieważ domyślny `padding="valid"` nie dopisuje zer, to dla mapy `7×7` (po 2. poolingu) trzeci `MaxPooling2D(2×2)` daje $\lfloor 7 / 2 \rfloor = \mathbf{3}$ (`3×3`), odrzucając ostatni skrajny wiersz i kolumnę (na MNIST to i tak niemal zawsze czarne tło marginesu).

**Alternatywy dla `MaxPooling2D`:**
* `AveragePooling2D` – liczy średnią (wygładza silne detekcje krawędzi; w klasyfikacji cyfr `MaxPooling` zwykle sprawdza się lepiej).
* `GlobalAveragePooling2D` – uśrednia całą mapę cech do 1 liczby na kanał (`7×7×64 -> 64`), zastępując `Flatten()` i eliminując niemal wszystkie parametry z głowicy `Dense`.
* Konwolucja z `strides=(2, 2)` – uczy się sposobu zmniejszania mapy zamiast stałego maksimum.

---

### 2.4 Pole recepcyjne (*Receptive Field*) — dlaczego głębsze CNN widzi całą cyfrę?

**Pole recepcyjne** $r_l$ neuronu w warstwie $l$ to rozmiar kwadratu (w pikselach oryginalnego obrazu wejściowego), od którego zależy wartość tego neuronu. Wylicza się je rekurencyjnie (start: $r_0 = 1$, krok efektywny $j_0 = 1$):

$$r_l = r_{l-1} + (k_l - 1) \cdot j_{l-1}, \qquad j_l = j_{l-1} \cdot s_l$$

gdzie $k_l$ to rozmiar okna (`3` dla `Conv2D 3×3`, `2` dla `MaxPool 2×2`), a $s_l$ to krok (`1` dla `Conv2D`, `2` dla `MaxPool`).

| Etap (dla `kernel_size=3×3`) | Krok efektywny $j_l$ | Pole recepcyjne $r_l \times r_l$ | Co widzi pojedynczy neuron na obrazku MNIST `28×28` (sama cyfra zajmuje ok. `20×20`)? |
| :--- | :---: | :---: | :--- |
| Wejście | 1 | `1×1` | pojedynczy piksel |
| `Conv1 (3×3, s=1)` | 1 | `3×3` | mały fragment krawędzi |
| `MaxPool1 (2×2, s=2)` — *koniec `(32,)`* | 2 | **`4×4`** | tylko drobny kawałek kreski (stąd słabsze `98.54%`) |
| `Conv2 (3×3, s=1)` | 2 | `8×8` | narożnik, zakręt, mały łuk |
| `MaxPool2 (2×2, s=2)` — *koniec `(32, 64)`* | 4 | **`10×10`** | ok. 1/4 całej cyfry (cała pętla lub skrzyżowanie) |
| `Conv3 (3×3, s=1)` | 4 | `18×18` | prawie cała cyfra |
| `MaxPool3 (2×2, s=2)` — *koniec `(32, 64, 128)`* | 8 | **`22×22`** | **całą cyfrę naraz!** (stąd najlepsze `99.37%`) |

*(Dla porównania: 2 bloki z większym filtrem `5×5` dają $r = 5 \to 6 \to 14 \to \mathbf{16\times 16}$.)*

---

### 2.5 Propagacja wsteczna (Backpropagation) w `Conv2D` i `MaxPooling2D`

* **Jak przechodzi gradient przez `MaxPooling2D`?**
  Podczas *forward pass* warstwa zapamiętuje indeks (maskę / *switch*) maksymalnego piksela w każdym oknie `2×2`. Podczas *backward pass* cały gradient $\frac{\partial \mathcal{L}}{\partial y}$ spływający z wyjścia trafia **wyłącznie do tego jednego zwycięskiego piksela**, a pozostałe 3 piksele w oknie otrzymują gradient `0`.
* **Jak liczy się gradient wag w `Conv2D`?**
  Ponieważ ta sama waga filtra $K(m, n, c, c_{\text{out}})$ została użyta we wszystkich pozycjach przestrzennych $(i, j)$ obrazu, z reguły łańcuchowej jej gradient jest **sumą gradientów ze wszystkich pozycji okna** (co odpowiada korelacji krzyżowej między wejściem $I$ a mapą gradientu $\frac{\partial \mathcal{L}}{\partial Z}$):
  $$\frac{\partial \mathcal{L}}{\partial K(m, n, c, c_{\text{out}})} = \sum_{i, j} \frac{\partial \mathcal{L}}{\partial Z(i, j, c_{\text{out}})} \cdot I(i \cdot S + m, j \cdot S + n, c)$$
  Z kolei gradient propagowany do poprzedniej warstwy $\frac{\partial \mathcal{L}}{\partial I}$ jest pełnym splotem gradientu $\frac{\partial \mathcal{L}}{\partial Z}$ z obróconym o $180^\circ$ filtrem $K$.
* **Rola `ReLU` i inicjalizacji:** `Conv2D` bez nieliniowej aktywacji jest operacją liniową — `ReLU` ($\max(0, z)$) wprowadza nieliniowość i zapobiega zanikaniu gradientu dla $z > 0$. Domyślna inicjalizacja wag w Keras (`glorot_uniform`) utrzymuje stabilną wariancję aktywacji i gradientów na początku treningu.

---

### 2.6 Głowica klasyfikacyjna, funkcja straty, optymalizator i kontekst architektur

Sieć CNN dzieli się na dwie logiczne części:
1. **Ekstraktor cech (*feature extractor*):** stos bloków `Conv2D + MaxPooling2D`, zamieniający obraz `(28, 28, 1)` w kompaktowy tensor wysokopoziomowych cech `(7, 7, 64)`.
2. **Głowica klasyfikacyjna (*classification head*):**
   * `Flatten()` – zamienia tensor 3D `(7, 7, 64)` w wektor 1D długości `3136` (0 parametrów).
   * `Dense(64, activation="relu")` – łączy wyekstrahowane cechy przestrzenne w globalne reprezentacje klas.
   * `Dropout(0.3)` – podczas treningu losowo zeruje 30% neuronów (pozostałe skaluje przez $\frac{1}{1 - 0.3} \approx 1.43$ – *inverted dropout*), podczas walidacji/testu jest wyłączony. Umieszczony za warstwą `Dense(64)`, ponieważ skupia ona aż **91.2%** wszystkich parametrów modelu i jest głównym źródłem ryzyka przeuczenia.
   * `Dense(10, activation="softmax")` – przekształca 10 logitów w rozkład prawdopodobieństwa $\hat{y}_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ sumujący się do `1.0`.

**Kompilacja i uczenie:**
* **Funkcja straty `sparse_categorical_crossentropy`:** $\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \log(\hat{y}_{i, y_i})$ — entropia krzyżowa przyjmująca etykiety całkowite `0..9` bez konwersji one-hot.
* **Optymalizator `Adam(learning_rate=1e-3)`:** łączy Momentum (wykładniczą średnią gradientów) z RMSProp (adaptacyjne skalowanie kroku dla każdej wagi osobno przez pierwiastek ze średniej kwadratów gradientów + korekcję obciążenia).
* **`EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`:** zatrzymuje trening po 3 epokach bez poprawy `val_loss` i przywraca wagi z najlepszej epoki (`best_epoch`).

**Kontekst historyczny:** nasza architektura jest unowocześnionym odpowiednikiem klasycznej sieci **LeNet-5 (Yann LeCun, 1998)** zaprojektowanej właśnie pod cyfry odręczne — z nowoczesnymi usprawnieniami zaczerpniętymi z ery **VGG / współczesnego DL** (`ReLU` zamiast `tanh`, `MaxPooling` zamiast `AvgPooling`, filtry `3×3` z `padding="same"`, `Dropout` i optymalizator `Adam`).

---

## 3. Szczegółowe omówienie działania kodu (`6_cnn/` — plik po pliku)

### 3.1 Wczytanie i przygotowanie danych ([6_cnn/data_loader.py](file:///e:/Repositories/introduction-to-ai/6_cnn/data_loader.py))

Stałe: `IMAGE_SHAPE = (28, 28, 1)`, `NUM_CLASSES = 10`. Funkcja `load_mnist_data(val_split=0.1, seed=42)` wykonuje 4 kroki:
1. Pobiera MNIST przez `keras.datasets.mnist.load_data()` (`60 000` treningowych + `10 000` testowych obrazów `28×28`, `uint8`).
2. Skaluje jasność pikseli do `[0.0, 1.0]` typu `float32`: `x_train_full.astype("float32") / 255.0` (stabilne gradienty, szybsze obliczenia wektorowe).
3. **Kluczowa różnica względem Lab 5 (`L19–L20`):**
   ```python
   x_train_full = np.expand_dims(x_train_full, axis=-1)
   x_test = np.expand_dims(x_test, axis=-1)
   ```
   Zamiast spłaszczać do `(N, 784)` jak w MLP, **zachowujemy układ 2D** i dodajemy ostatni wymiar kanału (`axis=-1`), otrzymując tensor 4D `(N, 28, 28, 1)` wymagany przez `Conv2D` w konwencji `channels_last` (`(batch, height, width, channels)`). Dla obrazów RGB ostatni wymiar wynosiłby `3`.
4. Wykonuje stratyfikowany podział `train_test_split(..., test_size=0.1, stratify=y_train_full, random_state=seed)`:
   * `x_train`: `(54000, 28, 28, 1)`
   * `x_val`: `(6000, 28, 28, 1)` (równe proporcje wszystkich 10 klas)
   * `x_test`: `(10000, 28, 28, 1)` (nietknięty do końcowej ewaluacji).

---

### 3.2 Definicja, trening i ewaluacja CNN ([6_cnn/cnn.py](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn.py))

1. **`build_cnn(...)` (`L9–L40`):**
   * Używa **`keras.Sequential(name="mnist_cnn")`** — w przeciwieństwie do autoenkodera z Lab 5 (gdzie potrzebowaliśmy Functional API, aby wyciągnąć osobne podmodele `encoder` i `decoder`), klasyfikator CNN ma prosty, liniowy przepływ bez rozgałęzień, więc `Sequential` jest czystsze i bardziej czytelne.
   * Pierwszy element to jawna warstwa wejściowa `keras.Input(shape=input_shape)` (`(28, 28, 1)`).
   * **Dynamiczna pętla bloków konwolucyjnych (`L25–L27`):**
     ```python
     for filters in conv_filters:
         model.add(layers.Conv2D(filters, kernel_size, activation="relu", padding="same"))
         model.add(layers.MaxPooling2D(pool_size=(2, 2)))
     ```
     Dzięki tej pętli jedna funkcja obsługuje dowolną głębokość sieci testowaną w eksperymentach: `(32,)`, `(16, 32)`, `(32, 64)` oraz `(32, 64, 128)`.
   * Następnie dodaje `Flatten()`, `Dense(dense_units=64, activation="relu")`, warunkowo `if dropout_rate > 0.0: Dropout(dropout_rate)` oraz `Dense(10, activation="softmax")`.
   * Kompiluje model z `Adam(learning_rate)`, `sparse_categorical_crossentropy` i `metrics=["accuracy"]`.

   **Dokładny rozkład warstw i parametrów modelu bazowego (`conv_filters=(32, 64)`, `kernel_size=(3, 3)`, `dense_units=64`, `dropout_rate=0.3`):**
   $$\text{Input}(28,28,1) \rightarrow \text{Conv2D}(32) \rightarrow \text{MaxPool}(2\times 2) \rightarrow \text{Conv2D}(64) \rightarrow \text{MaxPool}(2\times 2) \rightarrow \text{Flatten} \rightarrow \text{Dense}(64) \rightarrow \text{Dropout}(0.3) \rightarrow \text{Dense}(10)$$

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

   **Porównanie rozkładu parametrów dla wszystkich 5 architektur z eksperymentów (świetny argument na obronę!):**

   | Wariant | Mapa po ostatnim Pool | Rozmiar `Flatten` | Parametry w `Conv2D` | Parametry w `Dense(64)` | Parametry w `Dense(10)` | **RAZEM** |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | `(32,)`, `k=3×3` | `14×14×32` | `6 272` | 320 (0.08%) | **401 472 (99.76%)** | 650 | **402 442** |
   | `(16, 32)`, `k=3×3` | `7×7×32` | `1 568` | 4 800 (4.53%) | 100 416 (94.85%) | 650 | **105 866** |
   | `(32, 64)`, `k=3×3` *(bazowy)* | `7×7×64` | `3 136` | 18 816 (8.54%) | 200 768 (91.16%) | 650 | **220 234** |
   | `(32, 64, 128)`, `k=3×3` | `3×3×128` | **`1 152`** | 92 672 (55.45%) | **73 792 (44.16%)** | 650 | **167 114** |
   | `(32, 64)`, `k=5×5` | `7×7×64` | `3 136` | 52 096 (20.55%) | 200 768 (79.19%) | 650 | **253 514** |

   > **Dlaczego 3-blokowy model `(32, 64, 128)` ma MNIEJ parametrów niż 1-blokowy `(32,)` i 2-blokowy `(32, 64)`?** Ponieważ każdy kolejny `MaxPooling2D(2×2)` zmniejsza mapę przestrzenną 4-krotnie (`14×14 -> 7×7 -> 3×3`), co redukuje wektor po `Flatten()` z `6272` do `1152` i ponad 5-krotnie kurczy dominującą macierz wag `Dense(64)` (`401k -> 74k`) — przenosząc „pojemność” sieci z warstwy gęstej do znacznie efektywniejszych filtrów konwolucyjnych!

2. **`train_cnn(...)` (`L43–L66`):** konfiguruje `EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)` i trenuje model metodą `model.fit(...)` na `(x_train, y_train)` z walidacją `(x_val, y_val)` (`batch_size=128` $\Rightarrow 422$ aktualizacje wag na epokę).
3. **`evaluate_cnn(...)` (`L69–L85`):** liczy `test_loss` i `test_accuracy` przez `model.evaluate`, generuje rozkłady prawdopodobieństwa przez `model.predict`, zamienia je na etykiety przez `np.argmax(y_probs, axis=1)` i buduje `confusion_matrix` oraz `classification_report(digits=4)`.

---

### 3.3 Punkt wejścia, eksperymenty i wykresy ([main.py](file:///e:/Repositories/introduction-to-ai/6_cnn/main.py), [experiments.py](file:///e:/Repositories/introduction-to-ai/6_cnn/experiments.py), [plotter.py](file:///e:/Repositories/introduction-to-ai/6_cnn/plotter.py))

* **[6_cnn/main.py](file:///e:/Repositories/introduction-to-ai/6_cnn/main.py):**
  * Wycisza logi C++ TensorFlow (`TF_CPP_MIN_LOG_LEVEL = "2"`), parsuje flagi CLI (`--epochs` domyślnie `15`, `--batch-size` domyślnie `128`, `--experiments`, `--seed` domyślnie `42`) i ustawia globalne ziarno `keras.utils.set_random_seed(args.seed)`.
  * **Ważny szczegół implementacyjny (`L62–L64`):**
    ```python
    if args.experiments:
        run_all_experiments(epochs=args.epochs, seed=args.seed)
        return
    ```
    W odróżnieniu od Lab 5, flaga `--experiments` uruchamia **wyłącznie** eksperymenty i kończy działanie (`return`). Ponadto przekazuje `epochs=args.epochs` (domyślnie **`15`**), nadpisując domyślną wartość `epochs=12` w sygnaturze `run_cnn_experiments` — stąd w arkuszu Excela wolniej zbiegające warianty (`lr=1e-4` i `batch_size=512`) wykonały pełne **15** epok!
  * Bez `--experiments` uruchamia `run_cnn_pipeline`: drukuje `model.summary()`, mierzy czas przez `time.perf_counter()`, wypisuje raport per klasa i zapisuje 3 wykresy.

* **[6_cnn/experiments.py](file:///e:/Repositories/introduction-to-ai/6_cnn/experiments.py):**
  * Wykonuje 5 grup eksperymentów **OFAT** względem `CNN_DEFAULTS` (`conv_filters=(32, 64)`, `kernel_size=(3, 3)`, `dropout_rate=0.3`, `learning_rate=1e-3`, `batch_size=128`), z `patience=3`.
  * **Cache `config_key` (`L57, L72–L81`):** konfiguracja bazowa powtarza się we wszystkich 5 grupach, ale trenuje się tylko **1 raz** (w pozostałych 4 grupach metryki pobierane są z `cache`).
  * Przed każdym nowym treningiem resetuje `keras.utils.set_random_seed(seed)`.
  * Wyznacza `best_epoch` po minimalnym `val_loss` (`L102–L104`) i pobiera `train_acc`, `val_acc`, `train_loss` dokładnie dla tej najlepszej epoki (spójnie z `restore_best_weights=True`).
  * Dla `default_key` zapisuje metryki per klasa (`precision_recall_fscore_support`) do drugiego arkusza `CNN_Per_Class` i eksportuje oba sformatowane arkusze do [cnn_experiment_results.xlsx](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn_experiment_results.xlsx).

* **[6_cnn/plotter.py](file:///e:/Repositories/introduction-to-ai/6_cnn/plotter.py):**
  * Używa bezokienkowego backendu `matplotlib.use("Agg")`.
  * Różnica względem Lab 5 w `plot_misclassified_examples` (`L86, L93`): wywołuje `x_test[idx].squeeze()` (usuwa wymiar kanału `(28, 28, 1) -> (28, 28)` wymagany przez `imshow`) oraz zabezpiecza liczbę kolumn przez `max(1, len(wrong_indices))` na wypadek modelu bez błędów.

---

## 4. Interpretacja wyników modelu bazowego i wykresów (`6_cnn/plots/`)

### 4.1 Wyniki ogólne i bezpośrednie porównanie z MLP (Lab 5)

| Model | Liczba parametrów | Test Accuracy | Liczba błędów (na 10 000) | Redukcja błędów vs MLP | Test Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MLP (Lab 5: `256 -> 128`)** | 235 146 | 98.12% | 188 | — | 0.0615 |
| **CNN kompaktowy (`16 -> 32`)** | **105 866** | **99.08%** | **92** | **-51.1%** | 0.0295 |
| **CNN bazowy (Lab 6: `32 -> 64`)** | **220 234** | **99.09%** | **91** | **-51.6%** | **0.0268** |
| **CNN 3-blokowy (`32 -> 64 -> 128`)** | **167 114** | **99.37%** | **63** | **-66.5%** | **0.0205** |

* **Kluczowy wniosek:** nawet najbardziej kompaktowy CNN (`106k` parametrów — ponad 2× mniejszy od MLP!) zmniejsza liczbę błędów **ponad dwukrotnie** (`188 -> 92`), a 3-blokowy CNN (`167k` parametrów) redukuje błędy niemal **trzykrotnie** (`188 -> 63`, `Test Loss` spada trzykrotnie z `0.0615` do `0.0205`). To bezpośredni empiryczny dowód przewagi lokalnych, współdzielonych filtrów 2D nad spłaszczaniem obrazu.

### 4.2 Wyniki per klasa (arkusz `CNN_Per_Class` w Excelu)

| Cyfra | Precision | Recall | F1-Score (CNN) | F1-Score (MLP Lab 5) | Poprawa F1 | Support |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **0.9969** | 0.9918 | **0.9944** | 0.9882 | +0.0062 | 980 |
| **1** | 0.9938 | **0.9965** | **0.9952** | 0.9882 | +0.0070 | 1135 |
| **2** | 0.9903 | 0.9932 | 0.9918 | 0.9850 | +0.0068 | 1032 |
| **3** | 0.9921 | 0.9911 | 0.9916 | 0.9788 | **+0.0128** | 1010 |
| **4** | 0.9879 | 0.9959 | 0.9919 | 0.9811 | +0.0108 | 982 |
| **5** | 0.9899 | 0.9888 | 0.9893 | 0.9781 | +0.0112 | 892 |
| **6** | 0.9937 | 0.9906 | 0.9922 | 0.9832 | +0.0090 | 958 |
| **7** | 0.9893 | 0.9874 | 0.9883 | 0.9780 | +0.0103 | 1028 |
| **8** | 0.9857 | 0.9918 | 0.9887 | 0.9774 | +0.0113 | 974 |
| **9** | 0.9890 | **0.9812** | **0.9851** | 0.9729 | **+0.0122** | 1009 |

* **Każda z 10 klas zanotowała wyraźny skok F1** — największe zyski pojawiły się dokładnie na cyfrach o złożonych kształtach i częstych pomyłkach w MLP (`3`: `+0.0128`, `9`: `+0.0122`, `8`: `+0.0113`, `5`: `+0.0112`, `4`: `+0.0108`, gdzie Recall wzrósł z `97.66%` aż do `99.59%`!).

### 4.3 Szczegółowa interpretacja 3 wykresów (`6_cnn/plots/`)

1. **[cnn_training.png](file:///e:/Repositories/introduction-to-ai/6_cnn/plots/cnn_training.png) (krzywe straty i dokładności):**
   * Sieć uczy się błyskawicznie: `Train Loss` spada z `~0.30` w epoce 1 do `~0.09` już w epoce 2, a `Val Accuracy` przekracza **`98.2%`** po zaledwie 2 epokach!
   * Najniższa strata walidacyjna przypada na **7. epokę** (`best_epoch = 7`, `Val Loss ≈ 0.045`, `Val Acc = 98.80%`). W epokach 8–10 `Train Loss` nadal spada (z `~0.035` do `~0.025`), ale `Val Loss` lekko rośnie (do `~0.055`) — to sygnał wczesnego przeuczenia i `EarlyStopping(patience=3)` kończy trening po 10. epoce, przywracając wagi z epoki 7.
   * **Dlaczego w epokach 1–4 `Val Accuracy > Train Accuracy` (a `Val Loss < Train Loss`)?** Z dwóch powodów: (1) `Dropout(0.3)` wyłącza 30% neuronów `Dense(64)` podczas treningu, a na walidacji działa 100% sieci; (2) metryka treningowa to średnia ze wszystkich 422 batchy w epoce (wliczając jej słabszy początek), a walidacja jest liczona na końcu epoki na już zaktualizowanych wagach.
   * **Dlaczego `Test Accuracy` (`99.09%`, `Test Loss = 0.0268`) jest lekko lepsze niż `Val Accuracy` (`98.80%`, `Val Loss ≈ 0.045`)?** Zbiór walidacyjny ma 6 000 próbek wydzielonych z treningowego, a zbiór testowy 10 000 osobnych próbek (od innych autorów pisma); niewielka różnica ~0.3 pp mieści się w naturalnej wariancji statystycznej, a w stracie cross-entropy wystarczy kilka mocno błędnych (pewnych siebie) predykcji w `val`, aby podnieść średni `Val Loss`.

2. **[cnn_confusion_matrix.png](file:///e:/Repositories/introduction-to-ai/6_cnn/plots/cnn_confusion_matrix.png) (macierz pomyłek `10×10`):**
   * Aż **9 909 / 10 000** trafień na przekątnej; niemal cała macierz poza przekątną to zera i jedynki (maksymalna wartość poza przekątną to zaledwie `8`).
   * **Najłatwiejsze cyfry:** **`1`** (`1131 / 1135`, F1 = `0.9952`) i **`0`** (`972 / 980`, precyzja `0.9969` — tylko 3 fałszywe alarmy!).
   * **Porównanie głównych pomyłek CNN vs MLP:**
     * `4 -> 9` spadło z **13** (MLP) do zaledwie **2** (CNN) — filtry 2D świetnie odróżniają otwarty kąt `4` od zamkniętej pętli `9`!
     * `6 -> 5` spadło z **7** do **1**, `7 -> 1` z **8** do **2**, `5 -> 3` z **9** do **4**.
   * **Pozostałe najczęstsze pomyłki w CNN:** **`9` → `4`** (8 razy), **`7` → `2`** (6 razy), **`3` → `5`** (5 razy), **`9` → `7`** (5 razy), **`5` → `3`** (4 razy). Nic dziwnego, że `9` ma najniższy recall (`0.9812`) — niedomknięta górna pętla `9` lokalnie jest niemal nieodróżnialna od `4`, a brak dolnego zawinięcia od `7`.

3. **[cnn_misclassified.png](file:///e:/Repositories/introduction-to-ai/6_cnn/plots/cnn_misclassified.png) (pierwsze 10 błędów na zbiorze testowym):**
   * Wyświetlone próbki pokazują, że model doszedł blisko **błędu Bayesa** (granicy naturalnej niejednoznaczności pisma odręcznego w MNIST, gdzie nawet ludzie mylą ~0.2–0.5% obrazków):
     * `True: 8 | Pred: 9` (prawy dolny róg) – wygląda jak niemal podręcznikowe `9` z grubą górną pętlą i bez wyraźnego dolnego brzuszka!
     * `True: 9 | Pred: 4` – otwarta u góry pętla przypomina zamknięte `4`.
     * dwa przypadki `True: 3 | Pred: 5` – płaska górna kreska lub skrajnie zniekształcone `3`.
     * `True: 8 | Pred: 2` – niedomknięta u dołu, rozbita cyfra.
     * `True: 1 | Pred: 8` – niezwykle gruba, rozlana kreska, `True: 0 | Pred: 6` – spłaszczone `0` z górnym „guzkiem”, `True: 2 | Pred: 7` – `2` ze słabą podstawą, `True: 4 | Pred: 6` – mocno pochylone `4`.

---

## 5. Interpretacja eksperymentów hiperparametrowych ([6_cnn/cnn_experiment_results.xlsx](file:///e:/Repositories/introduction-to-ai/6_cnn/cnn_experiment_results.xlsx))

Wszystkie eksperymenty wykonano metodą **OFAT** względem konfiguracji bazowej (`conv_filters=(32, 64)`, `kernel_size=(3, 3)`, `dropout_rate=0.3`, `learning_rate=0.001`, `batch_size=128`), z `seed=42`, `patience=3` i limitem `epochs=15` (przekazanym z `main.py --experiments`).

### 5.1 Architektura konwolucyjna (`conv_filters`)

| `conv_filters` | Parametry | Pole recepcyjne | Epoki (Best / Run) | Train Acc | Val Acc | Test Acc | Train Loss | Test Loss | Overfit Gap | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(32,)` | **402 442** | `4×4` | 9 / 12 | 98.57% | 98.45% | 98.54% | 0.0440 | 0.0455 | +0.03% | 34.16 |
| `(16, 32)` | **105 866** | `10×10` | 7 / 10 | 98.59% | 98.58% | 99.08% | 0.0461 | 0.0295 | -0.49% | **22.23** |
| `(32, 64)` *(bazowy)* | 220 234 | `10×10` | 7 / 10 | 98.88% | 98.80% | 99.09% | 0.0347 | 0.0268 | -0.21% | 41.93 |
| **`(32, 64, 128)`** | **167 114** | **`22×22`** | 9 / 12 | **99.38%** | **99.08%** | **99.37%** | **0.0186** | **0.0205** | +0.01% | 65.59 |

**Wnioski:**
* **1 blok `(32,)` wypada najgorzej (`98.54%`) przy NAJWIĘKSZEJ liczbie parametrów (`402k`):** ma pole recepcyjne zaledwie `4×4` (nie potrafi budować hierarchii cech!), a po jednym poolingu mapa `14×14×32 = 6272` wymusza ogromną warstwę `Dense(64)` (`401k` wag).
* **2 bloki (`(16, 32)` i `(32, 64)`)** powiększają pole recepcyjne do `10×10` i dają gwałtowny skok jakości (+0.55 pp, do `99.08–99.09%`) przy znacznie mniejszej liczbie parametrów (`106k` i `220k`). Wariant `(16, 32)` uczy się prawie 2× szybciej (`22.2 s`) i jest świetnym modelem lekkim, podczas gdy `(32, 64)` daje niższy `Test Loss` (`0.0268` vs `0.0295`) i wyższe `Val Acc` (`98.80%` vs `98.58%`).
* **3 bloki (`(32, 64, 128)`)** osiągają najlepszy wynik ze wszystkich eksperymentów (**`99.37%`**, zaledwie 63 błędy, `Test Loss = 0.0205`, niemal zerowy `Overfit Gap = +0.01%`), a mimo większej głębokości mają **mniej parametrów (`167k`)** niż model bazowy (`220k`), ponieważ pole recepcyjne obejmuje całą cyfrę (`22×22`), a 3. pooling redukuje `Flatten` do `3×3×128 = 1152`. Ceną jest najdłuższy czas na CPU (`65.6 s`).

### 5.2 Rozmiar filtra (`kernel_size`)

| `kernel_size` | Parametry | Pole recepcyjne | Epoki (Best / Run) | Train Acc | Val Acc | Test Acc | Train Loss | Test Loss | Overfit Gap | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`(3, 3)`** *(bazowy)* | **220 234** | `10×10` | 7 / 10 | 98.88% | 98.80% | 99.09% | 0.0347 | **0.0268** | -0.21% | **41.93** |
| `(5, 5)` | 253 514 | `16×16` | 5 / 8 | 98.90% | **98.85%** | **99.14%** | 0.0349 | 0.0306 | -0.24% | 49.46 |

**Wnioski:**
* Filtr `5×5` podnosi `Test Acc` o symboliczne `+0.05 pp` (5 obrazków na 10 000), ale jednocześnie **pogarsza `Test Loss`** (`0.0306` vs `0.0268`) — co oznacza, że gdy `5×5` się myli, robi to z większą pewnością siebie (gorzej skalibrowane prawdopodobieństwa Softmax).
* Dodatkowo `5×5` zwiększa liczbę wag w warstwach konwolucyjnych 2.77-krotnie (`18 816 -> 52 096`, tj. `+33 280` parametrów) i wydłuża trening o ~18% (`49.5 s` vs `41.9 s`). `3×3` pozostaje lepszym wyborem bazowym, a jeśli chcemy większego pola recepcyjnego, znacznie lepiej dodać 3. blok `3×3` (`99.37%`, `Test Loss = 0.0205`, mniej parametrów!).

### 5.3 Regularyzacja `Dropout` (`dropout_rate`)

| `dropout_rate` | Epoki (Best / Run) | Train Acc | Val Acc | Test Acc | Train Loss | Test Loss | Overfit Gap (`Train - Test`) | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` (brak) | 5 / 8 | **99.31%** | 98.65% | 98.93% | 0.0229 | 0.0332 | **+0.38%** *(przeuczenie)* | 33.81 |
| **`0.3`** *(bazowy)* | 7 / 10 | 98.88% | **98.80%** | **99.09%** | 0.0347 | **0.0268** | -0.21% | 41.93 |
| `0.5` | 5 / 8 | 97.63% | 98.73% | 98.92% | 0.0806 | 0.0338 | **-1.29%** *(za silny)* | 33.72 |

**Wnioski:**
* **Brak Dropoutu (`0.0`):** sieć najszybciej osiąga wysokie `Train Acc = 99.31%` (`Train Loss = 0.0229`), ale zaczyna przeuczać się już po 5. epoce (`Overfit Gap = +0.38%`), kończąc z gorszym `Test Acc = 98.93%` i wyraźnie wyższą stratą testową (`0.0332`).
* **Zbyt agresywny Dropout (`0.5`):** losowe wyłączanie połowy z zaledwie 64 neuronów w `Dense(64)` za mocno ogranicza przepustowość klasyfikatora (`Train Acc` spada do `97.63%`, `Train Loss = 0.0806`, `Test Loss = 0.0338`).
* **`Dropout(0.3)`:** wyraźne optimum — najlepsze `Val Acc` (`98.80%`), `Test Acc` (`99.09%`) i najniższy `Test Loss` (`0.0268`).

### 5.4 Współczynnik uczenia (`learning_rate` dla Adam)

| `learning_rate` | Epoki (Best / Run) | Train Acc | Val Acc | Test Acc | Train Loss | Test Loss | Overfit Gap | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0001` (`1e-4`) | 15 / 15 | 98.15% | 98.47% | 98.78% | 0.0590 | 0.0367 | -0.63% | 62.56 |
| **`0.001` (`1e-3`)** *(bazowy)* | 7 / 10 | **98.88%** | **98.80%** | **99.09%** | **0.0347** | **0.0268** | -0.21% | 41.93 |
| `0.01` (`1e-2`) | 2 / 5 | 97.36% | 98.07% | 98.30% | 0.0906 | 0.0538 | -0.94% | **21.42** |

**Wnioski:**
* **`1e-4` (za mały):** wolna zbieżność — nie osiąga minimum w limicie 15 epok (`best_epoch = 15`), zajmuje `62.6 s` i zatrzymuje się na `98.78%`.
* **`1e-2` (za duży):** kroki są zbyt duże, wagi przeskakują dobre doliny straty; `val_loss` przestaje się poprawiać już po **2. epoce**, a `Test Acc` spada do najniższego wyniku w całej tabeli (**`98.30%`**, `Test Loss = 0.0538` — ponad 2× wyższa strata niż dla `1e-3`).
* **`1e-3`:** domyślny krok Adama zapewnia najlepszą zbieżność i najniższą stratę.

### 5.5 Rozmiar mini-batcha (`batch_size`)

| `batch_size` | Kroków / epokę | Epoki (Best / Run) | Train Acc | Val Acc | Test Acc | Train Loss | Test Loss | Overfit Gap | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32` | 1 688 | 8 / 11 | **99.29%** | **98.95%** | **99.11%** | **0.0233** | 0.0284 | +0.18% | 74.82 |
| **`128`** *(bazowy)* | 422 | 7 / 10 | 98.88% | 98.80% | 99.09% | 0.0347 | 0.0268 | -0.21% | **41.93** |
| `512` | 106 | 12 / 15 | 98.92% | 98.73% | 99.08% | 0.0320 | **0.0259** | -0.16% | 60.52 |

**Wnioski:**
* Wszystkie trzy wartości dają niemal identyczną dokładność testową (`99.08%–99.11%`), ale znacząco różnią się czasem i stabilnością:
  * **`batch_size=32`:** 4× więcej kroków na epokę i słabsze wykorzystanie wektoryzacji CPU $\Rightarrow$ prawie **2× wolniejszy trening** (`74.8 s` vs `41.9 s`) za zysk zaledwie `+0.02 pp`, a jednocześnie lekko wyższy `Test Loss` (`0.0284`) i dodatni `Overfit Gap` (`+0.18%`).
  * **`batch_size=512`:** tylko 106 aktualizacji na epokę, przez co model potrzebuje aż `15` epok (`best_epoch = 12`) i sumarycznie też trenuje się dłużej (`60.5 s`), choć daje najniższy `Test Loss` (`0.0259`).
  * **`batch_size=128`:** najszybszy całkowity czas (`41.9 s`) przy praktycznie maksymalnej jakości (`99.09%`, `Test Loss = 0.0268`).

---

## 6. Szybka ściągawka — najczęstsze pytania na obronę (Q&A)

1. **Ile parametrów ma pierwsza i druga warstwa `Conv2D` w Twoim modelu? Jak to policzyłeś?**
   * Wzór: $(K_h \cdot K_w \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}$.
   * 1. warstwa (`32` filtry `3×3`, wejście 1 kanał): $(3 \cdot 3 \cdot 1 + 1) \cdot 32 = \mathbf{320}$.
   * 2. warstwa (`64` filtry `3×3`, wejście 32 kanały): $(3 \cdot 3 \cdot 32 + 1) \cdot 64 = \mathbf{18\,496}$.

2. **Dlaczego zwiększając liczbę bloków z `(32,)` na `(32, 64, 128)` spadła całkowita liczba parametrów (z `402k` do `167k`)?**
   * Każdy blok kończy się warstwą `MaxPooling2D(2×2)`, która zmniejsza mapę przestrzenną 4-krotnie (`14×14 -> 7×7 -> 3×3`, bo $\lfloor 7/2 \rfloor = 3$). Wektor po `Flatten()` maleje z `6272` do `1152`, co obcina liczbę wag w warstwie `Dense(64)` z `401 472` do `73 792`.

3. **Czym różni się ekwiwariancja na przesunięcia (*translation equivariance*) od niezmienniczości (*invariance*)?**
   * `Conv2D` jest **ekwiwariantna**: przesunięcie obiektu na obrazku przesuwa jego aktywację w dokładnie to samo nowe miejsce na mapie cech. `MaxPooling2D` (a jeszcze silniej `GlobalAveragePooling2D`) wprowadza **niezmienniczość**: niewielkie przesunięcie obiektu nie zmienia wartości wyjściowej.

4. **Jak rośnie pole recepcyjne (*receptive field*) w Twojej sieci i dlaczego 3 bloki biją 1 i 2 bloki?**
   * Po 1. bloku pojedynczy neuron widzi zaledwie `4×4` pikseli obrazu, po 2. bloku `10×10` (część cyfry), a po 3. bloku aż **`22×22`**, co obejmuje całą odręczną cyfrę w jej `~20×20` ramce na MNIST — stąd skok do **`99.37%`**.

5. **Jak działa propagacja wsteczna (backpropagation) przez `MaxPooling2D` i `Conv2D`?**
   * `MaxPooling2D` przekazuje cały gradient z wyjścia wyłącznie do tego jednego elementu w oknie `2×2`, który był maksimum w *forward pass* (pozostałe 3 dostają `0`). W `Conv2D` każda współdzielona waga filtra otrzymuje **sumę gradientów** ze wszystkich pozycji przestrzennych, w których filtr został przyłożony.

6. **Dlaczego użyłeś `padding="same"` zamiast `"valid"`?**
   * Aby zachować pełny rozmiar mapy cech po konwolucji (`28×28`, `14×14`) i nie tracić informacji z pikseli na brzegach obrazu; za kontrolowane zmniejszanie wymiarów odpowiada wyłącznie `MaxPooling2D`.

7. **Co by się stało, gdyby usunąć funkcję aktywacji `ReLU` z warstw `Conv2D`?**
   * Konwolucja jest operacją liniową — bez nieliniowej aktywacji złożenie wielu warstw konwolucyjnych zredukowałoby się matematycznie do jednej operacji liniowej i sieć nie mogłaby budować nieliniowej hierarchii kształtów.

8. **Dlaczego w `6_cnn` użyłeś `keras.Sequential`, a w autoenkoderze z `5_mnist` Keras Functional API?**
   * Klasyfikator CNN ma ściśle liniowy przepływ warstw bez rozgałęzień i bez potrzeby wyciągania osobnych podmodeli, więc `Sequential` jest prostsze. W autoenkoderze potrzebowaliśmy osobnych obiektów `encoder` i `decoder` współdzielących wagi z pełnym `autoencoder`, co wymaga Functional API.

9. **Dlaczego w CNN liczba filtrów rośnie (`32 -> 64 -> 128`), a rozmiar przestrzenny maleje (`28 -> 14 -> 7 -> 3`)?**
   * Na początku obraz ma dużą rozdzielczość, ale wystarczy mało prostych filtrów (krawędzie w kilku kierunkach). Głębiej rozdzielczość przestrzenna jest mniejsza, ale liczba możliwych złożonych kombinacji cech (łuki, pętle, skrzyżowania) rośnie wykładniczo, więc potrzeba więcej kanałów do ich reprezentacji.

10. **Czy `Dropout` można dawać też po warstwach `Conv2D`?**
    * Można (najlepiej `SpatialDropout2D`, który zeruje całe mapy cech zamiast pojedynczych pikseli, bo sąsiednie piksele są silnie skorelowane), ale w naszym modelu warstwy `Conv2D` mają tylko `8.5%` parametrów i są już silnie regularyzowane przez współdzielenie wag. Największe ryzyko przeuczenia dotyczy `Dense(64)` (`91.2%` parametrów), więc `Dropout(0.3)` właśnie tam działa najskuteczniej.

11. **Jak można by jeszcze poprawić wynik naszego CNN ponad `99.4%`?**
    * Dodać **Data Augmentation** (lekkie losowe obroty ±10°, przesunięcia, lekkie skalowanie), **`BatchNormalization`** po `Conv2D` (stabilizacja rozkładu aktywacji i szybsza zbieżność), zastąpić `Flatten() -> Dense(64)` przez **`GlobalAveragePooling2D`**, dodać harmonogram kroku uczenia (`ReduceLROnPlateau` / `CosineDecay`) albo użyć zespołu (*ensemble*) kilku modeli CNN.

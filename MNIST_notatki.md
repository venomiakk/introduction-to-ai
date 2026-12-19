# Notatki do odpowiedzi: Klasyfikator i Autoenkoder MNIST (TensorFlow / Keras)

## 1. Cel zadania i struktura projektu

Zadanie ([5_mnist/IAI_5.MD](file:///e:/Repositories/introduction-to-ai/5_mnist/IAI_5.MD)) polega na zbudowaniu i wytrenowaniu w **TensorFlow / Keras** dwóch **niezależnych** sieci neuronowych złożonych wyłącznie z **warstw w pełni połączonych (*fully connected* / `Dense`)** dla zbioru **MNIST** oraz na umiejętności wyjaśnienia szczegółów implementacji i uzasadnienia podjętych decyzji:
1. **Klasyfikator** (uczenie nadzorowane, *supervised learning*) – rozpoznawanie odręcznych cyfr `0–9`.
2. **Autoenkoder** (uczenie samonadzorowane, *self-supervised / unsupervised learning*) – kompresja obrazu `28×28` do niskowymiarowej przestrzeni ukrytej (*latent space*) i jego rekonstrukcja z powrotem do `28×28`.

### Podział na moduły w `5_mnist/`
* [data.py](file:///e:/Repositories/introduction-to-ai/5_mnist/data.py) – wczytanie MNIST, normalizacja `[0, 255] -> [0.0, 1.0]` w `float32`, spłaszczenie `28×28 -> 784`, stratyfikowany podział `train / val / test`.
* [classifier.py](file:///e:/Repositories/introduction-to-ai/5_mnist/classifier.py) – definicja modelu (`build_classifier`), trening z `EarlyStopping` (`train_classifier`) i ewaluacja z macierzą pomyłek oraz raportem klasyfikacji (`evaluate_classifier`).
* [autoencoder.py](file:///e:/Repositories/introduction-to-ai/5_mnist/autoencoder.py) – definicja enkodera, dekodera i pełnego autoenkodera w Keras Functional API (`build_autoencoder`), trening (`train_autoencoder`) i ewaluacja rekonstrukcji (`evaluate_autoencoder`).
* [plotter.py](file:///e:/Repositories/introduction-to-ai/5_mnist/plotter.py) – generowanie i zapis 8 wykresów do katalogu `5_mnist/plots/` (backend `Agg`, bez okien GUI).
* [experiments.py](file:///e:/Repositories/introduction-to-ai/5_mnist/experiments.py) – seria eksperymentów hiperparametrowych OFAT dla obu modeli (z cache'owaniem konfiguracji bazowej) i eksport wyników do wieloarkuszowego Excela [mnist_experiment_results.xlsx](file:///e:/Repositories/introduction-to-ai/5_mnist/mnist_experiment_results.xlsx).
* [main.py](file:///e:/Repositories/introduction-to-ai/5_mnist/main.py) – punkt wejścia z obsługą flag CLI (`--only`, `--epochs`, `--batch-size`, `--latent-dim`, `--skip-2d`, `--experiments`, `--seed`).

---

## 2. Teoria — Sieci w pełni połączone (MLP) i Autoenkodery

### 2.1 Sieć w pełni połączona (MLP / Feedforward Neural Network)

Sieć w pełni połączona (**MLP**, *Multilayer Perceptron*) składa się z sekwencji warstw gęstych (`Dense`), w których **każdy neuron warstwy $l$ jest połączony z każdym neuronem warstwy $l-1$**.

Dla wektora wejściowego $a^{(l-1)} \in \mathbb{R}^{n_{l-1}}$ pojedyncza warstwa `Dense` wykonuje przekształcenie afiniczne (mnożenie przez macierz wag + dodanie wektora biasów), a następnie nakłada nieliniową funkcję aktywacji $\sigma$:

$$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \sigma\!\left(z^{(l)}\right)$$

gdzie:
* $W^{(l)} \in \mathbb{R}^{n_l \times n_{l-1}}$ – macierz uczonych wag,
* $b^{(l)} \in \mathbb{R}^{n_l}$ – wektor uczonych wyrazów wolnych (*bias*), pozwalający przesuwać próg aktywacji każdego neuronu niezależnie od zera,
* $z^{(l)}$ – wektor pobudzeń przed aktywacją (w warstwie wyjściowej klasyfikatora nazywany **logitami**),
* $a^{(l)}$ – wektor aktywacji przekazywany do kolejnej warstwy (dla wejścia $a^{(0)} = x$).

**Liczba trenowalnych parametrów pojedynczej warstwy `Dense`:**
$$\text{Params}_{\text{Dense}} = n_{\text{in}} \cdot n_{\text{out}} + n_{\text{out}}$$

**Dlaczego potrzebujemy nieliniowości i kilku warstw ukrytych?**
* **Bez funkcji aktywacji** (tj. przy $\sigma(z) = z$) złożenie dowolnej liczby warstw liniowych redukuje się algebraicznie do **jednej** transformacji liniowej: $W^{(2)}(W^{(1)}x + b^{(1)}) + b^{(2)} = W'x + b'$. Taki model nie nauczy się nieliniowych granic decyzyjnych.
* **Twierdzenie o uniwersalnej aproksymacji (*Universal Approximation Theorem*):** sieć z choćby jedną dostatecznie szeroką warstwą ukrytą i nieliniową aktywacją potrafi przybliżyć dowolną funkcję ciągłą na zbiorze zwartym. W praktyce jednak **architektura wielowarstwowa** (np. `256 -> 128`) wymaga wykładniczo mniej neuronów niż pojedyncza szeroka warstwa, bo buduje **hierarchię cech** (pierwsza warstwa wykrywa proste wzorce pikseli, druga łączy je w większe fragmenty cyfr).

**Ograniczenia MLP w zadaniach wizyjnych (dlaczego do obrazów zwykle stosuje się CNN):**
1. **Utrata topologii 2D:** spłaszczenie `28×28 -> 784` niszczy informację o sąsiedztwie pionowym pikseli (piksele `(5, 5)` i `(6, 5)` leżą obok siebie na obrazku, ale w wektorze dzieli je 28 pozycji).
2. **Brak niezmienniczości na przesunięcia (*translation invariance*):** jeśli cyfra zostanie przesunięta o kilka pikseli w bok, aktywuje zupełnie inne wejścia i wagi.
3. **Szybki wzrost liczby parametrów:** przy dużych obrazach (np. `256×256×3`) pierwsza warstwa `Dense` miałaby dziesiątki milionów wag. Na wycentrowanym i niewielkim MNIST `28×28` MLP mimo to radzi sobie bardzo dobrze (~98.1%).

---

### 2.2 Funkcje aktywacji, ich pochodne i inicjalizacja wag

| Funkcja | Wzór | Pochodna $\sigma'(z)$ | Zakres wyjścia | Gdzie użyta w `5_mnist/` | Dlaczego akurat ta? |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **ReLU** | $\max(0, z)$ | $1$ dla $z > 0$, $0$ dla $z < 0$ | $[0, +\infty)$ | Warstwy ukryte klasyfikatora i autoenkodera | Bardzo szybka, wprowadza nieliniowość, nie nasyca się dla $z > 0$ (brak zanikającego gradientu po stronie dodatniej). |
| **Softmax** | $\frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$ | (z CE daje $\hat{y}_k - y_k$) | $(0, 1)$, $\sum_k \hat{y}_k = 1$ | Wyjście klasyfikatora (10 neuronów) | Zamienia 10 logitów na rozkład prawdopodobieństwa po 10 wzajemnie wykluczających się klasach. |
| **Sigmoid** | $\frac{1}{1 + e^{-z}}$ | $\sigma(z)(1 - \sigma(z))$ | $(0, 1)$ | Wyjście dekodera autoenkodera (784 neurony) | Naturalnie ogranicza jasność zrekonstruowanych pikseli do `[0, 1]`, zgodnie z normalizacją wejścia. |
| **Linear** | $z$ | $1$ | $(-\infty, +\infty)$ | Bottleneck `latent_space` autoenkodera | Nie ucina ujemnych współrzędnych – pozwala symetrycznie wykorzystać całą przestrzeń $\mathbb{R}^d$. |

**Dwa ważne zjawiska teoretyczne:**
* **Zanikający gradient (*Vanishing Gradient*):** dla `Sigmoid` maksymalna wartość pochodnej to $\sigma'(0) = 0.25$, a dla dużych $|z|$ pochodna dąży do `0`. W głębszych sieciach mnożenie wielu liczb $\le 0.25$ w regule łańcuchowej sprawia, że gradient w początkowych warstwach zanika. `ReLU` rozwiązuje ten problem, bo dla $z > 0$ pochodna wynosi dokładnie `1`.
* **Umierające ReLU (*Dying ReLU*):** jeśli neuron z `ReLU` wejdzie dla wszystkich próbek w obszar $z < 0$, jego wyjście i pochodna wynoszą `0`, więc wagi mogą przestać się aktualizować. Ryzyko ogranicza rozsądny `learning_rate` (np. `1e-3`) oraz dobra inicjalizacja wag.
* **Inicjalizacja wag w Keras:** `layers.Dense` domyślnie używa **`glorot_uniform` (Xavier uniform)**, losującej wagi z przedziału $\left[-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}},\; +\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right]$, oraz zeruje biasy (`zeros`). Celem jest utrzymanie zbliżonej wariancji sygnału i gradientów między warstwami na starcie treningu (alternatywą dedykowaną specjalnie dla ReLU jest inicjalizacja **He / Kaiming**).

---

### 2.3 Funkcje straty i metryki oceny

1. **Entropia krzyżowa dla klasyfikacji wieloklasowej (`sparse_categorical_crossentropy`):**
   Dla pojedynczej próbki $i$ o prawdziwej etykiecie $y_i \in \{0, \dots, 9\}$ i wektorze prawdopodobieństw z Softmax $\hat{y}_i$:
   $$\mathcal{L}_{\text{CE}} = -\frac{1}{N} \sum_{i=1}^{N} \log\!\left(\hat{y}_{i,\, y_i}\right)$$
   * **Intuicja:** jeśli model przypisuje prawdziwej klasie $\hat{y}_{i, y_i} = 0.99$, strata wynosi $-\log(0.99) \approx 0.01$; jeśli $\hat{y}_{i, y_i} = 0.01$ (pewny siebie błąd!), strata gwałtownie rośnie do $-\log(0.01) \approx 4.61$.
   * **Gradient względem logitów $z$:** złożenie Softmax + Cross-Entropy daje niezwykle czysty i stabilny gradient $\frac{\partial \mathcal{L}}{\partial z_k} = \hat{y}_k - \mathbb{1}[k = y_i]$.
   * **`sparse_categorical_crossentropy` vs `categorical_crossentropy`:** matematycznie są **identyczne**. Wariant `sparse` przyjmuje etykiety jako liczby całkowite `0..9` (bez tworzenia macierzy one-hot `(54000, 10)`), co oszczędza pamięć i upraszcza kod.

2. **Błąd średniokwadratowy (`MSE`) – domyślna strata autoenkodera:**
   $$\mathcal{L}_{\text{MSE}}(x, \hat{x}) = \frac{1}{784} \sum_{j=1}^{784} (x_j - \hat{x}_j)^2$$
   * Odpowiada estymacji największej wiarygodności (*MLE*) przy założeniu gaussowskiego szumu pikseli. Przez podnoszenie do kwadratu silnie karze pojedyncze duże rozbieżności jasności.

3. **Średni błąd bezwzględny (`MAE`) – metryka pomocnicza autoenkodera:**
   $$\text{MAE}(x, \hat{x}) = \frac{1}{784} \sum_{j=1}^{784} |x_j - \hat{x}_j|$$
   * Ma bezpośrednią interpretację w skali jasności piksela: `MAE = 0.02479` oznacza, że przeciętny piksel różni się od oryginału o **2.48%** pełnej skali jasności (zaledwie ~6.3 jednostki z 255).

4. **Binarna entropia krzyżowa (`binary_crossentropy`, BCE) – testowana w eksperymentach autoenkodera:**
   $$\mathcal{L}_{\text{BCE}}(x, \hat{x}) = -\frac{1}{784} \sum_{j=1}^{784} \Big[x_j \log(\hat{x}_j) + (1 - x_j)\log(1 - \hat{x}_j)\Big]$$
   * Traktuje jasność każdego piksela $x_j \in [0, 1]$ jak parametr rozkładu Bernoulliego (prawdopodobieństwo, że piksel jest „biały”).
   * **Ważna własność gradientu:** złożenie `Sigmoid + BCE` ma gradient $\frac{\partial \mathcal{L}}{\partial z_j} \propto (\hat{x}_j - x_j)$, natomiast `Sigmoid + MSE` zawiera dodatkowy czynnik pochodnej sigmoidy $\hat{x}_j(1 - \hat{x}_j)$, który przy wartościach bliskich `0` lub `1` jest mały i może delikatnie spowalniać korygowanie nasyconych pikseli tła/kreski. Stąd w eksperymentach BCE osiąga minimalnie ostrzejsze rekonstrukcje (nieco niższe `Test MSE` i `Test MAE`).

---

### 2.4 Uczenie sieci: Backpropagation, Mini-Batch GD i Optymalizator Adam

Każdy pojedynczy krok uczenia (*step / iteration*) na mini-batchu $B$ próbek przebiega w 4 fazach:
1. **Forward pass:** przejście batcha $X_B$ przez warstwy sieci aż do predykcji $\hat{Y}_B$.
2. **Obliczenie straty:** wyznaczenie skalarnej wartości $\mathcal{L}(Y_B, \hat{Y}_B)$.
3. **Backward pass (*Backpropagation*):** automatyczne różniczkowanie w TensorFlow oblicza gradienty $\nabla_W \mathcal{L}, \nabla_b \mathcal{L}$ względem wszystkich wag za pomocą **reguły łańcuchowej (*chain rule*)**, propagując błąd od wyjścia ku wejściu:
   $$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \frac{\partial \mathcal{L}}{\partial z^{(l)}} \cdot \left(a^{(l-1)}\right)^T, \qquad \frac{\partial \mathcal{L}}{\partial b^{(l)}} = \frac{\partial \mathcal{L}}{\partial z^{(l)}}$$
4. **Aktualizacja wag przez optymalizator `Adam` (*Adaptive Moment Estimation*):**
   Zamiast stałego kroku jak w czystym SGD ($\theta_{t} = \theta_{t-1} - \eta g_t$), Adam prowadzi dla **każdej wagi z osobna** dwie wykładnicze średnie kroczące z korekcją obciążenia startowego (*bias correction*):
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad \text{(1. moment — średni kierunek gradientu, jak Momentum)}$$
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad \text{(2. moment — średni kwadrat gradientu, jak RMSProp)}$$
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
   $$\theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
   Domyślne parametry w Keras: $\eta = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-7}$.
   * Wagi o dużych/niestabilnych gradientach otrzymują mniejszy efektywny krok, a wagi o rzadkich/małych gradientach – większy krok. Dzięki temu Adam zbiega znacznie szybciej i stabilniej niż zwykłe SGD.

**Batch, Step, Epoch w naszym zbiorze (`N_train = 54 000`, `batch_size = 128`):**
* **Mini-batch:** paczka 128 obrazków przetwarzana równolegle (kompromis między szybką wektoryzacją a lekkim szumem gradientu, który pomaga uciekać z płytkich minimów lokalnych).
* **Step / Iteration:** 1 aktualizacja wag po 1 batchu. W jednej epoce mamy $\lceil 54\,000 / 128 \rceil = \mathbf{422\text{ kroki}}$ (ostatni batch ma 112 próbek).
* **Epoch:** 1 pełne przejście przez cały zbiór treningowy (422 kroki).

---

### 2.5 Generalizacja, przeuczenie i regularyzacja

* **Kompromis obciążenie–wariancja (*Bias–Variance Tradeoff*):**
  * **Underfitting (niedouczenie / wysokie obciążenie):** model jest za prosty, za silnie zregularyzowany albo trenowany zbyt krótko/zbyt małym `lr` — zarówno `train_loss`, jak i `val_loss` są wysokie.
  * **Overfitting (przeuczenie / wysoka wariancja):** model zapamiętuje szum i specyficzne detale próbek treningowych zamiast ogólnych wzorców — `train_loss` dalej spada, ale `val_loss` zaczyna rosnąć.
* **Regularyzacja `Dropout(p)`:**
  * Podczas **treningu** w każdym kroku losowo zeruje ułamek $p$ aktywacji z poprzedniej warstwy (np. $p = 0.2 \Rightarrow 20\%$), a pozostałe skaluje przez $\frac{1}{1 - p}$ (tzw. **inverted dropout**), aby wartość oczekiwana sygnału do kolejnej warstwy pozostała niezmieniona.
  * Zapobiega zjawisku **co-adaptation** (zbytniemu poleganiu neuronów na konkretnych kombinacjach innych neuronów) i działa jak przybliżony zespół (*ensemble*) wielu różnych podsieci dzielących wagi.
  * Podczas **walidacji i testu** Dropout jest **wyłączany** (aktywne jest 100% sieci).
* **`EarlyStopping(monitor="val_loss", patience=k, restore_best_weights=True)`:**
  * Automatycznie przerywa trening, gdy `val_loss` nie poprawia najlepszego wyniku przez `k` kolejnych epok, i **przywraca wagi z najlepszej epoki** (`best_epoch`), a nie z ostatniej (już lekko przeuczonej).
* **Podział `Train / Validation / Test` i brak *data leakage*:**
  * `Train` (54 000) – aktualizacja wag (liczenie gradientów).
  * `Validation` (6 000) – monitorowanie `EarlyStopping` i wybór hiperparametrów (sieć nie aktualizuje na nim wag, ale my podejmujemy na jego podstawie decyzje projektowe).
  * `Test` (10 000) – zamknięty „egzamin końcowy” uruchamiany wyłącznie do końcowej, bezstronnej oceny generalizacji.

---

### 2.6 Teoria Autoenkoderów

**Definicja formalna:** Autoenkoder to sieć neuronowa uczona **samonadzorowanie** (etykietą celu jest samo wejście $x$), której zadaniem jest nauczenie się dwóch przekształceń:
1. **Enkoder:** $z = f_\theta(x)$, mapujący wejście $x \in \mathbb{R}^D$ (u nas $D = 784$) do kodu ukrytego (*latent code / representation*) $z \in \mathbb{R}^d$ (u nas $d = 32$ lub $d = 2$).
2. **Dekoder:** $\hat{x} = g_\phi(z)$, rekonstruujący wejście $\hat{x} \in \mathbb{R}^D$ wyłącznie na podstawie $z$.

Cel optymalizacji to minimalizacja błędu rekonstrukcji na zbiorze treningowym:
$$\min_{\theta,\, \phi} \; \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}\!\Big(x^{(i)},\; g_\phi\!\big(f_\theta(x^{(i)})\big)\Big)$$

**Hipoteza rozmaitości (*Manifold Hypothesis*):**
Choć obrazy MNIST mają 784 piksele, losowy punkt w $[0, 1]^{784}$ jest niemal zawsze białym szumem. Prawdziwe cyfry zajmują jedynie bardzo niewielką, gładką, zakrzywioną podprzestrzeń (rozmaitość, *manifold*) o znacznie niższej wymiarowości wewnętrznej (kilkanaście–kilkadziesiąt stopni swobody: typ cyfry, pochylenie, grubość linii, szerokość pętli). Autoenkoder uczy się współrzędnych właśnie na tej rozmaitości!

**Związek autoenkodera z PCA (Analizą Głównych Składowych):**
* Jeśli w autoenkoderze usuniemy wszystkie nieliniowości (zostawimy wyłącznie warstwy liniowe) i użyjemy straty `MSE`, to optymalny enkoder i dekoder rozpinają **dokładnie tę samą $d$-wymiarową podprzestrzeń liniową co pierwsze $d$ składowych głównych PCA** (choć wektory bazowe nie muszą być ortogonalne ani posortowane malejąco według wariancji).
* Dodanie warstw ukrytych z `ReLU` oraz `Sigmoid` na wyjściu czyni autoenkoder **nieliniowym uogólnieniem PCA** — potrafi odwzorować zakrzywione rozmaitości w danych, osiągając znacznie mniejszy błąd rekonstrukcji przy tym samym wymiarze $d$.

**Taksonomia autoenkoderów (często pytane na obronie):**
1. **Undercomplete Autoencoder (nasz model):** wymiar wąskiego gardła $d \ll D$ (u nas `32 << 784`). Sama redukcja wymiaru wymusza kompresję najważniejszej struktury danych i uniemożliwia trywialne skopiowanie wejścia 1:1.
2. **Overcomplete Autoencoder ($d \ge D$):** bez dodatkowej regularyzacji nauczyłby się trywialnej funkcji tożsamościowej $\hat{x} = x$ (MSE = 0, zerowa wartość poznawcza). Wymaga więc jawnej regularyzacji:
   * **Sparse AE:** dodaje karę (np. $L_1$ lub dywergencję KL) wymuszającą, aby w danym momencie aktywna była tylko niewielka część neuronów ukrytych.
   * **Denoising AE (DAE):** na wejście podaje zaszumiony obraz $\tilde{x} = x + \varepsilon$, a jako cel czysty obraz $x$ — sieć uczy się rzutować zaszumione punkty z powrotem na rozmaitość danych.
   * **Contractive AE (CAE):** dodaje karę za normę macierzy Jacobiego enkodera $\|\nabla_x f_\theta(x)\|_F^2$, wymuszając lokalną odporność reprezentacji na drobne zaburzenia wejścia.
3. **Variational Autoencoder (VAE):** model generatywny — enkoder nie zwraca jednego punktu $z$, lecz parametry rozkładu $(\mu(x), \log\sigma^2(x))$, z którego próbkujemy $z = \mu + \sigma \odot \varepsilon$ (*reparameterization trick*). Funkcja straty łączy błąd rekonstrukcji z dywergencją KL ($D_{\text{KL}}(\mathcal{N}(\mu, \sigma^2) \,\|\, \mathcal{N}(0, I))$), dzięki czemu przestrzeń ukryta jest ciągła i bez „dziur” — można z niej losować nowe, realistyczne cyfry.
4. **Convolutional Autoencoder (ConvAE):** zastępuje warstwy `Dense` warstwami `Conv2D` + `MaxPooling2D` w enkoderze oraz `Conv2DTranspose` / `UpSampling2D` w dekoderze — lepiej zachowuje lokalną strukturę przestrzenną 2D.

---

## 3. Szczegółowe omówienie działania kodu (`5_mnist/` — plik po pliku)

### 3.1 Przygotowanie danych ([5_mnist/data.py](file:///e:/Repositories/introduction-to-ai/5_mnist/data.py))

Plik definiuje stałe `IMAGE_SHAPE = (28, 28)`, `INPUT_DIM = 784`, `NUM_CLASSES = 10` oraz funkcję `load_mnist_data(val_split=0.1, seed=42)`:

1. **Pobranie zbioru:** `keras.datasets.mnist.load_data()` zwraca `(x_train_full, y_train_full)` o kształcie `(60000, 28, 28)` i `(60000,)` (typ `uint8`, piksele `0..255`) oraz `(x_test, y_test)` o kształcie `(10000, 28, 28)` i `(10000,)`.
2. **Normalizacja i konwersja typu (`L18–L19`):**
   ```python
   x_train_full = x_train_full.astype("float32") / 255.0
   x_test = x_test.astype("float32") / 255.0
   ```
   * **Dlaczego `[0, 1]`, a nie standaryzacja Z-score jak w lab 3 (Iris)?** W Iris każda cecha miała inną skalę i jednostkę (długość vs szerokość płatka). W obrazku wszystkie 784 piksele mają identyczną, znaną skalę `[0, 255]`. Co kluczowe, wyjście dekodera autoenkodera używa `sigmoid` o zakresie `(0, 1)` – normalizacja do `[0, 1]` gwarantuje zgodność zakresów wejścia i rekonstrukcji.
   * **Dlaczego `float32`?** Natywny typ wag w TensorFlow (2× mniejsze zużycie RAM i szybsze obliczenia SIMD/wektorowe niż `float64`).
3. **Spłaszczenie do wektorów 1D (`L22–L23`):**
   ```python
   x_train_full = x_train_full.reshape(-1, INPUT_DIM)
   x_test = x_test.reshape(-1, INPUT_DIM)
   ```
   Argument `-1` oznacza automatyczne wyliczenie liczby próbek (`60000` / `10000`) przy zachowaniu długości wektora `784`, wymaganego przez warstwy `Dense`.
4. **Stratyfikowany podział treningowo-walidacyjny (`L26–L32`):**
   `train_test_split(..., test_size=0.1, stratify=y_train_full, random_state=seed)` dzieli 60 000 próbek na **`54 000` (`x_train`)** i **`6 000` (`x_val`)**, zachowując identyczny udział procentowy każdej z 10 cyfr w obu podzbiorach. Zbiór testowy **`10 000` (`x_test`)** pozostaje całkowicie osobny. Funkcja zwraca słownik z kluczami `x_train`, `y_train`, `x_val`, `y_val`, `x_test`, `y_test`.

---

### 3.2 Klasyfikator w pełni połączony ([5_mnist/classifier.py](file:///e:/Repositories/introduction-to-ai/5_mnist/classifier.py))

1. **`build_classifier(...)` (`L9–L36`)** – buduje model przez **Keras Functional API**:
   * Tworzy wejście `inputs = keras.Input(shape=(input_dim,), name="image_flat")`.
   * W pętli `for idx, units in enumerate(hidden_units, start=1):` dodaje pary `Dense(units, activation="relu")` oraz — warunkowo, tylko gdy `dropout_rate > 0.0` — `Dropout(dropout_rate)`. Dzięki parametrowi `hidden_units` ta sama funkcja obsługuje wszystkie warianty w eksperymentach (`(64,)`, `(128, 64)`, `(256, 128)`, `(512, 256)`).
   * Dodaje warstwę wyjściową `Dense(10, activation="softmax", name="class_probs")` i składa model `keras.Model(inputs, outputs)`.
   * Kompiluje model z `Adam(learning_rate=1e-3)`, `loss="sparse_categorical_crossentropy"` i `metrics=["accuracy"]`.

   **Domyślna architektura i dokładny rachunek parametrów (`hidden_units=(256, 128)`):**
   $$\text{Input}(784) \rightarrow \text{Dense}(256, \text{ReLU}) \rightarrow \text{Dropout}(0.2) \rightarrow \text{Dense}(128, \text{ReLU}) \rightarrow \text{Dropout}(0.2) \rightarrow \text{Dense}(10, \text{Softmax})$$

   | Warstwa | Kształt wyjścia | Wzór na parametry | Liczba parametrów | % całości |
   | :--- | :---: | :---: | :---: | :---: |
   | `image_flat` (`Input`) | `(784,)` | — | **0** | 0% |
   | `dense_1` (`256`, `ReLU`) | `(256,)` | $784 \cdot 256 + 256$ | **200 960** | 85.46% |
   | `dropout_1` (`0.2`) | `(256,)` | brak wag | **0** | 0% |
   | `dense_2` (`128`, `ReLU`) | `(128,)` | $256 \cdot 128 + 128$ | **32 896** | 13.99% |
   | `dropout_2` (`0.2`) | `(128,)` | brak wag | **0** | 0% |
   | `class_probs` (`10`, `Softmax`) | `(10,)` | $128 \cdot 10 + 10$ | **1 290** | 0.55% |
   | **RAZEM** | — | — | **235 146** (~919 KB w `float32`) | **100%** |

2. **`train_classifier(...)` (`L39–L61`)**:
   * Tworzy callback `EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)`.
   * Wywołuje `model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=epochs, batch_size=batch_size, callbacks=[early_stopping])`.
   * Zwraca obiekt `History`, którego słownik `history.history` zawiera listy po epokach dla kluczy `"loss"`, `"accuracy"`, `"val_loss"`, `"val_accuracy"`.

3. **`evaluate_classifier(...)` (`L64–L83`)**:
   * `model.evaluate(x_test, y_test)` zwraca skalarną stratę `test_loss` i dokładność `test_accuracy` (przy wyłączonym Dropoucie).
   * `y_probs = model.predict(x_test)` zwraca macierz `(10000, 10)` rozkładów prawdopodobieństwa z Softmax.
   * `y_pred = np.argmax(y_probs, axis=1)` wybiera dla każdego obrazka indeks cyfry o największym prawdopodobieństwie (wektor `(10000,)`).
   * `confusion_matrix(y_test, y_pred)` i `classification_report(y_test, y_pred, digits=4)` ze `scikit-learn` wyliczają macierz pomyłek `10×10` oraz Precision/Recall/F1 per klasa.

---

### 3.3 Autoenkoder w pełni połączony ([5_mnist/autoencoder.py](file:///e:/Repositories/introduction-to-ai/5_mnist/autoencoder.py))

1. **`build_autoencoder(...)` (`L8–L51`)** – zwraca krotkę trzech powiązanych modeli `(autoencoder, encoder, decoder)`:
   * **Enkoder (`L20–L27`):** `Input(784)` → pętla `Dense(units, activation="relu")` po `hidden_units` (`256`, `64`) → warstwa bottlenecku `Dense(latent_dim, activation="linear", name="latent_space")`. Opakowane w osobny obiekt `encoder = keras.Model(encoder_input, latent)`.
   * **Dekoder (`L30–L36`):** `Input(latent_dim)` → pętla po `reversed(hidden_units)` (`64`, `256`) z `ReLU` tworząca dokładne lustrzane odbicie enkodera → warstwa wyjściowa `Dense(784, activation="sigmoid", name="reconstruction")`. Opakowane w `decoder = keras.Model(decoder_input, reconstructed)`.
   * **Złożenie pełnego autoenkodera (`L39–L44`):**
     ```python
     autoencoder_output = decoder(encoder(encoder_input))
     autoencoder = keras.Model(inputs=encoder_input, outputs=autoencoder_output, ...)
     ```
     **Dlaczego Functional API zamiast `Sequential`?** Gdy `encoder` i `decoder` są wywoływane jako podmodele wewnątrz `autoencoder`, **współdzielą dokładnie te same obiekty warstw i tensory wag**. W rezultacie trenowanie `autoencoder` automatycznie aktualizuje wagi w `encoder` i `decoder`, a po treningu możemy osobno kodować obrazy (`encoder.predict(x)`) lub generować rekonstrukcje z dowolnych punktów przestrzeni ukrytej (`decoder.predict(z)`).
   * **Kompilacja (`L46–L50`):** `optimizer=Adam(learning_rate)`, `loss=loss` (domyślnie `"mse"`), `metrics=["mse", "mae"]`. Dodanie jawnych metryk `["mse", "mae"]` jest kluczowe dla eksperymentu z `loss="binary_crossentropy"`, bo pozwala uczciwie porównać jakość rekonstrukcji w tej samej skali MSE i MAE niezależnie od użytej funkcji straty!

   **Domyślna architektura i rachunek parametrów (`hidden_units=(256, 64)`, `latent_dim=32`):**
   $$\underbrace{784 \rightarrow 256\text{ (ReLU)} \rightarrow 64\text{ (ReLU)} \rightarrow 32\text{ (Linear)}}_{\text{Enkoder: } 219\,488\text{ param.}} \;\longrightarrow\; \underbrace{64\text{ (ReLU)} \rightarrow 256\text{ (ReLU)} \rightarrow 784\text{ (Sigmoid)}}_{\text{Dekoder: } 220\,240\text{ param.}}$$

   | Część | Warstwa | Wzór na parametry | Liczba parametrów |
   | :--- | :--- | :---: | :---: |
   | **Enkoder** | `enc_dense_1` (`784 -> 256`) | $784 \cdot 256 + 256$ | 200 960 |
   | | `enc_dense_2` (`256 -> 64`) | $256 \cdot 64 + 64$ | 16 448 |
   | | `latent_space` (`64 -> 32`, `linear`) | $64 \cdot 32 + 32$ | 2 080 |
   | **Dekoder** | `dec_dense_1` (`32 -> 64`) | $32 \cdot 64 + 64$ | 2 112 |
   | | `dec_dense_2` (`64 -> 256`) | $64 \cdot 256 + 256$ | 16 640 |
   | | `reconstruction` (`256 -> 784`, `sigmoid`) | $256 \cdot 784 + 784$ | 201 488 |
   | **RAZEM** | **Kompresja: $784 / 32 = 24.5\times$** | — | **439 728** |

   *(Niewielka różnica `752` parametrów między dekoderem a enkoderem wynika wyłącznie z liczby biasów w warstwach wyjściowych: `784 - 32 = 752`.)*
   **Dlaczego brak `Dropout` w autoenkoderze?** Samo wąskie gardło (`784 -> 32`) jest potężnym regularyzatorem strukturalnym — jak potwierdzają krzywe uczenia i Excel, `Train MSE` oraz `Val MSE` są niemal identyczne (brak przeuczenia).

2. **`train_autoencoder(...)` (`L54–L76`)**:
   Kluczowa linia uczenia samonadzorowanego (`L68–L71`):
   ```python
   autoencoder.fit(
       data["x_train"], data["x_train"],
       validation_data=(data["x_val"], data["x_val"]), ...
   )
   ```
   Ten sam tensor obrazów jest podawany jako **wejście $X$** oraz jako **oczekiwany cel $Y$** — etykiety `y_train` / `y_val` **nie są w ogóle używane**.

3. **`evaluate_autoencoder(...)` (`L79–L94`)**:
   Wywołuje `autoencoder.evaluate(x_test, x_test)` (zwracające `test_loss, test_mse, test_mae`), `autoencoder.predict(x_test)` (zrekonstruowane obrazy `(10000, 784)`) oraz `encoder.predict(x_test)` (wektory ukryte `(10000, latent_dim)`).

---

### 3.4 Punkt wejścia i przepływ wykonania ([5_mnist/main.py](file:///e:/Repositories/introduction-to-ai/5_mnist/main.py))

* **`os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")` (`L5`):** wycisza informacyjne i ostrzegawcze logi backendu C++ TensorFlow przed jego importem.
* **`parse_args()` (`L23–L45`):** obsługuje flagi `--only {all,classifier,autoencoder}`, `--epochs` (domyślnie `25`), `--batch-size` (`128`), `--latent-dim` (`32`), `--skip-2d`, `--experiments` oraz `--seed` (`42`).
* **`keras.utils.set_random_seed(args.seed)` (`L137`):** ustawia jednocześnie ziarno losowości dla Pythona (`random`), NumPy i TensorFlow dla powtarzalności uruchomień.
* **`run_classifier_pipeline(...)` (`L48–L71`):** trenuje domyślny klasyfikator z `epochs=25` i **`patience=4`** (uwaga: w `experiments.py` jest `epochs=15` i `patience=3`, stąd na wykresie `classifier_training.png` widać 12 epok = `best_epoch 8 + 4`, a w Excelu 11 epok = `best_epoch 8 + 3`!), mierzy czas przez `time.perf_counter()`, wypisuje metryki i zapisuje 3 wykresy.
* **`run_autoencoder_pipeline(...)` (`L74–L132`):** trenuje główny autoenkoder (`latent_dim=32`, `epochs=25`, `patience=4`), wylicza stopień kompresji `784 / latent_dim`, zapisuje krzywą straty i rekonstrukcje. Następnie, jeśli nie podano `--skip-2d`:
  * gdy `latent_dim == 2`, od razu rysuje `autoencoder_latent_2d.png`;
  * w przeciwnym razie trenuje **pomocniczy autoenkoder 2D** (`latent_dim=2`, `verbose=0`) i generuje oba wykresy 2D (`autoencoder_latent_2d.png` oraz `autoencoder_reconstructions_2d.png`).
* **Flaga `--experiments` (`L158–L159`):** uruchamia `run_all_experiments(seed=args.seed)` **po** zakończeniu wybranych pipeline'ów (odwrotnie niż w `6_cnn/main.py`, gdzie `--experiments` kończy program po eksperymentach).

---

### 3.5 Eksperymenty i wizualizacje ([5_mnist/experiments.py](file:///e:/Repositories/introduction-to-ai/5_mnist/experiments.py) i [5_mnist/plotter.py](file:///e:/Repositories/introduction-to-ai/5_mnist/plotter.py))

**Jak działa `experiments.py`:**
* Stosuje metodologię **OFAT (*One Factor At a Time*)**: definiuje słowniki `CLASSIFIER_DEFAULTS` i `AUTOENCODER_DEFAULTS`, a dla każdej grupy eksperymentu podmienia dokładnie **jeden** parametr.
* **Mechanizm `cache` (`L65, L80–L81` oraz `L175, L193–L194`):** tworzy klucz `config_key` ze wszystkich hiperparametrów. Ponieważ konfiguracja bazowa powtarza się w każdej grupie (4 razy dla klasyfikatora, 3 razy dla autoenkodera), jest trenowana **tylko raz**, a w kolejnych grupach jej metryki są brane z pamięci podręcznej — oszczędza to czas i gwarantuje pełną spójność liczb między grupami.
* **Reset ziarna przed każdym treningiem (`keras.utils.set_random_seed(seed)`):** każdy wariant startuje z deterministycznego stanu losowego.
* **Odczyt metryk z `best_epoch` (`L101–L104`, `L215–L217`):**
  ```python
  best_epoch = int(min(range(len(history.history["val_loss"])), key=lambda i: history.history["val_loss"][i]))
  ```
  Ponieważ `EarlyStopping(..., restore_best_weights=True)` cofa wagi do epoki o najniższym `val_loss`, również `train_acc`, `val_acc` i `train_loss` (albo `train_mse` / `val_mse`) są raportowane z `best_epoch`, a nie z ostatniej epoki po wyczerpaniu cierpliwości.
* **Zapis metryk per klasa (`L123–L141`):** tylko dla konfiguracji bazowej klasyfikatora oblicza `precision_recall_fscore_support` i zapisuje do osobnego arkusza `Classifier_Per_Class`.
* **Eksport do Excela (`save_results_to_excel`, `_style_sheet`):** tworzy 3 sformatowane arkusze (`Classifier_Experiments`, `Autoencoder_Experiments`, `Classifier_Per_Class`) w `mnist_experiment_results.xlsx`, a dodatkowo po eksperymentach autoenkodera wywołuje `plot_latent_dim_comparison(...)`.

**Jak działa `plotter.py`:**
* Ustawia `matplotlib.use("Agg")` (`L5`) – backend bezokienkowy (*headless*), więc wykresy zapisują się bezpośrednio do PNG bez blokowania terminala oknem GUI.
* `plot_misclassified_examples`: wyszukuje pierwsze `n_samples=10` indeksów, gdzie `y_test != y_pred`, przywraca kształt `(28, 28)` przez `.reshape(IMAGE_SHAPE)` i podpisuje `True: X | Pred: Y`.
* `plot_reconstructions`: wyszukuje **pierwsze wystąpienie każdej cyfry `0..9`** w `y_labels`, wyświetla oryginał w górnym wierszu i rekonstrukcję w dolnym wraz z jej indywidualnym błędem `sample_mse = np.mean((orig - recon) ** 2)`.
* `plot_latent_space_2d`: rysuje wykres punktowy 10 000 próbek testowych `(latent_2d[:, 0], latent_2d[:, 1])`, kolorując punkty mapą `tab10` według `y_labels` (wyłącznie do wizualizacji — etykiety nie brały udziału w treningu).

---

## 4. Interpretacja wyników modelu bazowego i wykresów (`5_mnist/plots/`)

### 4.1 Wyniki domyślnego klasyfikatora (`(256, 128)`, `dropout=0.2`, `lr=1e-3`, `bs=128`)

* **Test Accuracy:** **`98.12%`** (**9 812 / 10 000** poprawnych predykcji, **188 błędów**), **`Test Loss = 0.0615`**.
* **Dynamika uczenia:** `best_epoch = 8` (`Train Acc = 98.51%`, `Val Acc = 97.97%`, `Train Loss = 0.0441`, `Overfit Gap = +0.39%`). W `main.py` (`patience=4`) zatrzymanie po 12 epokach; w `experiments.py` (`patience=3`) po 11 epokach (`10.03 s` na CPU).
* **Wyniki per klasa (arkusz `Classifier_Per_Class` w [mnist_experiment_results.xlsx](file:///e:/Repositories/introduction-to-ai/5_mnist/mnist_experiment_results.xlsx)):**

| Cyfra | Precision | Recall | F1-Score | Support | Poprawne trafienia |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0.9898 | 0.9867 | **0.9882** | 980 | 967 / 980 |
| **1** | 0.9817 | **0.9947** | **0.9882** | 1135 | 1129 / 1135 |
| **2** | 0.9826 | 0.9874 | 0.9850 | 1032 | 1019 / 1032 |
| **3** | 0.9726 | 0.9851 | 0.9788 | 1010 | 995 / 1010 |
| **4** | 0.9856 | 0.9766 | 0.9811 | 982 | 959 / 982 |
| **5** | 0.9819 | 0.9742 | 0.9781 | 892 | 869 / 892 |
| **6** | **0.9905** | 0.9760 | 0.9832 | 958 | 935 / 958 |
| **7** | 0.9823 | **0.9737** | 0.9780 | 1028 | 1001 / 1028 |
| **8** | 0.9774 | 0.9774 | 0.9774 | 974 | 952 / 974 |
| **9** | **0.9686** | 0.9772 | **0.9729** | 1009 | 986 / 1009 |

**Interpretacja metryk per klasa:**
* **Najłatwiejsze cyfry:** **`0`** i **`1`** (ex aequo najwyższe `F1 = 0.9882`; dla `1` aż `99.47%` recallu) — proste, charakterystyczne kształty o niewielkim nakładaniu pikselowym z innymi klasami. Najwyższą precyzję ma **`6`** (`0.9905` — gdy model przewiduje `6`, niemal nigdy się nie myli, zaledwie 9 fałszywych alarmów).
* **Najtrudniejsza cyfra:** **`9`** (najniższe `F1 = 0.9729` i najniższa precyzja `0.9686`) — wiele innych niestarannie napisanych cyfr (`4`, `0`, `3`, `7`) bywa klasyfikowanych jako `9` (32 fałszywe alarmy w kolumnie `9`).
* **Najniższy Recall (najczęściej przeoczane):** **`7`** (`0.9737`, 27 błędów — mylona głównie z `1` i `2`) oraz **`5`** (`0.9742`, 23 błędy — mylona głównie z `3` i `8`).

---

### 4.2 Interpretacja wykresów klasyfikatora

1. **[classifier_training.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/classifier_training.png) (krzywe straty i dokładności):**
   * Gwałtowna poprawa w pierwszych 3 epokach: `Train Loss` spada z `~0.35` do `~0.11`, a `Val Accuracy` rośnie od razu z `~95.6%` do `~97.2%`.
   * **Epoki 1–3 (`Val Loss < Train Loss`, `Val Acc > Train Acc`):** klasyczny efekt dwóch zjawisk: (a) `Dropout(0.2)` osłabia sieć w trakcie treningu, a na walidacji działa 100% neuronów, (b) metryka treningowa jest średnią z całej epoki (wliczając słabsze wagi na jej początku), podczas gdy walidacja jest liczona na końcu epoki po 422 aktualizacjach wag.
   * **Epoki 4–12:** od 4. epoki krzywe się przecinają. `Val Loss` osiąga minimum w **8. epoce** (`~0.075`), a następnie w epokach 9–12 lekko rośnie (`~0.085`) mimo dalszego spadku `Train Loss` (do `~0.03`). To łagodny początek przeuczenia, który `EarlyStopping(patience=4)` przerywa po 12. epoce, przywracając najlepsze wagi z epoki 8.

2. **[classifier_confusion_matrix.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/classifier_confusion_matrix.png) (macierz pomyłek `10×10`):**
   * Na przekątnej znajduje się `9 812` trafień (`98.12%`). Poza przekątną największe skupiska błędów to:
     * **`4` → `9` (13 razy)** oraz odwrotnie **`9` → `4` (7 razy)** – łącznie 20 pomyłek w tej parze! Jeśli górna część `4` jest domknięta lub wąska, pikselowo pokrywa się z górną pętlą `9`.
     * **`5` → `3` (9 razy)** – dolny łuk `5` i `3` zajmuje identyczne piksele; przy słabej górnej poprzeczce MLP nie odróżnia tych klas.
     * **`7` → `1` (8 razy)** i **`7` → `2` (8 razy)** – `7` o krótkiej daszkowej kresce przypomina pochylone `1`, a z dolnym zawinięciem lub przekreśleniem przypomina `2`.
     * **`6` → `5` (7 razy)**, **`5` → `8` (6 razy)**, **`8` → `3` (6 razy)**, **`0` → `9` (5)**, **`3` → `9` (5)**, **`6` → `4` (5)**, **`9` → `1` (5)**, **`9` → `7` (5)**.
   * Ponieważ MLP patrzy na niezależne piksele (bez filtrów lokalnych jak CNN), jest szczególnie podatne na przesunięcia i różnice grubości kresek w parach o podobnym rozkładzie pikseli.

3. **[classifier_misclassified.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/classifier_misclassified.png) (pierwsze 10 błędnych predykcji ze zbioru testowego):**
   * Obrazki wyraźnie pokazują dwa źródła błędów:
     1. **Niejednoznaczne pismo odręczne:** np. `True: 6 | Pred: 5` (bardzo długa pozioma kreska u góry), `True: 2 | Pred: 7` (niemal brak dolnej podstawy `2`), dwa przypadki `True: 5 | Pred: 3` (bardzo wąskie lub grube, zaokrąglone `5`), `True: 4 | Pred: 2` (nietypowe pochylenie i zaokrąglenie `4`).
     2. **Słabość spłaszczania w MLP:** np. `True: 0 | Pred: 9` oraz `True: 6 | Pred: 0` (dwukrotnie) czy `True: 8 | Pred: 0` — to w miarę czytelne dla człowieka cyfry, ale nieco przesunięte, pochylone lub z pogrubioną pętlą; CNN (Lab 6) redukuje takie błędy ponad dwukrotnie.

---

### 4.3 Interpretacja wykresów autoenkodera

1. **[autoencoder_training.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/autoencoder_training.png) (krzywa uczenia dla `latent_dim=32`, 25 epok):**
   * Strata `MSE` spada gwałtownie w pierwszych 5 epokach (z `~0.0415` na train i `~0.022` na val do `~0.0115`), po czym stabilnie i gładko zbiega aż do 25. epoki (`~0.0060`) — `EarlyStopping` nie musiał przerywać przed czasem.
   * **Brak przeuczenia:** krzywe `Train MSE` i `Validation MSE` od 5. epoki niemal całkowicie się pokrywają (różnica `< 0.0002`). Potwierdza to, że sam bottleneck `784 -> 32` działa jak bardzo silna regularyzacja.
   * **Dlaczego w epoce 1 `Train MSE` (`~0.0415`) jest prawie 2× większe niż `Val MSE` (`~0.022`)?** W 1. epoce pierwsze batche startują z losowych wag (bardzo duże MSE), co zawyża średnią epoki treningowej, natomiast `Val MSE` jest liczone dopiero na końcu epoki, gdy wagi są już wstępnie dopasowane po 422 krokach.

2. **[autoencoder_reconstructions.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/autoencoder_reconstructions.png) (rekonstrukcje `784 -> 32 -> 784`, kompresja `24.5×`):**
   * Wszystkie 10 cyfr jest odtworzonych bardzo wiernie — zachowany jest nie tylko typ cyfry, ale też indywidualny styl pisma (pochylenie `1`, kształt otwartej `4`, szerokość `2`, grubość `0`).
   * **Zróżnicowanie per-cyfrowego MSE widoczne na wykresie:**
     * Najłatwiejsze do skompresowania są proste kształty o małej liczbie aktywnych pikseli: **`Digit 1` (`MSE: 0.0012`)**, **`Digit 7` (`0.0027`)**, **`Digit 4` (`0.0045`)**, **`Digit 0` (`0.0057`)**.
     * Największy błąd mają cyfry złożone topologicznie (pętle, podwójne łuki, skrzyżowania): **`Digit 3` (`0.0117`)**, **`Digit 6` (`0.0114`)**, **`Digit 8` (`0.0113`)**, **`Digit 5` (`0.0088`)** — widać tam minimalne wygładzenie ostrych krawędzi, typowe dla straty `MSE` (która uśrednia niepewne piksele krawędziowe).

3. **[autoencoder_reconstructions_2d.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/autoencoder_reconstructions_2d.png) (rekonstrukcje `784 -> 2 -> 784`, kompresja `392×`):**
   * Drastyczny przykład zbyt silnej kompresji: błąd `MSE` wzrasta **4–10-krotnie** względem `latent_dim=32`.
   * Tylko najprostsze, dobrze odseparowane cyfry pozostają wyraźne: **`Digit 1` (`0.0044`)**, **`Digit 7` (`0.0182`)**, **`Digit 0` (`0.0261`)** i **`Digit 2` (`0.0540`)**.
   * **Utrata tożsamości złożonych cyfr:** **`Digit 5` (`MSE: 0.0973`)** zostaje zrekonstruowana niemal jak **`8`**, a **`Digit 8` (`MSE: 0.0996`)** jak rozmazana **`5`/`3`**; **`Digit 4` (`0.0259`)** przypomina hybrydę `4/9`, a **`Digit 9` (`0.0570`)** ma ucięty dolny ogonek. Wynika to z faktu, że w zaledwie 2 wymiarach obszary różnych cyfr nakładają się na siebie, a dekoder minimalizujący `MSE` w obszarze nakładania produkuje **pikselową średnią** kilku możliwych cyfr.

4. **[autoencoder_latent_2d.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/autoencoder_latent_2d.png) (mapa przestrzeni ukrytej 2D dla 10 000 próbek testowych):**
   * **Zakres osi:** `Latent Dimension 1` $\approx [-30, +55]$, `Latent Dimension 2` $\approx [-20, +95]$ — punkty wypełniają wszystkie 4 ćwiartki układu współrzędnych. To wizualny dowód, dlaczego na warstwie `latent_space` zastosowano aktywację **`linear`** zamiast `ReLU` (ReLU zgniotłoby wszystkie ujemne współrzędne na osie I ćwiartki).
   * **Samorzutne grupowanie bez etykiet:** mimo że autoenkoder nigdy nie widział etykiet klas, rozdzielił wyraźnie cyfry najbardziej odmienne geometrycznie:
     * **`1`** (pomarańczowy, prawy górny klin) – najlepiej odseparowany klaster,
     * **`7`** (szary, górna strefa), **`0`** (niebieski, lewy dół), **`2`** (zielony, prawy dół), **`3`** (czerwony, lewa strona).
   * **Nakładanie się w centrum (`z1 ≈ 0..8, z2 ≈ 0..25`):** **`4` (fioletowy)** i **`9` (cyjan)** niemal całkowicie się przenikają, podobnie **`5` (brązowy)**, **`8` (oliwkowy)**, **`6` (różowy)** i **`3`** — to dokładnie te same pary, które zamieniały się ze sobą w `autoencoder_reconstructions_2d.png` i które najczęściej mylił klasyfikator!
   * **Nieregularny kształt i puste „dziury”:** przestrzeń ma strukturę nieregularnego wachlarza z dużymi pustymi obszarami (np. lewy górny róg czy przerwa między `7` a `1`). Wylosowanie punktu z takiej pustej strefy dałoby bezsensowny artefakt — dlatego do generowania nowych obrazów zamiast zwykłego AE stosuje się **VAE**.

5. **[autoencoder_latent_dim_comparison.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/autoencoder_latent_dim_comparison.png) (krzywa „łokcia” — `Test MSE` vs `latent_dim`):**
   * Pokazuje gwałtowny spadek błędu na odcinku `2 -> 8 -> 16 -> 32` (`0.0376 -> 0.0168 -> 0.0104 -> 0.0062`), a następnie niemal płaski odcinek między `32` a `64` (`0.0062 -> 0.0053`).
   * Wyraźny punkt przegięcia (*elbow*) przypada przy **`latent_dim = 32`**: podwojenie rozmiaru kodu do `64` dwukrotnie pogarsza kompresję (`24.5× -> 12.25×`), przynosząc już bardzo niewielki zysk jakości (`-0.00087` MSE).

---

## 5. Analiza wyników eksperymentów ([5_mnist/mnist_experiment_results.xlsx](file:///e:/Repositories/introduction-to-ai/5_mnist/mnist_experiment_results.xlsx))

Wszystkie eksperymenty zostały przeprowadzone metodą **OFAT** (*One Factor At a Time*) w [experiments.py](file:///e:/Repositories/introduction-to-ai/5_mnist/experiments.py) z ustalonym `seed=42`.

### 5.1 Eksperymenty klasyfikatora (arkusz `Classifier_Experiments`)
Konfiguracja bazowa: `hidden_units=(256, 128)`, `dropout_rate=0.2`, `learning_rate=0.001`, `batch_size=128`, `epochs=15`, `patience=3`.

| Grupa eksperymentu | Wartość | Parametry | Epoki (Best / Run) | Train Acc | Val Acc | Test Acc | Train Loss | Test Loss | Overfit Gap (`Train-Test`) | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Architektura** | `(64,)` | 50 890 | 15 / 15 | 97.46% | 97.35% | 97.41% | 0.0800 | 0.0864 | +0.05% | 7.42 |
| | `(128, 64)` | 109 386 | 9 / 12 | 97.82% | 97.52% | 97.95% | 0.0695 | 0.0723 | -0.13% | 7.48 |
| | **`(256, 128)`** *(bazowa)* | 235 146 | 8 / 11 | 98.51% | 97.97% | **98.12%** | 0.0441 | **0.0615** | +0.39% | 10.03 |
| | `(512, 256)` | 535 818 | 7 / 10 | **98.91%** | **98.03%** | 97.98% | 0.0334 | 0.0697 | **+0.93%** | 11.89 |
| **Dropout** | `0.0` (brak) | 235 146 | 4 / 7 | 98.56% | 97.33% | 97.56% | 0.0490 | 0.0796 | **+1.00%** | 7.03 |
| | **`0.2`** *(bazowa)* | 235 146 | 8 / 11 | 98.51% | **97.97%** | **98.12%** | 0.0441 | **0.0615** | +0.39% | 10.03 |
| | `0.5` | 235 146 | 11 / 14 | 97.02% | 97.58% | 97.74% | 0.0984 | 0.0754 | -0.72% | 12.52 |
| **Learning Rate** | `0.0001` | 235 146 | 15 / 15 | 97.00% | 97.18% | 97.37% | 0.0995 | 0.0860 | -0.37% | 13.36 |
| | **`0.001`** *(bazowa)* | 235 146 | 8 / 11 | 98.51% | **97.97%** | **98.12%** | 0.0441 | **0.0615** | +0.39% | 10.03 |
| | `0.01` | 235 146 | 6 / 9 | 95.58% | 96.67% | 96.85% | 0.1613 | 0.1259 | -1.27% | 8.31 |
| **Batch Size** | `32` | 235 146 | 4 / 7 | 97.58% | 97.67% | 97.74% | 0.0785 | 0.0767 | -0.16% | 15.00 |
| | **`128`** *(bazowa)* | 235 146 | 8 / 11 | 98.51% | 97.97% | **98.12%** | 0.0441 | **0.0615** | +0.39% | 10.03 |
| | `512` | 235 146 | 11 / 14 | 98.52% | **98.00%** | 97.96% | 0.0467 | 0.0616 | +0.56% | **5.66** |

**Kluczowe wnioski i interpretacja:**
* **Architektura `(256, 128)` wygrywa bezkonkurencyjnie:** osiąga najwyższe `Test Acc` (**`98.12%`**) i najniższe `Test Loss` (**`0.0615`**). Jednowarstwowe `(64,)` cierpi na lekkie niedouczenie (nie zbiegło nawet po 15 epokach: `best_epoch = 15`, `97.41%`). Z kolei ponad 2-krotnie większe `(512, 256)` (`535k` parametrów) ma najwyższy wynik treningowy (`98.91%`), ale **zaczyna się przeuczać** (`Overfit Gap = +0.93%`, `best_epoch = 7`), przez co na teście **spada** do `97.98%` i rośnie mu strata (`0.0697`).
* **Dropout `0.2` daje największy skok generalizacji:** bez regularyzacji (`0.0`) model błyskawicznie zapamiętuje zbiór treningowy (`best_epoch = 4`, `Train Acc = 98.56%`, `Overfit Gap = +1.00%`) i osiąga tylko `97.56%` na teście. Dodanie `Dropout(0.2)` pozwala trenować dłużej (`best_epoch = 8`), obniża lukę przeuczenia do `+0.39%` i podnosi `Test Acc` o **+0.56 pp** (redukując `Test Loss` z `0.0796` do `0.0615`). Zbyt silne `0.5` nadmiernie osłabia sieć (`Train Acc` spada do `97.02%`, `Overfit Gap = -0.72%`, `Test Acc = 97.74%`).
* **Learning rate `0.001` (domyślny dla Adama) to wyraźne optimum:** `0.0001` uczy się za wolno — po wszystkich 15 epokach nadal nie osiągnął plateau (`best_epoch = 15`, `97.37%`). Natomiast `0.01` powoduje przeskakiwanie dolin funkcji straty i gwałtowny spadek jakości do najgorszego wyniku w tabeli (`96.85%`, `Test Loss = 0.1259`).
* **Batch size `128` daje najwyższą skuteczność przy dobrym czasie (`10.03 s`):** `32` jest najwolniejsze (`15.00 s` – słabsza wektoryzacja, 4× więcej kroków na epokę) i daje niższe `Test Acc` (`97.74%`, zaszumione gradienty wcześniej zatrzymują `val_loss` w epoce 4). `512` jest najszybsze (`5.66 s`), ale wymaga więcej epok (`14`), bo ma tylko 106 aktualizacji wag na epokę, i wykazuje lekko większy overfitting (`+0.56%`, `97.96%`).

---

### 5.2 Eksperymenty autoenkodera (arkusz `Autoencoder_Experiments`)
Konfiguracja bazowa: `hidden_units=(256, 64)`, `latent_dim=32`, `loss="mse"`, `learning_rate=0.001`, `batch_size=128`, `epochs=20`, `patience=3`.

| Grupa eksperymentu | Wartość | Parametry | Kompresja | Epoki | Train MSE | Val MSE | Test MSE | Test MAE | Czas (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bottleneck (`latent_dim`)** | `2` | 435 858 | 392.00× | 20 | 0.03653 | 0.03768 | 0.03760 | 0.08932 | 28.01 |
| | `8` | 436 632 | 98.00× | 20 | 0.01633 | 0.01694 | 0.01683 | 0.04680 | 28.02 |
| | `16` | 437 664 | 49.00× | 20 | 0.01016 | 0.01058 | 0.01037 | 0.03387 | 29.11 |
| | **`32`** *(bazowa)* | 439 728 | **24.50×** | 20 | 0.00622 | 0.00636 | **0.00618** | **0.02479** | 37.51 |
| | `64` | 443 856 | 12.25× | 20 | 0.00528 | 0.00544 | 0.00531 | 0.02293 | 43.04 |
| **Funkcja straty** | **`mse`** *(bazowa)* | 439 728 | 24.50× | 20 | 0.00622 | 0.00636 | 0.00618 | 0.02479 | **37.51** |
| | `binary_crossentropy` | 439 728 | 24.50× | 20 | 0.00611 | 0.00623 | **0.00609** | **0.02440** | 41.47 |
| **Architektura enk./dek.** | `(128,)` | 209 968 | 24.50× | 20 | 0.00707 | 0.00712 | 0.00692 | 0.02661 | **23.26** |
| | **`(256, 64)`** *(bazowa)* | 439 728 | 24.50× | 20 | 0.00622 | 0.00636 | **0.00618** | **0.02479** | 37.51 |
| | `(512, 128)` | 944 176 | 24.50× | 20 | 0.00475 | 0.00522 | **0.00514** | **0.02231** | 77.46 |

**Kluczowe wnioski i interpretacja:**
* **Brak przeuczenia we wszystkich wariantach:** każda z 10 konfiguracji dobiegła do pełnych `20` epok bez wczesnego zatrzymania, a `Train MSE`, `Val MSE` i `Test MSE` są niemal równe (dla `latent_dim=32`: `0.00622` vs `0.00636` vs `0.00618`). Dopiero przy największej sieci `(512, 128)` (`944k` parametrów) widać pierwszą niewielką szczelinę między `Train MSE` (`0.00475`) a `Val MSE` (`0.00522`).
* **Rozmiar bottlenecku `latent_dim = 32` to wyraźny „łokieć” krzywej** (por. [autoencoder_latent_dim_comparison.png](file:///e:/Repositories/introduction-to-ai/5_mnist/plots/autoencoder_latent_dim_comparison.png)):
  * Przejście `2 -> 8 -> 16 -> 32` redukuje `Test MSE` ponad 6-krotnie (`0.03760 -> 0.00618`).
  * Natomiast podwojenie z `32 -> 64` dwukrotnie pogarsza kompresję (`24.5× -> 12.25×`), dając spadek MSE o zaledwie `0.00087` (i MAE o `0.00186`).
* **MSE vs Binary Cross-Entropy (`binary_crossentropy`):**
  * `BCE` osiąga minimalnie lepszy błąd rekonstrukcji (`Test MSE = 0.00609` vs `0.00618`, `Test MAE = 0.02440` vs `0.02479`), co zgadza się z teorią: gradient `Sigmoid + BCE` nie zanika przy wartościach pikseli bliskich `0` i `1`, więc nieco ostrzej wypycha tło do czerni i kreski do bieli.
  * `MSE` z kolei uczy się o ~10.6% szybciej (`37.51 s` vs `41.47 s`), a sama wartość funkcji straty jest bezpośrednio interpretowalna geometrycznie jako średni kwadrat błędu jasności piksela — różnica wizualna na obrazkach jest praktycznie niezauważalna.
* **Pojemność enkodera/dekodera (`hidden_units`):**
  * Przejście z 1-warstwowego `(128,)` do 2-warstwowego `(256, 64)` wyraźnie poprawia rekonstrukcję (`0.00692 -> 0.00618`, ok. -10.7% błędu).
  * Zwiększenie do `(512, 128)` ponad dwukrotnie podnosi liczbę parametrów (`440k -> 944k`) i wydłuża trening ponad dwukrotnie (`37.51 s -> 77.46 s`), dając poprawę `Test MSE` do `0.00514` (koszt obliczeniowy rośnie szybciej niż zysk wizualny).

---

## 6. Typowe pytania prowadzącego na obronie (Q&A)

1. **Dlaczego użyto sieci w pełni połączonych (FC), a nie konwolucyjnych (CNN), i co przez to tracimy?**
   * Wymóg zadania z Lab 5 zakłada warstwy *fully connected*. Przez spłaszczenie `28×28 -> 784` tracimy informację o sąsiedztwie 2D oraz niezmienniczość na przesunięcia, a liczba parametrów rośnie liniowo z rozmiarem obrazu. W Lab 6 sieci CNN przy mniejszej liczbie parametrów (`220k` vs `235k`) zmniejszają liczbę błędów na MNIST ponad dwukrotnie (ze `188` do `91`, z `98.12%` do `99.09%`).
2. **Czym różni się autoenkoder od PCA?**
   * Autoenkoder bez nieliniowych funkcji aktywacji i z funkcją straty `MSE` wyznacza tę samą podprzestrzeń liniową co pierwsze $d$ składowych głównych **PCA**. Dzięki warstwom ukrytym z `ReLU` i wyjściu `Sigmoid` nasz autoenkoder jest **nieliniowym uogólnieniem PCA** zdolnym odwzorować zakrzywione rozmaitości (*manifolds*) cyfr.
3. **Co by się stało, gdyby `latent_dim >= 784`?**
   * Powstałby *overcomplete autoencoder*. Bez dodatkowej regularyzacji (kary za rzadkość w *Sparse AE*, zaszumiania wejścia w *Denoising AE* lub kary Jacobiego w *Contractive AE*) sieć mogłaby nauczyć się funkcji tożsamościowej ($\hat{x} = x$), osiągając `MSE ≈ 0` bez wydobycia żadnych sensownych cech.
4. **Dlaczego w autoenkoderze użyłeś Keras Functional API zamiast `Sequential`, i dlaczego po treningu `autoencoder` wagi w `encoder` oraz `decoder` są już wytrenowane?**
   * Bo w Functional API tworzymy oddzielne modele `encoder` i `decoder`, a następnie składamy je w grafie `decoder(encoder(encoder_input))`. Wszystkie trzy modele wskazują na te same instancje warstw w pamięci, więc aktualizacje wag podczas `autoencoder.fit(...)` od razu zmieniają wagi w `encoder` i `decoder`.
5. **Dlaczego w warstwie `latent_space` jest aktywacja `linear`, a na wyjściu dekodera `sigmoid`?**
   * `linear` w bottlenecku nie ucina wartości ujemnych, pozwalając w pełni wykorzystać przestrzeń $\mathbb{R}^d$ (co widać na `autoencoder_latent_2d.png`, gdzie punkty leżą w przedziale `[-30, 55] × [-20, 95]`). Z kolei `sigmoid` ogranicza wyjście dekodera do `(0, 1)`, co dokładnie odpowiada znormalizowanemu zakresowi pikseli `[0, 1]`.
6. **Dlaczego w eksperymencie z `dropout_rate=0.5` dokładność treningowa (`97.02%`) jest niższa niż testowa (`97.74%`), a `Overfit Gap` jest ujemny (`-0.72%`)?**
   * Ponieważ `Dropout` działa **wyłącznie w trakcie treningu** (losowo wyłączając 50% neuronów), a podczas walidacji i testu jest wyłączany, więc na zbiorze testowym pracuje 100% sieci naraz. Dodatkowo metryka treningowa jest uśredniana po całej epoce (wraz z początkowymi batchami o gorszych wagach).
7. **Dlaczego w `autoencoder.py` zdefiniowałeś `metrics=["mse", "mae"]` osobno od `loss=loss`?**
   * Aby w eksperymencie porównującym `loss="mse"` z `loss="binary_crossentropy"` mieć wspólną, bezpośrednio porównywalną skalę błędu rekonstrukcji (`Test MSE` i `Test MAE`) — samej wartości straty BCE nie da się porównać liczbowo z wartością straty MSE.
8. **Czy zwykłym autoenkoderem można generować zupełnie nowe cyfry?**
   * Słabo — zwykły AE nie wymusza regularnego rozkładu prawdopodobieństwa w przestrzeni ukrytej, więc między klastrami powstają puste „dziury” (widoczne na `autoencoder_latent_2d.png`). Próbkowanie z takiej dziury daje bezsensowny szum. Do generowania nowych próbek służą **VAE (*Variational Autoencoders*)**, które przez dywergencję KL kształtują przestrzeń ukrytą w gładki rozkład $\mathcal{N}(0, I)$.
9. **Jakie są praktyczne zastosowania autoenkoderów?**
   * Redukcja wymiarowości i wizualizacja danych, **odszumianie obrazów** (*Denoising AE*), **wykrywanie anomalii** (wysoki błąd rekonstrukcji sygnalizuje próbkę spoza rozkładu normalnego, np. wadę produktu lub oszustwo), kompresja stratna specyficzna dla domeny oraz nienadzorowane uczenie reprezentacji (*pretraining*).
10. **Dlaczego użyto stratyfikowanego podziału i osobnego zbioru walidacyjnego zamiast walidować na zbiorze testowym?**
    * `stratify=y_train_full` gwarantuje równe proporcje wszystkich 10 cyfr w `train` i `val`. Osobny zbiór walidacyjny chroni przed **wyciekiem danych (*data leakage*)** — `EarlyStopping` i wybór hiperparametrów korzystają z `val`, dzięki czemu zbiór `test` pozostaje obiektywną miarą generalizacji.
11. **Dlaczego w `classifier_training.png` jest 12 epok, a w Excelu dla tej samej konfiguracji bazowej 11 epok?**
    * W obu przypadkach minimum `val_loss` przypada dokładnie na **`best_epoch = 8`**, ale `main.py` trenuje z `patience=4` (`8 + 4 = 12` epok), natomiast `experiments.py` dla przyspieszenia serii eksperymentów używa `patience=3` (`8 + 3 = 11` epok). Dzięki `restore_best_weights=True` oba uruchomienia kończą z tymi samymi wagami z 8. epoki (`98.12%`).

---

## 7. Szybka ściągawka pojęć i metryk (intuicja)

* **`Batch / Step / Epoch`:** `batch_size = 128` to paczka obrazków na jedną aktualizację wag (*step*). W MNIST (`54 000` próbek) jedna epoka = $\lceil 54\,000 / 128 \rceil = 422$ kroki. Za mały batch = wolny trening i zaszumiony gradient; za duży batch = szybkie epoki, ale słabsza generalizacja (trafianie w „ostre” minima).
* **`Dropout`:** analogia zespołu, w którym na ćwiczeniach losowo wysyłamy 20% osób na przerwę, żeby nikt nie przerzucał pracy na jednego „eksperta” (zapobiega *co-adaptation*); na egzaminie (walidacja/test) wracają wszyscy.
* **`Learning rate` ($\eta$):** długość kroku podczas schodzenia po zboczu funkcji straty. Za mały (`1e-4`) = za wolne uczenie; za duży (`1e-2`) = przeskakiwanie minimum i oscylacje; `1e-3` = sprawdzony punkt startowy dla Adama.
* **`Train / Validation / Test`:** analogia egzaminacyjna: `Train` = ćwiczenia z odpowiedziami (aktualizacja wag), `Validation` = próbne kolokwium (decyzja kiedy przerwać i jakie hiperparametry wybrać), `Test` = prawdziwy egzamin otwierany raz na końcu.
* **`Latent Space / Bottleneck`:** opisywanie obrazka przez telefon w maksymalnie 32 (lub 2) liczbach — sieć musi wyłapać esencję kształtu zamiast kopiować pojedyncze piksele.
* **Metryki klasyfikacji:**
  * **Accuracy:** $\frac{\text{poprawne}}{\text{wszystkie}}$ (`9812 / 10000 = 98.12%`) – miarodajne dla MNIST, bo klasy są zbalansowane (`892–1135` próbek na cyfrę).
  * **Precision:** $\frac{TP}{TP + FP}$ – spośród próbek uznanych przez model za daną cyfrę, jaki odsetek faktycznie nią jest (mało fałszywych alarmów).
  * **Recall:** $\frac{TP}{TP + FN}$ – spośród wszystkich prawdziwych próbek danej cyfry, jaki odsetek model wykrył (mało przeoczeń).
  * **F1-Score:** $\frac{2 \cdot P \cdot R}{P + R}$ – średnia harmoniczna Precision i Recall (spada, jeśli którakolwiek z nich jest słaba).
  * **Support:** rzeczywista liczba próbek danej klasy w zbiorze testowym.

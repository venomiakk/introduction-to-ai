# Teoria od podstaw: Zadania 4, 5 i 6 (FIS, MLP, Autoenkoder, CNN)

Zwięzłe notatki teoretyczne do laboratoriów 4–6, wytłumaczone prostym językiem od podstaw.

---

## 1. Zadanie 4 — Systemy Wnioskowania Rozmytego (FIS)

### O co chodzi w logice rozmytej?
W klasycznej logice (zbiorach **ostrych**) coś jest albo prawdą (`1`), albo fałszem (`0`). Na przykład reguła `jeśli odległość < 1.5 m, to hamuj` sprawia, że przy `1.51 m` obiekt jedzie pełną mocą, a przy `1.49 m` gwałtownie staje.

**Logika rozmyta (zbiory rozmyte)** wprowadza stany pośrednie. Element może należeć do zbioru **częściowo** — w stopniu od `0` do `1`, opisanym przez **funkcję przynależności** $\mu(x) \in [0, 1]$. Dzięki temu odległość `2.6 m` może być jednocześnie trochę „blisko” (np. `0.33`) i trochę „średnio” (np. `0.22`), co daje płynne sterowanie zamiast szarpanych skoków.

### Podstawowe pojęcia
* **Uniwersum dyskursu** – cały dopuszczalny zakres zmiennej (np. odległość od `0` do `10 m`).
* **Zmienna lingwistyczna i termy** – zmienna opisana słowami zamiast samych liczb, np. `odległość` ma termy: `bardzo_blisko`, `blisko`, `średnio`, `daleko`.
* **Funkcja przynależności (MF)** – wykres określający, jak mocno dana liczba pasuje do termu. Najczęściej używa się prostych, szybkich kształtów:
  * **trójkątna** – ma jeden wyraźny szczyt ($\mu = 1$) dla termów środkowych,
  * **trapezowa** – ma płaski szczyt (plateau) dla termów skrajnych (np. wszystko powyżej `6 m` jest w 100% „daleko”).
* **Dlaczego sąsiednie funkcje muszą się nakładać?**
  1. Żeby nie było **martwych stref** (dla każdego odczytu musi zadziałać choć jedna reguła).
  2. Żeby wyjście zmieniało się **płynnie** między kolejnymi regułami.

### Jak działa system Mamdaniego? (4 kroki)
To najpopularniejszy model FIS — bardzo intuicyjny i czytelny dla człowieka.

1. **Rozmywanie (*Fuzzification*)** – zamieniamy konkretne liczby z czujników (np. `d = 2.6 m`, `v = 0.25 m/s`) na stopnie przynależności $\mu \in [0, 1]$ do poszczególnych termów.
2. **Wnioskowanie (*Inference*)** – sprawdzamy reguły typu `JEŚLI (warunek) TO (akcja)`:
   * spójnik `AND` to zazwyczaj **minimum** ($\min$),
   * spójnik `OR` to **maksimum** ($\max$),
   * obliczony stopień spełnienia reguły $\alpha$ **przycina** (spłaszcza od góry) funkcję przynależności wyjścia do wysokości $\alpha$.
3. **Agregacja (*Aggregation*)** – łączymy wszystkie przycięte kształty ze wszystkich aktywnych reguł w jedną wynikową figurę (zwykle przez **maksimum**).
4. **Wyostrzanie (*Defuzzification*)** – zamieniamy wynikową figurę z powrotem na jedną konkretną liczbę dla silnika. Standardem jest **środek ciężkości (*Centroid*)**:
   $$y^* = \frac{\sum_i y_i \, \mu_{\text{out}}(y_i)}{\sum_i \mu_{\text{out}}(y_i)}$$
   *(Praktyczny trik: żeby centroid dla termu `stop` wynosił dokładnie `0`, a nie np. `0.3`, jego trójkąt rysuje się symetrycznie wokół zera, np. `[-1, 0, 1]`.)*

### Mamdani vs Takagi–Sugeno (TSK)
* **Mamdani:** po stronie `TO` stoi **zbiór rozmyty**, a wynik liczy się przez środek ciężkości. Jest najbardziej intuicyjny i łatwy do projektowania przez człowieka.
* **Takagi–Sugeno (TSK):** po stronie `TO` stoi **stała lub wzór matematyczny** (np. $a x_1 + b x_2 + c$), a wynik to średnia ważona. Jest szybszy i łatwiejszy do automatycznego uczenia.

### Ograniczenia prostego FIS (dlaczego dzielimy go na etapy?)
* **Eksplozja reguł (klątwa wymiarowości):** przy 8 czujnikach i choćby 3 termach na każdy potrzebowalibyśmy $3^8 = 6561$ reguł — nie da się tego sensownie ręcznie nastroić.
* **Brak pamięci stanu:** czysty FIS reaguje tylko na bieżący odczyt czujników. Jeśli dwa różne etapy manewru wyglądają podobnie na czujnikach, a wymagają innych działań (jak w parkowaniu), trzeba rozbić system na mniejsze kontrolery przypisane do konkretnych faz.

---

## 2. Zadanie 5 — Sieć w pełni połączona (MLP) i Autoenkoder

### 2.1 Sieć w pełni połączona (MLP)

**MLP (*Multilayer Perceptron*)** to klasyczna sieć neuronowa zbudowana z warstw gęstych (`Dense`), w których **każdy neuron jest połączony z każdym neuronem poprzedniej warstwy**.

Pojedynczy neuron działa w dwóch prostych krokach:
1. Liczy **sumę ważoną** wejść i dodaje **bias** (przesunięcie progu aktywacji):
   $$z = \sum_i w_i x_i + b$$
2. Przepuszcza wynik przez nieliniową **funkcję aktywacji** $a = \sigma(z)$.

**Po co nieliniowa funkcja aktywacji?** Bez niej złożenie nawet 100 warstw sprowadziłoby się matematycznie do jednej zwykłej funkcji liniowej — sieć nie potrafiłaby nauczyć się złożonych kształtów ani krzywych granic między klasami.

**Najważniejsze funkcje aktywacji:**
* **ReLU** ($\max(0, z)$) – standard w warstwach ukrytych. Zeruje wartości ujemne, a dodatnie przepuszcza bez zmian. Jest szybka i nie powoduje problemu zanikającego gradientu dla $z > 0$.
* **Softmax** – na wyjściu klasyfikatora wieloklasowego (10 cyfr). Zamienia surowe wyniki (**logity**) w prawdopodobieństwa z przedziału `(0, 1)`, które sumują się do `1`:
  $$\hat{y}_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$
* **Sigmoid** ($\frac{1}{1 + e^{-z}}$) – zgniata liczby do zakresu `(0, 1)`. Przydatna m.in. na wyjściu autoenkodera, gdy piksele wejściowe są znormalizowane do `[0, 1]`.
* **Linear** ($z$) – brak przekształcenia; przepuszcza wartości dodatnie i ujemne bez ucinania.

#### Architektura klasyfikatora MLP (z zadania 5)
Obraz `28×28` zostaje najpierw spłaszczony do wektora `784` liczb (jasności pikseli w `[0, 1]`), a następnie przechodzi przez zwężające się warstwy:

$$\text{Input}(784) \rightarrow \text{Dense}(256, \text{ReLU}) \rightarrow \text{Dropout}(0.2) \rightarrow \text{Dense}(128, \text{ReLU}) \rightarrow \text{Dropout}(0.2) \rightarrow \text{Dense}(10, \text{Softmax})$$

* **Dlaczego zwężamy warstwy (`784 -> 256 -> 128 -> 10`)?** Pierwsza warstwa ukryta wyłapuje podstawowe wzorce pikseli, druga łączy je w bardziej złożone cechy cyfr, a ostatnia podejmuje decyzję dla 10 klas. Kilka mniejszych warstw uczy się tego znacznie efektywniej niż jedna bardzo szeroka warstwa.
* **Jak liczymy liczbę parametrów warstwy `Dense`?**
  $$\text{Params}_{\text{Dense}} = n_{\text{in}} \cdot n_{\text{out}} + n_{\text{out}} \quad (\text{wagi} + \text{biasy})$$
  * `Dense(256)`: $784 \cdot 256 + 256 = \mathbf{200\,960}$ (aż 85% całej sieci!),
  * `Dense(128)`: $256 \cdot 128 + 128 = \mathbf{32\,896}$,
  * `Dense(10)`: $128 \cdot 10 + 10 = \mathbf{1\,290}$.
  * **Razem:** `235 146` trenowalnych parametrów (`Dropout` nie ma własnych wag).

---

### 2.2 Jak sieć neuronowa się uczy i jak działają optymalizatory?

Uczenie polega na wielokrotnym poprawianiu wag $w$ i biasów $b$, żeby zmniejszyć błąd modelu. Jedna iteracja na paczce danych (**mini-batch**, np. 128 obrazków) przebiega w 4 krokach:
1. **Forward pass** – przepuszczamy dane przez sieć i dostajemy predykcję.
2. **Funkcja straty (*Loss*)** – mierzymy, jak bardzo sieć się pomyliła:
   * do klasyfikacji: **Entropia krzyżowa (*Cross-Entropy*)** – mocno karze pewne siebie błędy (np. gdy model daje prawdziwej cyfrze szansę `0.01`, strata jest ogromna),
   * do rekonstrukcji/regresji: **MSE** (*Mean Squared Error*) – średni kwadrat różnicy między oryginałem a wynikiem.
3. **Propagacja wsteczna (*Backpropagation*)** – korzystając z reguły łańcuchowej dla pochodnych, obliczamy **gradient** $g = \nabla_\theta \mathcal{L}$, czyli informację, w którą stronę i jak mocno zmienić każdą wagę, żeby zmniejszyć stratę.
4. **Krok optymalizatora** – aktualizacja wag w kierunku przeciwnym do gradientu („schodzenie w dół doliny błędu”).

*(**Epoka** to jedno pełne przejście przez cały zbiór treningowy; przy 54 000 próbek i `batch_size = 128` jedna epoka to 422 kroki aktualizacji wag.)*

#### Porównanie optymalizatorów: od SGD do Adama
Wyobraź sobie, że stoisz we mgle na zboczu góry (wykres funkcji straty) i chcesz zejść na samo dno doliny. **Gradient** mówi, w którą stronę jest pod górę, więc idziesz w przeciwnym kierunku.

1. **SGD (*Stochastic Gradient Descent*)** – najprostszy wariant:
   $$\theta_t = \theta_{t-1} - \eta \cdot g_t$$
   Wykonuje krok o stałej skali $\eta$ (**learning rate** — współczynnik uczenia) na podstawie bieżącego mini-batcha.
   * *Problem:* jeden wspólny krok $\eta$ dla wszystkich wag; na wąskich zboczach potrafi skakać zygzakiem, a na płaskich odcinkach pełznie bardzo wolno.

2. **SGD + Momentum (z pędem)** – jak tocząca się ciężka kulka:
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad \theta_t = \theta_{t-1} - \eta \cdot m_t$$
   Utrzymuje średnią kroczącą ostatnich gradientów ($m_t$). Jeśli kolejne kroki prowadzą w tę samą stronę, kulka nabiera prędkości; jeśli gradienty skaczą raz w lewo, raz w prawo, to się znoszą i ruch się wygładza.

3. **RMSProp (adaptacyjny krok)** – osobna prędkość dla każdej wagi:
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \qquad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{v_t} + \epsilon} g_t$$
   Śledzi średnią kwadratów gradientów ($v_t$) **dla każdej wagi z osobna**. Jeśli dana waga ma duże, gwałtowne gradienty, dzielimy przez duże $\sqrt{v_t}$ i **zmniejszamy** jej krok. Jeśli ma małe gradienty, krok relatywnie **rośnie**.

4. **Adam (*Adaptive Moment Estimation*)** – standard w deep learningu, użyty w zadaniach 5 i 6:
   **Łączy Momentum i RMSProp w jednym algorytmie.** Dla każdej wagi z osobna śledzi:
   * **1. moment ($m_t$)** – średni kierunek gradientu (pęd z Momentum),
   * **2. moment ($v_t$)** – średni kwadrat gradientu (skalowanie kroku z RMSProp),
   * plus **korekcję startową** ($\hat{m}_t, \hat{v}_t$), bo na początku uczenia oba wektory startują od zer.

   Finalna aktualizacja wagi:
   $$\theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
   *(Domyślne parametry: $\eta = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-7}$.)*
   * **Dlaczego Adam jest tak popularny?** Zbiega znacznie szybciej niż czyste SGD, radzi sobie z zaszumionymi gradientami i zwykle dobrze działa od razu z domyślnym `learning_rate = 0.001`.

### Przeuczenie (*Overfitting*) i jak mu zapobiegać
Sieć ma **generalizować** (radzić sobie z nowymi danymi), a nie „wykuć na pamięć” zbiór treningowy.
* **Underfitting (niedouczenie):** model jest za prosty lub za krótko uczony — słaby wynik na treningu i walidacji.
* **Overfitting (przeuczenie):** strata treningowa wciąż spada, ale strata walidacyjna zaczyna rosnąć.
* **Podział danych:**
  * `Train` – do liczenia gradientów i zmiany wag,
  * `Validation` – do sprawdzania postępów w trakcie treningu i wyboru hiperparametrów,
  * `Test` – końcowy egzamin na zupełnie niewidzianych danych.
* **Dropout:** podczas treningu losowo wyłącza część neuronów (np. 20–30%), a aktywne lekko przeskalowuje. Zmusza to sieć do rozłożenia wiedzy na różne ścieżki zamiast polegania na kilku konkretnych neuronach. Na walidacji i teście jest wyłączany.
* **Early Stopping:** zatrzymuje trening, gdy strata walidacyjna (`val_loss`) przez kilka epok nie poprawia się, i przywraca wagi z najlepszej epoki.

---

### 2.3 Autoenkoder

**Autoenkoder** to sieć uczona **samonadzorowanie** — nie potrzebuje etykiet klas, bo jej celem na wyjściu jest **odtworzenie własnego wejścia** ($\hat{x} \approx x$).

#### Architektura autoenkodera (z zadania 5)
Ma kształt **symetrycznej klepsydry** złożonej z dwóch części:

$$\underbrace{784 \rightarrow 256\text{ (ReLU)} \rightarrow 64\text{ (ReLU)} \rightarrow 32\text{ (Linear)}}_{\text{Enkoder (kompresja)}} \;\longrightarrow\; \underbrace{64\text{ (ReLU)} \rightarrow 256\text{ (ReLU)} \rightarrow 784\text{ (Sigmoid)}}_{\text{Dekoder (rekonstrukcja)}}$$

1. **Enkoder** – ściska wejście (`784` piksele) do krótkiego wektora liczb.
2. **Wąskie gardło (*Bottleneck / Latent space*)** – warstwa środkowa o małym wymiarze (u nas `32`, czyli kompresja `24.5×`, albo `2` do narysowania mapy 2D). Ponieważ nie da się tam „przepchnąć” wszystkich 784 pikseli osobno, sieć **musi** nauczyć się najważniejszych cech obrazu (typ cyfry, pochylenie, grubość linii) i odrzucić szum.
   * *Dlaczego aktywacja `Linear` w wąskim gardle?* Żeby nie ucinać ujemnych wartości (jak zrobiłoby `ReLU`) i pozwolić sieci wykorzystać całą przestrzeń we wszystkich kierunkach.
3. **Dekoder** – lustrzane odbicie enkodera; na podstawie samego 32-liczbowego kodu odtwarza obrazek `784`.
   * *Dlaczego `Sigmoid` na wyjściu?* Bo piksele wejściowe są w `[0, 1]`, a sigmoid gwarantuje wyjście w `(0, 1)`.
   * *Dlaczego bez `Dropout`?* Samo wąskie gardło (`784 -> 32`) jest już silnym regularyzatorem i zapobiega przeuczeniu.

**Intuicja i kontekst:**
* **Związek z PCA:** autoenkoder bez nieliniowych aktywacji (z samymi warstwami liniowymi i stratą MSE) robi w praktyce to samo co liniowa redukcja wymiarów **PCA**. Dodanie nieliniowości (`ReLU`) czyni z niego **nieliniowe uogólnienie PCA**, które znacznie lepiej kompresuje złożone kształty.
* **Undercomplete AE vs VAE:** w zadaniu budujemy **Undercomplete Autoencoder** ($d \ll D$). Zwykły AE świetnie kompresuje i odtwarza obrazy, ale w jego przestrzeni ukrytej powstają puste „dziury” między skupiskami danych — nie nadaje się dobrze do losowego generowania nowych cyfr. Ten problem rozwiązuje **VAE (*Variational Autoencoder*)**, który wymusza gładki, ciągły rozkład przestrzeni ukrytej.

---

## 3. Zadanie 6 — Sieć Konwolucyjna (CNN)

**CNN (*Convolutional Neural Network*)** to architektura zaprojektowana specjalnie do danych o strukturze siatki — przede wszystkim **obrazów**. Zamiast spłaszczać obraz do długiego wektora liczb, CNN przetwarza go bezpośrednio jako macierz 2D z kanałami `(wysokość, szerokość, kanały)` (dla MNIST: `28×28×1`).

### 3.1 Jak dokładnie działa filtr (jądro / *kernel*) i co jest jego wynikiem?

Warstwa konwolucyjna (`Conv2D`) zawiera zestaw małych macierzy wag zwanych **filtrami** lub **jądrami** (np. `3×3`). Filtr działa jak mała lupa szukająca konkretnego wzorca (np. pionowej krawędzi, zakrętu, plamki).

**Jak przebiega obliczenie krok po kroku?**
1. Przykładamy filtr `3×3` w lewym górnym rogu obrazu.
2. Mnożymy każdą z 9 wartości pikseli przez odpowiadającą jej wagę filtra i **sumujemy wszystkie 9 iloczynów** (plus bias $b$).
3. Nakładamy aktywację `ReLU` ($\max(0, \text{wynik})$) — ujemne wyniki zerujemy, zostawiamy tylko silne dopasowania.
4. Przesuwamy filtr o `stride` (zwykle `1` piksel) w prawo i powtarzamy, aż przeskanujemy cały obraz.

**Prosty przykład liczbowy (wykrywanie pionowej krawędzi, `bias = 0`):**
Mamy mały obrazek `4×4` (lewa połowa biała `1`, prawa czarna `0`) oraz filtr `3×3`, który daje duży wynik tam, gdzie po lewej jest jasno, a po prawej ciemno:

$$I = \begin{bmatrix} 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 0 & -1 \\ 1 & 0 & -1 \\ 1 & 0 & -1 \end{bmatrix}$$

* Przyłożenie w kolumnach 1–3: $(1\cdot 1 + 1\cdot 0 + 0\cdot (-1)) \times 3\text{ wiersze} = \mathbf{3}$ (silny sygnał krawędzi!).
* Przyłożenie w kolumnach 2–4: $(1\cdot 1 + 0\cdot 0 + 0\cdot (-1)) \times 3\text{ wiersze} = \mathbf{3}$.
* Gdyby filtr trafił na jednolite tło (same `1` lub same `0`), wynik wyniósłby **`0`** (brak krawędzi).

**Co znaczy, że warstwa ma np. `32` filtry, i co jest jej wynikiem?**
* **1 filtr** to jeden niezależny „detektor” konkretnego wzorca (np. pionowej krawędzi, poziomej kreski, ukośnego łuku). Po przeskanowaniu całego obrazu produkuje **1 mapę cech (*feature map*)** — nowy obrazek 2D działający jak mapa cieplna: **duże liczby pokazują, gdzie wystąpił szukany wzorzec**, a zera oznaczają jego brak.
* Gdy warstwa `Conv2D` ma **`32` filtry**, to ma **32 różne detektory** (każdy uczy się innych wag i szuka innego wzorca). Każdy skanuje to samo wejście i tworzy swoją mapę cech.
* **Wynikiem całej warstwy** jest po prostu **stos 32 map cech ułożonych jedna za drugą** (jak 32 przezroczyste folie z różnymi podświetlonymi wzorcami) — stąd z wejścia `(28, 28, 1)` robi się tensor `(28, 28, 32)`.
* **Ważne w głębszych warstwach (wiele kanałów wejściowych):** gdy wejście ma `32` kanały (jak przed drugą warstwą `Conv2D(64)`), to każdy pojedynczy filtr nie jest już płaskim kwadratem `3×3`, tylko **prostopadłościanem `3×3×32`**. Sumuje sygnał naraz ze wszystkich 32 map cech i wytwarza **1** nową, bardziej złożoną mapę cech (np. łączącą krawędź poziomą i pionową w narożnik). `64` takie prostopadłościany dają tensor wyjściowy o `64` kanałach.
* **Współdzielenie wag (*weight sharing*):** ten sam filtr przesuwa się po całym obrazie — dlatego wykryje ten sam wzorzec niezależnie od tego, w którym miejscu obrazka się znajduje, i potrzebuje bardzo mało wag.

**Dlaczego rozmiar wyjścia bywa mniejszy niż wejścia?**
To częste źródło wątpliwości — wchodzą tu w grę dwa osobne mechanizmy:
1. **Brzegi w samej warstwie `Conv2D` (`padding="valid"` vs `"same"`):**
   * Gdy przesuwamy okno `3×3` po obrazku `4×4` bez żadnych dodatków, jego środek **nie może stanąć na pikselach brzegowych**, bo filtr wystawałby poza obraz. W efekcie okno mieści się tylko `2` razy w poziomie i `2` razy w pionie — obrazek `4×4` kurczy się do **`2×2`** (a `28×28` do **`26×26`**). To tryb **`padding="valid"`**.
   * Jeśli chcemy **zachować identyczny rozmiar (`28×28 -> 28×28`)**, dopisujemy wokół obrazu sztuczną ramkę z zer (1 piksel grubości dla `3×3`, więc z `28×28` robi się tymczasowo `30×30`). Wtedy środek filtra może stanąć na każdym oryginalnym pikselu, łącznie z brzegami. To tryb **`padding="same"`** — i właśnie jego używamy w zadaniu 6.
2. **Celowe zmniejszanie przez `MaxPooling2D`:**
   * W naszej sieci `Conv2D` (z `padding="same"` i `stride=1`) **nie zmniejsza** rozmiaru (`28×28 -> 28×28`), zwiększa jedynie liczbę map (`1 -> 32`).
   * Zmniejszenie o połowę (`28×28 -> 14×14 -> 7×7`) wykonuje dopiero stojąca za nią warstwa **`MaxPooling2D(2×2)`**, która przesuwa się krokiem co **2 piksele** i z każdego klocka `2×2` zostawia 1 największą liczbę.

**Kluczowe parametry `Conv2D` i wzór na liczbę parametrów:**
* **`kernel_size`** – rozmiar okna (najczęściej `3×3`; dwa kolejne `3×3` widzą tyle samo co jeden `5×5`, ale mają mniej wag i dodatkową nieliniowość ReLU pomiędzy nimi).
* **`stride`** – krok przesunięcia okna (domyślnie `1`; ustawienie `stride=2` też zmniejszyłoby mapę o połowę).
* **`padding`** – `"same"` (ramka zer, zachowuje rozmiar) lub `"valid"` (brak ramki, lekko kurczy mapę).
* **Liczba parametrów `Conv2D`** (nie zależy od rozmiaru obrazu!):
  $$\text{Params}_{\text{Conv2D}} = (K_h \cdot K_w \cdot C_{\text{in}} + 1) \cdot C_{\text{out}}$$

---

### 3.2 Warstwa pooling (`MaxPooling2D`)

Dzieli każdą mapę cech osobno na rozłączne okienka `2×2` i wybiera z każdego **największą wartość** (najsilniejsze wykrycie danej cechy). Nie ma żadnych wag (`0` parametrów).

$$\begin{bmatrix} \mathbf{4} & 1 & 2 & 0 \\ 2 & 3 & \mathbf{7} & 1 \\ 0 & 1 & 3 & 2 \\ \mathbf{6} & 2 & 1 & \mathbf{5} \end{bmatrix} \xrightarrow{\text{MaxPool } 2\times 2} \begin{bmatrix} 4 & 7 \\ 6 & 5 \end{bmatrix}$$

Po co stosujemy pooling?
* **Zmniejsza rozdzielczość o połowę** (`28×28 -> 14×14 -> 7×7`) — 4× mniej danych po każdym poolingu i szybsze obliczenia.
* **Zwiększa pole recepcyjne (*receptive field*):** każdy filtr w kolejnej warstwie „widzi” większy obszar oryginalnego obrazu (po 1 bloku `4×4`, po 2 blokach `10×10`, po 3 blokach `22×22` — czyli całą cyfrę MNIST naraz!).
* **Daje lokalną odporność na przesunięcia:** jeśli krawędź przesunie się o 1 piksel wewnątrz okienka `2×2`, maksimum pozostaje takie samo.

*(Ważne rozróżnienie: sama konwolucja jest **ekwiwariantna** — przesunięcie obiektu przesuwa jego aktywację na mapie cech w to samo miejsce; dopiero **pooling** wprowadza lokalną **niezmienniczość**.)*

**Dlaczego zmniejszanie w poolingu sprawia, że kolejny filtr widzi WIĘCEJ oryginalnego obrazu? (analogia mapy)**
Wyobraź sobie, że filtr `3×3` to małe kwadratowe okienko o stałym rozmiarze, a **MaxPooling `2×2` działa jak oddalenie mapy (zoom out)**:
* Na oryginalnym obrazie `28×28` okienko `3×3` obejmuje tylko „jedną uliczkę” (`3×3` piksele).
* Po `MaxPooling2D(2×2)` obraz maleje o połowę, więc **1 nowy piksel** jest „streszczeniem” całego klocka `2×2` z poprzedniej warstwy.
* Gdy teraz przyłożysz **dokładnie to samo** okienko `3×3` w kolejnej warstwie `Conv2D`, obejmujesz 3 takie „streszczone” piksele w szerz i w głąb — czyli znacznie większy obszar oryginału:
  * `Conv1 (3×3)` → **`3×3`** oryginału (kawałek kreski),
  * `MaxPool1 (2×2)` → **`4×4`** oryginału,
  * `Conv2 (3×3)` → **`8×8`** oryginału (cały łuk lub zakręt),
  * `MaxPool2 (2×2)` → **`10×10`** oryginału (ok. 1/4 cyfry),
  * `Conv3 (3×3)` + `MaxPool3 (2×2)` → **`18×18` → `22×22`** oryginału (**cała cyfra naraz**).
* Dzięki temu wystarczą małe, lekkie filtry `3×3` (tylko 9 wag) zamiast ogromnych filtrów `22×22`.

---

### 3.3 Architektura sieci CNN (z zadania 6)

CNN dzieli się na **ekstraktor cech** (bloki `Conv2D + MaxPooling2D`) oraz **głowicę klasyfikacyjną** (`Flatten + Dense + Dropout + Softmax`).

W zadaniu 6 bazowa architektura wygląda tak:

$$\text{Input}(28,28,1) \rightarrow \underbrace{\text{Conv2D}(32) \rightarrow \text{MaxPool}}_{\text{Blok 1}} \rightarrow \underbrace{\text{Conv2D}(64) \rightarrow \text{MaxPool}}_{\text{Blok 2}} \rightarrow \text{Flatten} \rightarrow \text{Dense}(64) \rightarrow \text{Dropout}(0.3) \rightarrow \text{Dense}(10)$$

| Warstwa | Rozmiar wyjścia | Liczba parametrów | Co robi na tym etapie? |
| :--- | :---: | :---: | :--- |
| `Input` | `(28, 28, 1)` | 0 | Oryginalny obrazek 2D (1 kanał szarości) |
| `Conv2D(32, 3×3, same)` | `(28, 28, 32)` | $(3\cdot 3\cdot 1 + 1)\cdot 32 = \mathbf{320}$ | Wykrywa proste krawędzie i kreski |
| `MaxPooling2D(2×2)` | `(14, 14, 32)` | 0 | Zmniejsza mapy 2× w każdym wymiarze |
| `Conv2D(64, 3×3, same)` | `(14, 14, 64)` | $(3\cdot 3\cdot 32 + 1)\cdot 64 = \mathbf{18\,496}$ | Składa krawędzie w łuki, kąty, pętle |
| `MaxPooling2D(2×2)` | `(7, 7, 64)` | 0 | Kolejne zmniejszenie, większe pole recepcyjne |
| `Flatten` | `(3136,)` | 0 | Rozwija tensor `7×7×64` w wektor 1D |
| `Dense(64, ReLU)` | `(64,)` | $3136 \cdot 64 + 64 = \mathbf{200\,768}$ | Łączy cechy w globalną reprezentację (91% wag!) |
| `Dropout(0.3)` | `(64,)` | 0 | Chroni największą warstwę `Dense` przed przeuczeniem |
| `Dense(10, Softmax)` | `(10,)` | $64 \cdot 10 + 10 = \mathbf{650}$ | Zwraca prawdopodobieństwa cyfr `0–9` |
| **RAZEM** | — | **220 234** | — |

**Dwie bardzo ciekawe własności tej architektury:**
1. **Dlaczego rośnie liczba filtrów (`32 -> 64 -> 128`), a maleje rozmiar obrazu (`28 -> 14 -> 7 -> 3`)?** Na początku wystarczy mało filtrów do prostych krawędzi, ale w dużej rozdzielczości. Głębiej mamy mniej pikseli, ale znacznie więcej możliwych kombinacji kształtów (łuki, pętle, skrzyżowania), więc potrzeba więcej kanałów.
2. **Dlaczego głębszy CNN 3-blokowy (`32 -> 64 -> 128`) ma MNIEJ parametrów (`167k`) niż 2-blokowy (`220k`)?** Dodatkowy `MaxPooling2D` zmniejsza mapę z `7×7` do `3×3`, więc wektor po `Flatten` kurczy się z `3136` do `3×3×128 = 1152`. Dzięki temu warstwa `Dense(64)` traci ponad 120 tysięcy wag, a model przenosi „pojemność” do znacznie skuteczniejszych filtrów konwolucyjnych (`99.37%` accuracy!).

---

## 4. Porównanie MLP vs CNN względem zbioru MNIST

Zbiór **MNIST** to małe (`28×28`), czarno-białe, dość dobrze wycentrowane cyfry odręczne (`0–9`). To świetny poligon do pokazania różnic między obiema architekturami.

### Zestawienie kluczowych różnic

| Cecha | MLP (Zadanie 5) | CNN (Zadanie 6) |
| :--- | :--- | :--- |
| **Wejście sieci** | Spłaszczony wektor `784` liczb (`28×28 -> 784`) | Obraz 2D z kanałem `(28, 28, 1)` |
| **Sąsiedztwo pikseli (2D)** | **Tracone** — piksele leżące jeden pod drugim dzielą w wektorze 28 pozycji | **Zachowane** — filtry `3×3` bezpośrednio badają lokalne otoczenie |
| **Współdzielenie wag** | **Brak** — każdy piksel ma osobne wagi do każdego neuronu | **Tak** — ten sam filtr szuka tej samej cechy w całym obrazie |
| **Odporność na przesunięcia i pochylenie** | **Słaba** — przesunięcie cyfry o 2–3 piksele uruchamia zupełnie inne wagi | **Wysoka** — konwolucja + pooling naturalnie radzą sobie z przesunięciami i grubością kresek |
| **Ekstrakcja cech** | Globalna, uczy się wzorców na konkretnych współrzędnych pikseli | Hierarchiczna: krawędzie $\rightarrow$ łuki/pętle $\rightarrow$ całe cyfry |
| **Skalowalność na większe obrazy** | **Bardzo słaba** — liczba wag w 1. warstwie rośnie liniowo z liczbą pikseli | **Świetna** — liczba wag w `Conv2D` w ogóle nie zależy od rozdzielczości obrazu |
| **Czas treningu na CPU (MNIST)** | Bardzo szybki (~10 s) | Wolniejszy (~22–65 s przez operacje splotu) |
| **Wyniki na MNIST (z projektu)** | **98.12%** (`188` błędów / 10 000, `235k` param.) | **99.09%** bazowy (`91` błędów, `220k` param.)<br>**99.37%** 3-blokowy (`63` błędy, `167k` param.) |

### Najważniejsze wnioski w kontekście MNIST
1. **Dlaczego MLP mimo wad osiąga aż ~98% na MNIST?**
   Ponieważ obrazy w MNIST są małe (`28×28`), czarno-białe i **wycentrowane**. Dzięki temu konkretne fragmenty cyfr często wypadają w zbliżonych miejscach siatki, więc sieć gęsta jest w stanie zapamiętać ich typowe położenie. Na zdjęciach z prawdziwego świata (np. pies w dowolnym rogu zdjęcia RGB `256×256`) MLP kompletnie by zawiodło.
2. **Skąd bierze się wyraźna przewaga CNN na MNIST?**
   CNN zmniejsza liczbę błędów **ponad dwukrotnie** (a przy 3 blokach niemal **trzykrotnie**: ze `188` do `63`), używając przy tym **mniej parametrów** niż MLP!
   * W MLP najczęstsze pomyłki dotyczą par o podobnym układzie pikseli (np. `4` vs `9`, `5` vs `3`, `7` vs `1`) oraz cyfr lekko przesuniętych lub pochylonych.
   * CNN rozpoznaje lokalną geometrię niezależnie od drobnych przesunięć — filtr bez problemu odróżnia otwarty kąt `4` od domkniętej pętli `9` (pomyłki `4 -> 9` spadły z `13` w MLP do zaledwie `2` w CNN).
3. **Efektywność parametrów:**
   W MLP aż **85%** parametrów pochłania sama pierwsza warstwa (`784 -> 256` to `200 960` wag). W CNN pierwsze dwie warstwy konwolucyjne mają łącznie tylko `18 816` wag, a mimo to wydobywają znacznie bogatszą i odporniejszą reprezentację obrazu.

### Kiedy co wybrać? (w jednym zdaniu)
* **FIS** – gdy masz wiedzę ekspercką w formie prostych reguł `JEŚLI–TO` i potrzebujesz płynnego, w pełni interpretowalnego sterowania bez zbioru treningowego.
* **MLP / Autoenkoder** – gdy pracujesz na danych tabelarycznych (wektorach niezależnych cech) lub chcesz prosto skompresować dane do niskiego wymiaru.
* **CNN** – zawsze wtedy, gdy dane mają strukturę przestrzenną (obrazy), gdzie liczą się lokalne wzorce i odporność na przesunięcia.

---

## 5. Uzasadnienie decyzji implementacyjnych (na obronę)

### Wspólne decyzje (Zadanie 5 i 6)
* **Normalizacja pikseli (`/ 255.0`) i typ `float32`:** wszystkie piksele mają tę samą skalę `[0, 255]`, więc dzielenie przez `255` sprowadza je do `[0, 1]`. Daje to stabilne gradienty, zgadza się z wyjściem `Sigmoid` w autoenkoderze, a `float32` jest natywnym, szybkim typem TensorFlow.
* **Podział `Train (54k) / Val (6k) / Test (10k)` ze stratyfikacją:** `stratify=y` pilnuje identycznych proporcji wszystkich 10 cyfr w treningu i walidacji; `Test` pozostaje nietknięty aż do końcowej oceny (brak *data leakage*).
* **`sparse_categorical_crossentropy` zamiast `categorical_crossentropy`:** matematycznie to ta sama entropia krzyżowa, ale wariant `sparse` przyjmuje zwykłe liczby całkowite `0–9` bez tworzenia macierzy one-hot `(N, 10)`.
* **`Adam(lr=1e-3)` + `batch_size=128` + `EarlyStopping(restore_best_weights=True)`:** eksperymenty pokazały, że `lr=1e-4` uczy się za wolno, `lr=1e-2` przeskakuje minima, a `batch_size=128` daje najlepszy balans czasu i jakości. `EarlyStopping` zatrzymuje trening po kilku epokach bez poprawy `val_loss` i przywraca najlepsze wagi.
* **Dlaczego w pierwszych epokach `val_accuracy > train_accuracy`?** Z dwóch powodów: (1) `Dropout` osłabia sieć tylko podczas treningu, a na walidacji działa 100% neuronów, (2) metryka treningowa to średnia z całej epoki (wliczając jej słabszy początek), a walidacyjna jest liczona na końcu epoki na już poprawionych wagach.

### Zadanie 5 — Klasyfikator MLP i Autoenkoder (`5_mnist/`)
* **Spłaszczenie `28×28 -> 784`:** wymagane przez warstwy `Dense`, które przyjmują wektory 1D.
* **Architektura klasyfikatora `(256, 128)` + `Dropout(0.2)`:** w eksperymentach mniejsze sieci (`(64,)`, `(128, 64)`) miały niższą skuteczność, a większa `(512, 256)` mocniej się przeuczała (`Overfit Gap = +0.93%`). Brak `Dropout` powodował szybkie przeuczenie już po 4. epoce, a `0.5` zbyt mocno ograniczał sieć — `0.2` dało najlepsze **`98.12%`** (`Test Loss = 0.0615`).
* **Keras Functional API w autoenkoderze:** pozwoliło zbudować osobne obiekty `encoder` i `decoder` jako podmodele wewnątrz `autoencoder`, dzięki czemu **współdzielą dokładnie te same wagi** — trenujemy pełny autoenkoder, a potem osobno wywołujemy `encoder.predict()` i `decoder.predict()`.
* **Trening `(x_train, x_train)` i brak `Dropout` w autoenkoderze:** uczenie samonadzorowane nie korzysta z etykiet `y_train`. `Dropout` nie jest potrzebny, bo samo wąskie gardło (`784 -> 32`) jest silnym regularyzatorem (`Train MSE` i `Val MSE` są niemal identyczne).
* **Wybór `latent_dim = 32` (i test `2D`):** w eksperymentach krzywa `Test MSE` gwałtownie spada dla `2 -> 8 -> 16 -> 32`, a między `32` a `64` prawie się wypłaszcza (punkt „łokcia”). `32` daje kompresję **`24.5×`** przy bardzo wiernych rekonstrukcjach (`MAE ≈ 2.5%` jasności piksela). Wariant `2D` (kompresja `392×`) służy do wizualizacji — pokazuje samorzutne grupowanie prostych cyfr (`0`, `1`, `7`) oraz nakładanie się podobnych (`4/9`, `5/8/3`).
* **Najczęstsze pomyłki MLP:** `4 -> 9` (13 razy), `5 -> 3` (9), `7 -> 1` (8), `7 -> 2` (8) — wynikają głównie z podobnego położenia pikseli i wrażliwości MLP na drobne przesunięcia.

### Zadanie 6 — Sieć konwolucyjna CNN (`6_cnn/`)
* **Zachowanie kształtu 2D + kanał `(28, 28, 1)`:** przez `np.expand_dims(..., axis=-1)` dodajemy wymiar kanału (`channels_last`), wymagany przez `Conv2D`.
* **`keras.Sequential` zamiast Functional API:** klasyfikator CNN ma prosty, liniowy przepływ warstw bez rozgałęzień i bez potrzeby wyciągania osobnych podmodeli.
* **Architektura bazowa `(32, 64)` z `kernel_size=3×3` i `padding="same"`:**
  * `padding="same"` zachowuje rozmiar po konwolucji i nie traci informacji z brzegów; zmniejszaniem zajmuje się wyłącznie `MaxPooling2D(2×2)`.
  * Filtr `5×5` podniósł `Test Acc` minimalnie (`+0.05 pp`), ale **pogorszył `Test Loss`** (`0.0306` vs `0.0268`) i zwiększył liczbę wag w `Conv2D` prawie 3-krotnie — dlatego `3×3` jest lepszym wyborem.
  * 1 blok `(32,)` wypadł najsłabiej (`98.54%`) mimo aż `402k` wag (pole recepcyjne tylko `4×4`), 2 bloki `(32, 64)` dały **`99.09%`** (`220k` wag), a 3 bloki `(32, 64, 128)` osiągnęły najlepszy wynik **`99.37%`** przy mniejszej liczbie wag (`167k`), bo 3. pooling skurczył `Flatten` do `3×3×128 = 1152`.
* **Dlaczego `Dropout(0.3)` stoi właśnie za `Dense(64)`?** Ponieważ `Dense(64)` skupia aż **91.2%** wszystkich wag modelu bazowego (`200 768 / 220 234`) i jest głównym miejscem ryzyka przeuczenia (warstwy `Conv2D` mają tylko `8.5%` wag i są już regularyzowane współdzieleniem wag). W eksperymentach `0.0` prowadziło do przeuczenia, a `0.5` za mocno ograniczało `Dense(64)`.
* **Wyniki i macierz pomyłek:** każda z 10 cyfr poprawiła F1 względem MLP; pomyłki `4 -> 9` spadły z `13` do `2`, a pozostałe błędy (`9 -> 4`, `7 -> 2`, `3 -> 5`) to w większości skrajnie nieczytelne lub niejednoznaczne pismo odręczne.

---

## 6. Słownik najważniejszych pojęć

### Logika rozmyta (FIS)
* **Uniwersum dyskursu** – cały zakres wartości, jakie może przyjmować zmienna (np. `0–10 m`).
* **Zmienna lingwistyczna / term** – zmienna opisana słowami (`blisko`, `daleko`) zamiast samych liczb.
* **Funkcja przynależności (MF)** – wykres przypisujący liczbie stopień przynależności $\mu \in [0, 1]$ do danego termu.
* **Rozmywanie (*Fuzzification*)** – zamiana ostrej liczby z czujnika na stopnie przynależności.
* **Agregacja** – połączenie przyciętych zbiorów wynikowych ze wszystkich aktywnych reguł w jedną figurę.
* **Wyostrzanie (*Defuzzification*) / Centroid** – zamiana wynikowej figury rozmytej z powrotem na jedną liczbę sterującą (zwykle przez środek ciężkości).

### Podstawy sieci neuronowych (MLP i Autoenkoder)
* **Waga ($w$) i Bias ($b$)** – uczone liczby w sieci; waga określa ważność danego wejścia, a bias przesuwa próg aktywacji neuronu.
* **Warstwa gęsta (`Dense`)** – warstwa w pełni połączona (każdy neuron z każdym z poprzedniej warstwy).
* **Funkcja aktywacji** – nieliniowe przekształcenie wyniku neuronu (`ReLU`, `Sigmoid`, `Softmax`), bez którego sieć byłaby tylko funkcją liniową.
* **Logit** – surowy wynik ostatniej warstwy przed nałożeniem funkcji `Softmax`.
* **Funkcja straty (*Loss*)** – miara błędu modelu (np. *Cross-Entropy* w klasyfikacji, *MSE* w rekonstrukcji).
* **Forward pass** – przepuszczenie danych od wejścia do wyjścia w celu uzyskania predykcji.
* **Backpropagation (propagacja wsteczna)** – algorytm obliczający gradient (pochodną błędu względem każdej wagi) od wyjścia w stronę wejścia.
* **Gradient** – wektor wskazujący kierunek najszybszego wzrostu błędu (wagi zmieniamy w stronę przeciwną).
* **Optymalizator (SGD, Momentum, RMSProp, Adam)** – algorytm aktualizujący wagi na podstawie gradientu.
* **Learning rate ($\eta$)** – wielkość kroku, o jaki optymalizator zmienia wagi w jednej aktualizacji.
* **Mini-batch / Epoka** – mini-batch to mała paczka próbek używana do jednej aktualizacji wag; epoka to jedno pełne przejście przez cały zbiór treningowy.
* **Generalizacja / Overfitting / Underfitting** – generalizacja to skuteczność na nowych danych; overfitting to „wykucie na pamięć” treningu (słaba generalizacja); underfitting to niedouczenie.
* **Dropout** – losowe wyłączanie części neuronów podczas treningu, żeby zapobiec przeuczeniu.
* **Early Stopping** – automatyczne zatrzymanie treningu, gdy wynik na zbiorze walidacyjnym przestaje się poprawiać.
* **Enkoder / Dekoder / Przestrzeń ukryta (*Latent space*, *Bottleneck*)** – w autoenkoderze: enkoder ściska dane do krótkiego kodu w wąskim gardle (*latent space*), a dekoder odtwarza z niego oryginał.
* **PCA (*Principal Component Analysis* — Analiza Głównych Składowych)** – klasyczna, **liniowa** metoda redukcji wymiarów (kompresji danych). Szuka nowych, prostopadłych osi (kierunków), wzdłuż których dane są najbardziej zróżnicowane (mają największą wariancję), i odrzuca najmniej istotne kierunki. Autoenkoder z nieliniowymi aktywacjami jest jej nieliniowym uogólnieniem.

### Sieci konwolucyjne (CNN)
* **Kanał (*Channel*)** – „warstwa” obrazu lub map cech (obraz szary ma `1` kanał, RGB ma `3`, a wyjście `Conv2D(32)` ma `32` kanały).
* **Filtr / Jądro (*Kernel*)** – mała macierz wag (np. `3×3`), która przesuwa się po obrazie i szuka konkretnego wzorca (krawędzi, łuku).
* **Mapa cech (*Feature map*)** – wynik przeskanowania obrazu przez jeden filtr; pokazuje, gdzie i jak mocno wystąpił szukany wzorzec.
* **Współdzielenie wag (*Weight sharing*)** – używanie dokładnie tego samego filtra w każdym miejscu obrazu.
* **Stride (krok)** – o ile pikseli przesuwamy filtr w każdym kroku.
* **Padding (`same` / `valid`)** – dopisywanie ramki zer wokół obrazu (`same` zachowuje rozmiar, `valid` nie dopisuje nic i lekko zmniejsza mapę).
* **Pooling (`MaxPooling2D`)** – zmniejszanie mapy cech przez wybieranie największej wartości z małych okienek (np. `2×2`).
* **Flatten** – rozwinięcie wielowymiarowego tensora map cech w płaski wektor 1D przed warstwą `Dense`.
* **Pole recepcyjne (*Receptive field*)** – rozmiar fragmentu oryginalnego obrazu, na który „patrzy” pojedynczy neuron w danej warstwie.
* **Ekwiwariancja vs Niezmienniczość na przesunięcia** – ekwiwariancja (`Conv2D`) oznacza, że przesunięcie obiektu przesuwa jego wynik w to samo miejsce mapy cech; niezmienniczość (`MaxPooling`) oznacza, że małe przesunięcie nie zmienia wyniku.

# Notatki do odpowiedzi: Systemy Wnioskowania Rozmytego (FIS — Lab 4, V-REP / `scikit-fuzzy`)

## 1. Cel zadania i struktura projektu

Zadanie ([4_fis/IAI_4.md](file:///e:/Repositories/introduction-to-ai/4_fis/IAI_4.md)) wymaga zaprojektowania i zaimplementowania w bibliotece **`scikit-fuzzy`** systemów sterowania rozmytego (**FIS**, *Fuzzy Inference System*) dla symulowanego czołgu w **V-REP / CoppeliaSim**:
1. **Exercise 1 (`4_fis/ex1/`):** zatrzymanie czołgu przed ścianą na podstawie czujnika odległości i prędkości (scena `car_and_building.ttt`).
2. **Exercise 2 (`4_fis/ex2/`):** zaparkowanie czołgu w dwóch oznaczonych miejscach — prostopadłym po lewej oraz równoległym po prawej — wyłącznie na podstawie czujników odległości (scena `parking_tank.ttt`).

### Struktura plików w `4_fis/`
* **Pliki wspólne (dostarczone / symulator):**
  * [IAI_4.md](file:///e:/Repositories/introduction-to-ai/4_fis/IAI_4.md) – treść zadania.
  * [tank.py](file:///e:/Repositories/introduction-to-ai/4_fis/tank.py) – klasa `Tank` opakowująca sterowanie gąsienicami w V-REP (`forward`, `backward`, `turn_left`, `turn_right`, `go`, `stop`, `setVelocity`).
  * [vrep.py](file:///e:/Repositories/introduction-to-ai/4_fis/vrep.py), [vrepConst.py](file:///e:/Repositories/introduction-to-ai/4_fis/vrepConst.py), `remoteApi.dll` – Legacy Remote API do komunikacji z CoppeliaSim po TCP (`127.0.0.1:19999`).
  * `car_and_building.ttt`, `parking_tank.ttt` – sceny symulacyjne.
* **Zadanie 1 (`4_fis/ex1/`):**
  * [ex1/fuzzy_controller.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/fuzzy_controller.py) – klasa `BrakingFuzzyController` + generowanie wykresu [membership_functions.png](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/membership_functions.png).
  * [ex1/run.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/run.py) – pętla sterowania w czasie rzeczywistym (10 Hz).
  * [ex1/inspect_scene.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/inspect_scene.py) – skrypt diagnostyczny do zmierzenia zakresów prędkości, czujnika i drogi hamowania.
  * [ex1/FIS_ex1_explanation.md](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/FIS_ex1_explanation.md) – szczegółowy opis Zadania 1.
* **Zadanie 2 (`4_fis/ex2/`):**
  * [ex2/fuzzy_controller.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/fuzzy_controller.py) – 6 klas kontrolerów (7 systemów Mamdani FIS) + generowanie 6 wykresów funkcji przynależności (`approach_mf.png`, `left_turn_mf.png`, `right_turn_mf.png`, `bay_entry_mf.png`, `parallel_heading_mf.png`, `parallel_align_mf.png`).
  * [ex2/run.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/run.py) – pętla sterowania z wyborem miejsca przez CLI (`--spot left` / `--spot right`) i automatycznym zapisem logów (`_TeeLogger`).
  * [ex2/inspect_scene.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/inspect_scene.py) – skrypt diagnostyczny do odczytu nazw obiektów i profilu wszystkich 8 czujników.
  * [ex2/logs_left.md](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/logs_left.md), [ex2/logs_right.md](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/logs_right.md) – zapisane przebiegi udanych parkowań.

---

## 2. Teoria systemów rozmytych (FIS) — wszystko, o co może zapytać prowadzący

### 2.1 Zbiory klasyczne (ostre) vs zbiory rozmyte
* **Zbiór klasyczny (*crisp set*):** element $x$ albo należy do zbioru, albo nie należy — funkcja charakterystyczna przyjmuje wyłącznie wartości binarne:
  $$\chi_A(x) \in \{0, 1\}$$
  Reguła ostra typu `if distance < 1.5: stop()` wprowadza skokową nieciągłość: przy `1.51 m` czołg jedzie pełną mocą, a przy `1.49 m` gwałtownie hamuje.
* **Zbiór rozmyty (*fuzzy set*, Lotfi Zadeh, 1965):** uogólnia przynależność na przedział ciągły $[0, 1]$ za pomocą **funkcji przynależności** (*membership function*, MF):
  $$\mu_A : X \rightarrow [0, 1]$$
  Jedna wartość pomiaru może należeć jednocześnie do kilku sąsiednich zbiorów (np. `distance = 2.6 m` należy jednocześnie do `close` w stopniu `0.33` i do `medium` w stopniu `0.22`). Daje to płynne przejścia i odporność na drobny szum pomiarowy.

**Kluczowe pojęcia teoretyczne:**
* **Uniwersum dyskursu (*universe of discourse*, $X$):** dziedzina zmiennej (np. `distance` $\in [0, 10]\text{ m}$ zdyskretyzowane co `0.05 m`).
* **Zmienna lingwistyczna:** zmienna przyjmująca wartości słowne (**termy lingwistyczne**), np. `distance` $\in \{\text{very\_close}, \text{close}, \text{medium}, \text{far}\}$. W `scikit-fuzzy` wejścia to `ctrl.Antecedent` (poprzedniki), a wyjścia to `ctrl.Consequent` (następniki).
* **Nośnik zbioru (*support*):** zbiór punktów, gdzie $\mu_A(x) > 0$.
* **Jądro zbioru (*core*):** zbiór punktów pełnej przynależności, gdzie $\mu_A(x) = 1$.

### 2.2 Kształty funkcji przynależności użyte w projekcie
W obu zadaniach używamy dwóch standardowych, szybkich obliczeniowo funkcji kawałkami liniowych:
1. **Funkcja trójkątna (`fuzz.trimf(x, [a, b, c])`)** — dla termów wewnętrznych z pojedynczym szczytem w punkcie $b$:
   $$\mu_{\text{tri}}(x; a, b, c) = \max\!\left(\min\!\left(\frac{x - a}{b - a},\; \frac{c - x}{c - b}\right),\; 0\right)$$
2. **Funkcja trapezowa (`fuzz.trapmf(x, [a, b, c, d])`)** — dla termów skrajnych (np. `very_close`, `far`, `blocked`, `open`), które muszą mieć płaskie nasycenie $\mu = 1$ na całym plateau $[b, c]$:
   $$\mu_{\text{trap}}(x; a, b, c, d) = \max\!\left(\min\!\left(\frac{x - a}{b - a},\; 1,\; \frac{d - x}{d - c}\right),\; 0\right)$$

*(Inne popularne kształty w teorii: funkcja gaussowska `gaussmf` — gładka, różniczkowalna; dzwonowa `gbellmf`; sigmoidalna `sigmf`. Trójkąty i trapezy są domyślnym wyborem w sterowaniu czasu rzeczywistego, bo są w pełni interpretowalne, mają skończony nośnik i łatwo stroić ich progi.)*

**Dlaczego sąsiednie funkcje przynależności MUSZĄ się nakładać?**
1. **Brak martwych stref (*dead zones*):** dla każdego możliwego wejścia w uniwersum co najmniej jedna reguła ma stopień aktywacji $> 0$ (w `scikit-fuzzy` brak aktywnej reguły rzuca `ValueError: Crisp output cannot be calculated`).
2. **Płynność sterowania:** w strefie nakładania aktywują się jednocześnie sąsiednie reguły, a wyostrzanie płynnie interpoluje między ich wyjściami zamiast skakać.

---

### 2.3 Cztery etapy wnioskowania Mamdaniego (Mamdani FIS)

Moduł `skfuzzy.control` implementuje klasyczny **system wnioskowania Mamdaniego**:

```mermaid
flowchart LR
    IN["Ostre wejścia<br/>(odczyty czujników)"] --> FUZ["1. Rozmywanie<br/>(Fuzzification)<br/>wyliczenie mu(x) w [0,1]"]
    FUZ --> INF["2. Wnioskowanie<br/>(Rule Evaluation)<br/>AND=min, OR=max<br/>przycięcie następnika"]
    INF --> AGG["3. Agregacja<br/>(Aggregation)<br/>suma zbiorów przez max()"]
    AGG --> DEF["4. Wyostrzanie<br/>(Defuzzification)<br/>środek ciężkości (Centroid)"]
    DEF --> OUT["Ostre wyjście<br/>(komenda dla czołgu)"]
```

1. **Rozmywanie (*Fuzzification*):** zamiana ostrych liczb z czujników na stopnie przynależności $\mu_A(x) \in [0, 1]$ do wszystkich termów lingwistycznych.
2. **Ewaluacja reguł (*Inference*):** dla każdej reguły postaci `IF (x1 is A) AND (x2 is B) THEN (y is C)`:
   * operator logiczny `AND` (`&`) realizowany jest przez **T-normę minimum**: $\alpha = \min(\mu_A(x_1), \mu_B(x_2))$,
   * operator logiczny `OR` (`|`) realizowany jest przez **S-normę maksimum**: $\alpha = \max(\mu_A(x_1), \mu_B(x_2))$,
   * **implikacja Mamdaniego** przycina (*clipping*) funkcję przynależności zbioru wyjściowego $C$ do poziomu aktywacji reguły $\alpha$:
     $$\mu'_{C}(y) = \min\!\big(\alpha,\; \mu_C(y)\big)$$
3. **Agregacja (*Aggregation*):** połączenie wszystkich przyciętych zbiorów wynikowych z aktywnych reguł w jedną wynikową krzywą $\mu_{\text{out}}(y)$ operatorem **maksimum**:
   $$\mu_{\text{out}}(y) = \max_{k} \mu'_{C_k}(y)$$
4. **Wyostrzanie (*Defuzzification*):** zamiana zbioru rozmytego $\mu_{\text{out}}(y)$ na jedną ostrą liczbę sterującą $y^*$. Domyślnie w `scikit-fuzzy` używana jest metoda **środka ciężkości (*Centroid / Center of Gravity*, COG)**:
   $$y^* = \frac{\sum_{i} y_i \, \mu_{\text{out}}(y_i)}{\sum_{i} \mu_{\text{out}}(y_i)}$$
   *(Inne metody wyostrzania: `bisector` — dzieli pole na połowy, `mom` — średnia maksimów, `som`/`lom` — najmniejsze/największe maksimum. Centroid daje najpłynniejsze, ciągłe sterowanie.)*

> **Kluczowy trik projektowy (częste pytanie na obronie!): dlaczego uniwersa wyjść zaczynają się od `-1.0` (np. `target_cmd` $\in [-1.0, 10.0]$) albo `-0.35`, skoro prędkość jazdy do przodu to $[0, 10]$?**
> Gdyby zbiór `stop` zdefiniować jako trójkąt `[0, 0, 1]` na dziedzinie $[0, 10]$, to jego środek ciężkości (centroid) wyniósłby `0.33`, a nie `0.0`! Rozszerzenie uniwersum na stronę ujemną i zdefiniowanie `stop` symetrycznie wokół zera (`trimf([-1.0, 0.0, 1.0])` lub `trimf([-0.35, 0.0, 0.35])`) sprawia, że centroid aktywnego zbioru `stop` wynosi **dokładnie `0.0`**.

#### Krótki przykład obliczeniowy na naszym `BrakingFuzzyController` (Zadanie 1)
Załóżmy `distance = 2.6 m` i `velocity = 0.25 m/s`:
1. **Rozmywanie:**
   * `distance = 2.6`: $\mu_{\text{close}} = \frac{3.0 - 2.6}{3.0 - 1.8} = 0.333$, $\mu_{\text{medium}} = \frac{2.6 - 2.2}{4.0 - 2.2} = 0.222$ (pozostałe `0`).
   * `velocity = 0.25`: $\mu_{\text{slow}} = \frac{0.35 - 0.25}{0.35 - 0.15} = 0.500$, $\mu_{\text{medium}} = \frac{0.25 - 0.20}{0.45 - 0.20} = 0.200$ (`fast = 0`).
2. **Reguły aktywne ($\min$ dla `AND`):**
   * `close & slow -> creep`: $\alpha_1 = \min(0.333, 0.500) = 0.333$
   * `close & medium -> stop`: $\alpha_2 = \min(0.333, 0.200) = 0.200$
   * `medium & slow -> medium`: $\alpha_3 = \min(0.222, 0.500) = 0.222$
   * `medium & medium -> medium`: $\alpha_4 = \min(0.222, 0.200) = 0.200$
3. **Agregacja ($\max$):** `stop` przycięty do `0.200`, `creep` do `0.333`, `medium` do $\max(0.222, 0.200) = 0.222$.
4. **Centroid:** środek ciężkości sumy tych trzech trapezów daje płynną komendę pośrednią (ok. `2.7`) — czołg łagodnie zwalnia.

### 2.4 Mamdani vs Takagi–Sugeno (TSK)
| Cecha | **Mamdani** (użyty w naszym projekcie) | **Takagi–Sugeno (TSK)** |
| :--- | :--- | :--- |
| **Następnik reguły (`THEN`)** | Zbiór rozmyty (np. `target_cmd is creep`) | Funkcja matematyczna wejść (stała $c$ lub liniowa $a x_1 + b x_2 + c$) |
| **Wyostrzanie** | Całkowanie / środek ciężkości (Centroid) | Średnia ważona wartości reguł: $y^* = \frac{\sum \alpha_i y_i}{\sum \alpha_i}$ |
| **Zalety** | Bardzo intuicyjny, w pełni interpretowalny przez człowieka | Szybszy obliczeniowo, łatwy do strojenia automatycznego (np. ANFIS) |

### 2.5 Jak działa biblioteka `scikit-fuzzy` (`skfuzzy.control`) w naszym kodzie?
Każdy z naszych 7 kontrolerów jest zbudowany według tego samego 5-krokowego schematu w Pythonie:
1. **Definicja zmiennych i dyskretnego uniwersum:**
   * `ctrl.Antecedent(universe, "nazwa")` — zmienna wejściowa (poprzednik).
   * `ctrl.Consequent(universe, "nazwa")` — zmienna wyjściowa (następnik, domyślna metoda wyostrzania `defuzzify_method="centroid"`).
   * `universe` to siatka punktów `np.linspace(...)` lub `np.arange(...)` — im gęstsza siatka (np. `251` punktów), tym dokładniejsze numeryczne całkowanie centroidu, ale nieco wolniejsze obliczenia.
2. **Przypisanie funkcji przynależności (termów):**
   * `var["term"] = fuzz.trimf(var.universe, [a, b, c])` lub `fuzz.trapmf(var.universe, [a, b, c, d])`.
3. **Zbudowanie bazy reguł:**
   * `ctrl.Rule(antecedent_expr, consequent_term)` — operatory `&` (`AND` = $\min$) i `|` (`OR` = $\max$) przeciążają operatory Pythona i budują drzewo reguły rozmytej.
4. **Kompilacja silnika wnioskowania:**
   * `system = ctrl.ControlSystem(rules)` — kompiluje graf reguł i powiązań między zmiennymi (wykonuje się **raz w `__init__`**).
   * `sim = ctrl.ControlSystemSimulation(system)` — tworzy obiekt symulacji wielokrotnego użytku.
5. **Wywołanie w pętli czasu rzeczywistego (`compute()`):**
   * `self.sim.input["nazwa"] = float(np.clip(wartość, min_u, max_u))` — **przycięcie przez `np.clip` jest kluczowe**, bo pojedynczy skok czujnika poza zakres uniwersum sprawiłby, że wszystkie MF dałyby `0` i `scikit-fuzzy` rzuciłby wyjątek.
   * `self.sim.compute()` → realizuje wszystkie 4 etapy Mamdaniego i zapisuje wynik w `self.sim.output["wyjście"]`.

---

## 3. Komunikacja z V-REP / CoppeliaSim i fizyka czołgu ([tank.py](file:///e:/Repositories/introduction-to-ai/4_fis/tank.py))

### 3.1 Tryby komunikacji Remote API (`vrep.py`)
* `simx_opmode_blocking` – wywołanie synchroniczne (czeka na odpowiedź serwera). Używane **jednorazowo przy starcie** do pobrania uchwytów obiektów (`simxGetObjectHandle`).
* `simx_opmode_streaming` – uruchamia asynchroniczny strumień danych z CoppeliaSim do lokalnego bufora. Po inicjalizacji czekamy `0.2–0.25 s`, aż bufor się wypełni.
* `simx_opmode_buffer` – natychmiastowy odczyt ostatniej wartości z bufora w pętli sterującej (bez blokowania sieci).

**Ważna pułapka V-REP przy czujnikach zbliżeniowych:**
Funkcja `vrep.simxReadProximitySensor` zwraca `(err, detected, point, ...)`. Gdy czujnik **niczego nie wykrywa** (`detected == False`), wektor `point` wynosi `[0, 0, 0]`, więc jego norma `np.linalg.norm(point)` wynosiłaby **`0.0 m`** (jakbyśmy właśnie uderzyli w przeszkodę!). Dlatego w obu zadaniach zawsze stosujemy warunek:
```python
dist = min(float(np.linalg.norm(point)), MAX_DIST) if (err == 0 and detected) else MAX_DIST
```

### 3.2 Jak działa klasa `Tank` ([tank.py](file:///e:/Repositories/introduction-to-ai/4_fis/tank.py))
* Czołg ma 4 przeguby napędowe (`left_front`, `left_back`, `right_back`, `right_front`, prędkość ograniczona do `[-10, 10]`, faktycznie napędzane tylne `left_back`/`right_back`) oraz 12 przegubów bocznych (`sj_r_1..6`, `sj_l_1..6`) pełniących rolę hamulców/zawieszenia.
* **`tank.go()`:** ustawia siłę `force = 10` na kołach napędowych i `force = 0` na `side_handles` (zwalnia hamulce).
* **`tank.stop()`:** wyłącza napęd (`force = 0` na kołach napędowych) i **załącza hamulce** (`force = 10` na wszystkich 12 `side_handles`).
  * **Ważne na obronę:** Samo `tank.forward(0)` NIE włącza hamulców — czołg nadal się toczy i kołysze! Dlatego w `run.py` potrzebny jest mały próg (`STOP_CMD_THRESHOLD = 0.4` w Zad. 1 i `STOP_TOL = 0.35` w Zad. 2), poniżej którego wywołujemy `tank.stop()`.
* **Jazda i skręty:**
  * `forward(v)` → `left = v, right = v`
  * `backward(v)` → `left = -v, right = -v`
  * `turn_left(v)` → `left = -v, right = +v` (obrót w miejscu przeciwnie do wskazówek zegara)
  * `turn_right(v)` → `left = +v, right = -v` (obrót w miejscu zgodnie ze wskazówkami zegara)
  * **`drive_differential(tank, forward, steer)`** (dodane w [ex2/run.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/run.py#L85-L90)): `left = forward - steer`, `right = forward + steer` → dodatni `steer` skręca w lewo podczas jazdy naprzód, ujemny w prawo.

### 3.3 Rozmieszczenie 8 czujników zbliżeniowych (Zadanie 2)
```text
             [NW]    [NE]       <- narożniki przednie (skierowane przód-skosy)
          ┌────────────────┐
   [WN] ◄─┤                ├─► [EN]   <- przednia część boków (lewy / prawy)
          │     CZOŁG      │
   [WS] ◄─┤                ├─► [ES]   <- tylna część boków (lewy / prawy)
          └────────────────┘
             [SW]    [SE]       <- narożniki tylne
```
Nazwy pochodzą z lokalnego układu czołgu: `N` = przód, `S` = tył, `W` = lewo, `E` = prawo. Wszystkie czujniki mają efektywny zasięg przycinany do `MAX_DIST = 5.0 m` i **wykrywają wyłącznie bryły przeszkód (auta/ściany)** — nie widzą koloru ani oznaczeń podłogi (`5mX5mMetallicFloor`).

---

## 4. Zadanie 1 (`4_fis/ex1`): Zatrzymanie przed ścianą

### 4.1 Pomiary fizyki sceny ([ex1/inspect_scene.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/inspect_scene.py))
Przed zaprojektowaniem zbiorów zmierzono parametry sceny `car_and_building.ttt`:
* początkowa odległość od ściany: **`~7.2 m`** (w zasięgu `Proximity_sensor` od startu),
* maksymalna prędkość liniowa (przy `tank.forward(10)`): **`0.70–0.84 m/s`** (przelotowo ok. `0.70 m/s`),
* droga hamowania (`tank.stop()` z `0.73 m/s`): pełne zatrzymanie w `~0.5 s` na odcinku `~0.10 m` (z drobnymi kołysaniami zawieszenia `2–5 cm`).

### 4.2 Kontroler `BrakingFuzzyController` ([ex1/fuzzy_controller.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/fuzzy_controller.py#L7-L96))
System Mamdaniego z **2 wejściami** (`distance`, `velocity`) i **1 wyjściem** (`target_cmd`), wykres: [ex1/membership_functions.png](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/membership_functions.png).

*(Uwaga techniczna: zapisany plik PNG ma lekko starszy zbiór `velocity["slow"]` kończący się na `0.30` zamiast aktualnego `0.35` w kodzie — warto pamiętać, jeśli będziesz go pokazywać.)*

| Zmienna | Rola | Uniwersum (krok) | Term | Kształt i parametry | Rola fizyczna |
| :--- | :---: | :---: | :--- | :--- | :--- |
| `distance` | Wejście | $[0.0, 10.0]\text{ m}$ (`0.05`) | `very_close` | `trapmf([0.0, 0.0, 0.5, 1.2])` | Strefa bezwzględnego zatrzymania |
| | | | `close` | `trimf([0.6, 1.8, 3.0])` | Blisko ściany — pełzanie albo stop |
| | | | `medium` | `trimf([2.2, 4.0, 5.8])` | Strefa wczesnego zwalniania |
| | | | `far` | `trapmf([4.8, 6.2, 10.0, 10.0])` | Bezpieczna odległość — pełna moc |
| `velocity` | Wejście | $[0.0, 1.2]\text{ m/s}$ (`0.02`) | `slow` | `trapmf([0.0, 0.0, 0.15, 0.35])` | Niska prędkość |
| | | | `medium` | `trimf([0.20, 0.45, 0.70])` | Średnia prędkość |
| | | | `fast` | `trapmf([0.55, 0.75, 1.2, 1.2])` | Wysoka prędkość (pod maks. `~0.8 m/s`) |
| `target_cmd` | Wyjście | $[-1.0, 10.0]$ (`0.1`) | `stop` | `trimf([-1.0, 0.0, 1.0])` | Centroid dokładnie `0.0` |
| | | | `creep` | `trimf([0.5, 2.0, 4.0])` | Delikatne podjeżdżanie (centroid `~2.17`) |
| | | | `medium` | `trimf([3.0, 5.5, 8.0])` | Umiarkowana jazda (centroid `5.5`) |
| | | | `fast` | `trapmf([7.0, 8.5, 10.0, 10.0])` | Szybki dojazd (centroid `~8.9`) |

#### Pełna baza 12 reguł ($4 \times 3$, bez martwych stref)

| `distance` \ `velocity` | `slow` | `medium` | `fast` |
| :--- | :---: | :---: | :---: |
| **`far`** | `fast` | `fast` | `fast` |
| **`medium`** | `medium` | `medium` | **`creep`** |
| **`close`** | `creep` | **`stop`** | **`stop`** |
| **`very_close`** | **`stop`** | **`stop`** | **`stop`** |

**Sens inżynierski reguł i przebieg w czasie:**
* **Faza 1 (`d ≈ 7.2 → 5.5 m`):** aktywne `far` → niezależnie od prędkości `target_cmd ≈ 8.9` (`fast`), czołg rozpędza się do ~`0.70–0.80 m/s` (`velocity = fast`).
* **Faza 2 (`d ≈ 5.5 → 2.5 m`):** wchodzi w `medium` przy dużej prędkości (`fast`) → odpala się kluczowa reguła `medium & fast -> creep`, która wcześnie zbija komendę napędu, żeby wytracić pęd przed strefą bliską. Gdy prędkość spadnie do `medium/slow`, reguła `medium & slow/medium -> medium` łagodnie podtrzymuje dojazd.
* **Faza 3 (`d ≈ 2.5 → 1.0 m`):** w strefie `close` tylko wolny czołg (`slow`) może jeszcze pełzać (`creep`), a jeśli wpadł tu zbyt szybko (`medium` lub `fast`), natychmiast dostaje `stop`.
* **Faza 4 (`d < 1.0 m`):** `very_close` wymusza `stop` dla każdej prędkości. Gdy centroid spadnie poniżej `STOP_CMD_THRESHOLD = 0.4` (ok. `0.66 m` od ściany), `run.py` załącza hamulce `tank.stop()`.
* **Skąd takie progi:** `velocity` wyskalowano do `1.2 m/s` z plateau `fast` od `0.75 m/s`, bo pomiary w `inspect_scene.py` pokazały prędkość maksymalną `0.70–0.84 m/s`. Z kolei `very_close` ma plateau do `0.5 m` i wygasa przy `1.2 m`, co daje wygodny zapas bezpieczeństwa ponad zmierzoną drogę hamowania (`~0.10 m`).

### 4.3 Przebieg kodu [ex1/run.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex1/run.py)
1. Zmiana katalogu roboczego na `4_fis/` (aby `vrep.py` znalazł `remoteApi.dll`) i nawiązanie połączenia na `127.0.0.1:19999`.
2. Pobranie uchwytu `Proximity_sensor` oraz `vel_handle = tank.left_back_handle`, uruchomienie trybu `simx_opmode_streaming` i pauza `0.2 s`.
3. Pętla główna (10 Hz, `time.sleep(0.1)`, limit `30.0 s`):
   * odczyt prędkości liniowej w płaszczyźnie XY: $v = \sqrt{v_x^2 + v_y^2}$ (`np.linalg.norm(lin_vel[:2])`),
   * odczyt odległości z czujnika (przy `detected == False` podstawia `max_dist = 10.0`),
   * wyliczenie `cmd = controller.compute(distance=dist, velocity=speed)` (wewnątrz `np.clip` zabezpiecza przed wyjściem poza uniwersum),
   * jeśli `cmd <= 0.4` (`STOP_CMD_THRESHOLD`) → `tank.stop()`; w przeciwnym razie → `tank.forward(cmd)`,
   * warunek zakończenia: gdy przez 5 kolejnych ticków (`0.5 s`) `cmd <= 0.4`, `speed < 0.04 m/s` i `dist < 1.5 m`, program kończy z sukcesem.
4. Blok `finally` zawsze wywołuje `tank.stop()` i `vrep.simxFinish(clientID)`.

**Wynik działania:** czołg płynnie przyspiesza z `~7.2 m`, stopniowo zwalnia przez strefy `medium` i `close`, delikatnie podjeżdża poniżej `1.0 m` i zatrzymuje się bezpiecznie **`0.66 m` przed ścianą** (`v = 0.01 m/s`, bez kolizji).

---

## 5. Zadanie 2 (`4_fis/ex2`): Parkowanie prostopadłe i równoległe

### 5.1 Dlaczego architektura wieloetapowa / hierarchiczna zamiast jednego płaskiego FIS?
To jedno z najważniejszych pytań na obronie. Istnieją **dwa fundamentalne powody teoretyczne**:
1. **Klątwa wymiarowości (*curse of dimensionality* / eksplozja reguł):** czołg ma 8 czujników. Gdyby zbudować jeden płaski FIS z 8 wejściami po zaledwie 3 termy na każde, pełna tabela reguł liczyłaby $3^8 = \mathbf{6\,561}$ reguł (dla 4 termów aż $4^8 = \mathbf{65\,536}$!). Strojenie takiego systemu jest nierealistyczne, a inferencja w `scikit-fuzzy` byłaby zbyt wolna w pętli czasu rzeczywistego.
2. **Brak pamięci stanu w czystym FIS (problem aliasingu percepcyjnego):** klasyczny Mamdani FIS jest funkcją bezstanową $u(t) = f(s(t))$. Podczas parkowania (zwłaszcza równoległego: najpierw obrót w prawo `-90°`, wjazd w lukę, potem obrót w lewo `+90°` i wyśrodkowanie) różne etapy manewru potrafią dawać bardzo podobne lokalne odczyty czujników, a mimo to wymagają przeciwnej akcji.

Dlatego zadanie rozbito na **3 czytelne etapy manewru** i **6 wyspecjalizowanych klas kontrolerów (7 bloków Mamdani FIS)**, przy czym **każda komenda ruchu silników** (jazda przód/tył, obrót w miejscu, skręt różnicowy) pochodzi bezpośrednio z wyjścia FIS zasilanego wyłącznie realnymi odczytami czujników odległości (bez GPS `simxGetObjectPosition`, bez sztucznych stałych „dummy inputs” i bez boolowskich flag stref).

### 5.2 Przebieg obu manewrów w [ex2/run.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/run.py)

```mermaid
flowchart TD
    START["Start: python 4_fis/ex2/run.py --spot left | right"] --> S1

    subgraph LEFT["--spot left (Parkowanie prostopadłe w lewo)"]
        S1["Step 1: step1_approach (target_ne=1.48)<br/>ApproachFuzzyController(NW, NE)"] --> L2["Step 2: step2_turn_left<br/>LeftTurnFuzzyController(SE, EN, WN)<br/>obrót +90° w lewo"]
        L2 --> L3["Step 3: enter_bay_fuzzy (depth_mode='front')<br/>BayEntryFuzzyController(WN, EN, rear, min(NE,NW))<br/>wjazd, centrowanie i stop"]
    end

    subgraph RIGHT["--spot right (Parkowanie równoległe w prawo)"]
        R1["Step 1: step1_approach (target_ne=1.22)<br/>ApproachFuzzyController(NW, NE)"] --> R2A["Step 2a: RightTurnFuzzyController(ES, NW)<br/>obrót -90° w prawo"]
        R2A --> R2B["Step 2b: enter_bay_fuzzy (depth_mode='rear_ref')<br/>BayEntryFuzzyController(WN, EN, rear, min(SE,SW))<br/>wjazd prostopadły w lukę"]
        R2B --> R3A["Step 3a: ParallelHeadingFuzzyController<br/>(max(NE,NW), min(SE,SW), NE-NW)<br/>obrót +90° równolegle do pasa"]
        R3A --> R3B["Step 3b: ParallelAlignFuzzyController(front - rear)<br/>wyśrodkowanie przód–tył między autami"]
    end
```

---

### 5.3 Szczegółowy opis wszystkich 6 kontrolerów rozmytych ([ex2/fuzzy_controller.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/fuzzy_controller.py))

#### 1) `ApproachFuzzyController` ([L32-L91](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/fuzzy_controller.py#L32-L91), wykres: [approach_mf.png](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/approach_mf.png))
* **Zadanie:** Dojazd alejką naprzód i płynne zatrzymanie dokładnie naprzeciwko wybranego miejsca parkingowego (wspólny dla obu miejsc, różni się tylko parametrem `target_ne`: **`1.48 m`** dla lewego, **`1.22 m`** dla prawego).
* **Logika fizyczna:** Dopóki po lewej stoją zaparkowane auta, przednio-lewy czujnik `NW` jest zablokowany (`~2.7–3.6 m`), więc czołg jedzie stałą prędkością `medium`. Gdy `NW` otwiera się na lukę (`5.0 m`), odległość referencyjna `NE` do górnego auta po prawej płynnie wyhamowuje czołg do zera w punkcie `t = target_ne`.

| Zmienna | Uniwersum | Termy i funkcje przynależności |
| :--- | :---: | :--- |
| `nw_dist` (wej.) | $[0, 5]$ (`101` pkt) | `blocked`: `trapmf([0, 0, 3.6, 4.3])`<br/>`open`: `trapmf([3.9, 4.5, 5.0, 5.0])` |
| `ne_dist` (wej.) | $[0, 5]$ (`251` pkt) | `at_spot`: `trapmf([0, 0, t+0.05, t+0.13])`<br/>`close`: `trimf([t+0.09, t+0.35, t+0.80])`<br/>`far`: `trapmf([t+0.55, t+1.00, 5.0, 5.0])` |
| `forward_speed` (wyj.) | $[-1, 5.5]$ (`131` pkt) | `stop`: `trimf([-1.0, 0.0, 1.0])`<br/>`slow`: `trimf([0.6, 2.0, 3.4])`<br/>`medium`: `trapmf([2.8, 4.2, 5.5, 5.5])` |

* **Reguły (4):**
  1. `nw["blocked"]` → `medium`
  2. `nw["open"] & ne["far"]` → `medium`
  3. `nw["open"] & ne["close"]` → `slow`
  4. `nw["open"] & ne["at_spot"]` → `stop`
* **Jak działa krok po kroku i skąd takie liczby:**
  * *Krok 1 (jazda wzdłuż rzędu aut):* `NW` widzi auta po lewej (`2.67–3.63 m` → w 100% `blocked`, bo plateau kończy się na `3.6 m`, a `open` zaczyna się dopiero od `3.9 m`). Odpala się wyłącznie reguła 1 → stałe `FWD(4.46)` (centroid `medium`). Nawet jeśli `NE` w tym czasie wynosi `1.40 m` (bo mija wcześniejsze auto po prawej!), reguła `at_spot` NIE odpala, bo wymaga `nw["open"]`!
  * *Krok 2 (wejście na wysokość luki):* `NW` nagle przeskakuje z `~2.88 m` na `5.00 m` (`open = 1.0`), a `NE` widzi już górne auto po prawej z `~2.22 m` (`far/close`). Komenda płynnie maleje przez strefę nakładania `far`→`close`: `3.87 → 3.21 → 2.64 → 2.00` (`slow`).
  * *Krok 3 (precyzyjne zatrzymanie):* gdy `NE` zbliża się do `target_ne + 0.13 m` (`1.61 m` dla lewego, `1.35 m` dla prawego), nakładają się `close` i `at_spot`, więc komenda spada płynnie `1.89 → 1.34 → 0.95 → 0.54 → 0.00` (`STOP`). Celowo ustawiono `at_spot` o `+0.05..+0.13 m` wcześniej niż nominalny cel, aby skompensować krótki wybieg bezwładności czołgu (w logu zatrzymuje się na `1.58 m` i `1.31 m`).
  * *Dlaczego `target_ne = 1.48` vs `1.22`?* Prawe miejsce równoległe jest przesunięte o `~26 cm` dalej w głąb alejki (w stronę górnego auta po prawej) niż środek lewej zatoki prostopadłej.

---

#### 2) `LeftTurnFuzzyController` ([L94-L171](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/fuzzy_controller.py#L94-L171), wykres: [left_turn_mf.png](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/left_turn_mf.png))
* **Zadanie:** Obrót w miejscu o `+90°` w lewo tak, aby ustawić czołg prosto w wlot lewej zatoki prostopadłej.
* **Dlaczego jest jednokierunkowy (tylko w lewo + `stop`) i 3-wejściowy?**
  * Dwukierunkowy obrót na samej różnicy `EN - WN` wpadał w oscylacje (*limit cycle*), bo przy 90° czujniki `EN` i `WN` celują w same krawędzie sąsiednich aut i skaczą skokowo między `~2.2 m` a `5.0 m`.
  * Jednokierunkowe wyjście `[-1.0, 4.0]` całkowicie eliminuje oscylacje.
  * Z kolei 3 wejścia `(se_dist, en_dist, side_diff)` uodparniają obrót na lekki poślizg gąsienic w stronę wschodnią podczas obrotu: `se_dist` pilnuje fazy szybkiego obrotu (`0°–65°`), szerokie `en_dist["detected"]` (do `3.35 m`) wykrywa górne auto przy 90° nawet przy poślizgu, a `side_diff = min(EN, 3.5) - min(WN, 3.5)` zapobiega przedwczesnemu zatrzymaniu tuż po otwarciu `SE` (gdy `EN > WN`, czyli `under_rotated`).

| Zmienna | Uniwersum | Termy i funkcje przynależności |
| :--- | :---: | :--- |
| `se_dist` (wej.) | $[0, 5]$ (`101` pkt) | `blocked`: `trapmf([0, 0, 1.65, 1.85])`<br/>`open`: `trapmf([1.78, 1.90, 5.0, 5.0])` |
| `en_dist` (wej.) | $[0, 5]$ (`101` pkt) | `detected`: `trapmf([0, 0, 3.05, 3.35])`<br/>`open`: `trapmf([3.20, 3.60, 5.0, 5.0])` |
| `side_diff` (wej.) | $[-3.5, 3.5]$ (`141` pkt) | `aligned_or_past`: `trapmf([-3.5, -3.5, -0.02, 0.06])`<br/>`under_rotated`: `trapmf([0.01, 0.12, 3.5, 3.5])` |
| `turn_cmd` (wyj.) | $[-1, 4]$ (`101` pkt) | `stop`: `trimf([-0.35, 0.0, 0.35])`<br/>`slow_left`: `trimf([0.9, 1.8, 2.5])` *(centroid `1.73`)*<br/>`fast_left`: `trapmf([2.1, 2.9, 4.0, 4.0])` *(centroid `3.23`)* |

* **Reguły (4):**
  1. `se["blocked"]` → `fast_left`
  2. `se["open"] & en["open"]` → `slow_left`
  3. `se["open"] & en["detected"] & sd["under_rotated"]` → `slow_left`
  4. `se["open"] & en["detected"] & sd["aligned_or_past"]` → `stop`
* **Jak działa krok po kroku i skąd takie liczby:**
  * *Krok 1 (`0° → ~65°`):* tylno-prawy czujnik `SE` widzi auta po prawej (`1.27–1.62 m`, poniżej `1.65 m` → w 100% `blocked`). Reguła 1 daje szybki obrót `TURN_L(3.23)`, ignorując przejściowe wartości `EN` i `WN`.
  * *Krok 2 (`~65° → 89°`):* `SE` mija krawędź auta i przeskakuje na `5.00 m` (później spada do `1.93–2.21 m`, ale zawsze powyżej progu `open = 1.90 m`). `EN` patrzy teraz wzdłuż otwartej ulicy (`3.18 → 5.00 m` → `en["open"]`), więc reguła 2 zwalnia obrót do precyzyjnego `TURN_L(1.73)`. Jeśli tuż na granicy otwarcia `SE` czujnik `EN` miałby chwilowo np. `2.58 m` (jak przy lekkim poślizgu), to `WN` ma wtedy `2.35 m`, więc `side_diff = +0.23` (`under_rotated`) i reguła 3 nadal utrzymuje `slow_left` zamiast przedwcześnie stanąć.
  * *Krok 3 (`~90°`):* `EN` trafia w górne auto flankujące zatokę (`~2.21 m` przy ciasnym obrocie lub `~2.76 m` przy poślizgu — oba mieszczą się w `detected ≤ 3.05 m`), podczas gdy `WN` otwiera się na ulicę (`5.00 m` przycięte do `side_cap = 3.5`). Daje to `side_diff = -1.29` (`aligned_or_past`), odpala się reguła 4 → `STOP (0.00)` na pierwszym przejściu!
  * *Dlaczego między `stop` (`±0.35`) a `slow_left` (`0.9..2.5`) jest przerwa?* Przy obrocie w miejscu na gąsienicach w CoppeliaSim występuje duże tarcie poprzeczne — komendy obrotu poniżej `~1.0` praktycznie nie ruszają czołgu (stoi w miejscu). Dlatego `slow_left` ma centroid **`1.73`**, który pewnie pokonuje tarcie, a jednocześnie pozwala zatrzymać się w 1–2 ticki bez przeregulowania.

---

#### 3) `RightTurnFuzzyController` ([L174-L231](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/fuzzy_controller.py#L174-L231), wykres: [right_turn_mf.png](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/right_turn_mf.png))
* **Zadanie:** Obrót w miejscu o `-90°` w prawo w kierunku wlotu prawej luki równoległej.
* **Logika fizyczna:** Tylno-prawy czujnik boczny `ES` jest zablokowany przez dolne auto R2 przez pierwsze `~55°` obrotu. Po jego otwarciu wzdłuż ulicy przednio-lewy czujnik `NW` zamiata po górnym aucie R3 (`blocked`), zwalnia na krawędzi (`clearing`), a gdy otwiera się w głąb luki (`open` $\ge 3.5\text{ m}$), kontroler daje `stop`.

| Zmienna | Uniwersum | Termy i funkcje przynależności |
| :--- | :---: | :--- |
| `es_dist` (wej.) | $[0, 5]$ (`101` pkt) | `blocked`: `trapmf([0, 0, 1.70, 1.95])`<br/>`open`: `trapmf([1.80, 2.10, 5.0, 5.0])` |
| `nw_dist` (wej.) | $[0, 5]$ (`101` pkt) | `blocked`: `trapmf([0, 0, 2.2, 2.7])`<br/>`clearing`: `trimf([2.4, 2.95, 3.5])`<br/>`open`: `trapmf([3.2, 3.5, 5.0, 5.0])` |
| `turn_cmd` (wyj.) | $[-4, 1]$ (`101` pkt) | `fast_right`: `trapmf([-4.0, -4.0, -2.9, -2.1])`<br/>`slow_right`: `trimf([-2.5, -1.8, -0.9])`<br/>`stop`: `trimf([-0.35, 0.0, 0.35])` |

* **Reguły (4):**
  1. `es["blocked"]` → `fast_right`
  2. `es["open"] & nw["blocked"]` → `fast_right`
  3. `es["open"] & nw["clearing"]` → `slow_right`
  4. `es["open"] & nw["open"]` → `stop`
* **Jak działa krok po kroku i skąd takie liczby:**
  * *Dlaczego nie można sterować samym `NW`?* Na samym początku obrotu (`0°`) `NW` też wynosi `5.00 m` (patrzy w otwartą lewą zatokę!), więc bez bramki `es_dist` czołg natychmiast by się zatrzymał w miejscu!
  * *Krok 1 (`0° → ~55°`):* `ES` widzi dolne prawe auto R2 (`1.41–1.83 m`, strefa `blocked`), więc reguła 1 wymusza `fast_right (-3.23)`, dopóki `NW` nie obróci się na tyle, by złapać auto R3 (`NW` spada z `5.00` do `1.43–2.00 m`).
  * *Krok 2 (`~55° → ~88°`):* `ES` otwiera się wzdłuż ulicy (`2.54 → 5.00 m`, `open = 1.0`), ale `NW` wciąż widzi bok auta R3 (`1.63–2.01 m`, `blocked`), więc reguła 2 utrzymuje `fast_right`. Gdy `NW` zaczyna schodzić z krawędzi R3 (`2.4–3.5 m`, `clearing`), reguła 3 zwalnia obrót do `slow_right (-1.73)`.
  * *Krok 3 (`~-90°`):* `NW` przeskakuje na `5.00 m` (`open = 1.0` — patrzy prosto w pustą wschodnią lukę!), `ES` pozostaje `open` (`2.47–5.00 m`), odpala się reguła 4 → `STOP` na pierwszym przejściu bez oscylacji.

---

#### 4) `BayEntryFuzzyController` ([L234-L401](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/fuzzy_controller.py#L234-L401), wykres: [bay_entry_mf.png](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/bay_entry_mf.png))
* **Zadanie:** Wjazd przodem w zatokę (lewą) lub w lukę (prawą), utrzymywanie środka między sąsiednimi autami (korekta różnicowa) oraz zatrzymanie na docelowej głębokości.
* **Dlaczego 2 oddzielne pod-systemy (`speed_sim` i `steer_sim`) w jednej klasie?**
  Rozdzielenie sterowania wzdłużnego (3 wejścia → `forward_speed`, 6 reguł) i poprzecznego (3 wejścia → `steer`, 6 reguł) redukuje bazę reguł z potencjalnych $2^6+$ kombinacji do zaledwie **12 czytelnych reguł**, a w `run.py` obie wartości są składane w napęd różnicowy: `left = fwd - steer`, `right = fwd + steer`.

##### Pod-system 4a: Prędkość i zatrzymanie na głębokości (`speed_sim`)
Parametry konfiguracyjne: `d_in = inside_dist`, `c_th = clear_thresh`, `overshoot_guard`.
* `front_side_dist = min(WN, EN)` ∈ $[0, 5]$:
  * `inside`: `trapmf([0, 0, min(2.0, d_in+0.55), min(2.6, d_in+1.15)])`
  * `outside`: `trapmf([min(2.2, d_in+0.65), min(2.8, d_in+1.35), 5.0, 5.0])`
* `rear_side_dist` (odfiltrowane medianą z `ES`/`WS`) ∈ $[0, 5]$:
  * `inside`: `trapmf([0, 0, d_in, d_in+0.25])`
  * `entering`: `trimf([d_in+0.02, d_in+0.55, d_in+1.25])`
  * `outside`: `trapmf([d_in+0.85, d_in+1.45, 5.0, 5.0])`
* `depth_clearance` (czujnik pełnej głębokości: dla lewej zatoki `min(NE, NW)`, dla prawej luki mediana z `min(SE, SW)`) ∈ $[0, 5]$:
  * `blocked`: `trapmf([0, 0, c_th-0.6, c_th-0.05])`
  * `clear`: `trapmf([c_th-0.3, c_th, 5.0, 5.0])`
* `forward_speed` (wyjście) ∈ $[-1, 4]$:
  * `stop`: `trimf([-1.0, 0.0, 1.0])`, `slow`: `trimf([0.5, 1.6, 2.7])`, `medium`: `trapmf([2.2, 3.0, 4.0, 4.0])`

* **Reguły `speed_sim` (6):**
  1. `rs["outside"] & fs["outside"]` → `medium` *(dojazd do wlotu)*
  2. `rs["outside"] & fs["inside"]` → `slow` *(przód już w zatoce — zwolnij)*
  3. `rs["entering"]` → `slow` *(tył wchodzi między auta)*
  4. `rs["inside"] & dc["clear"]` → `stop` *(tył w zatoce ORAZ osiągnięta pełna głębokość → stop!)*
  5. `rs["inside"] & dc["blocked"] & fs["inside"]` → `slow` *(jeszcze trochę głębiej)*
  6. `rs["inside"] & dc["blocked"] & fs["outside"]` → `stop` (jeśli `overshoot_guard=True` — lewa otwarta zatoka, przód wyjechał z drugiej strony!) lub `slow` (`overshoot_guard=False` — prawa luka).
* **Jak działa `speed_sim` krok po kroku:**
  * *Dojazd:* dopóki ani przód (`min(WN, EN)`), ani tył (`rear_side_dist`) nie weszły między sąsiednie auta, reguła 1 jedzie z prędkością `medium (~3.25)`.
  * *Wjazd przodem:* gdy przedni bok (`fs`) schodzi w okolice `d_in + 0.55` (`~1.23 m` dla lewej zatoki), reguła 2 płynnie redukuje prędkość do `slow (1.60)`. Następnie tył wchodzi w strefę `entering` (reguła 3 utrzymuje `slow`).
  * *Dociągnięcie na pełną głębokość:* gdy tył jest już między autami (`rs["inside"]`, czyli `≤ 0.68 m` w lewej zatoce lub `≤ 0.95 m` w prawej), sam ten fakt jeszcze nie wystarcza — czołg stałby lekko „wystając” na ulicę. Reguła 5 każe mu pełzać (`slow`), dopóki `depth_clearance` nie osiągnie `clear_thresh`:
    * w lewej zatoce: oba przednie czujniki `NE` i `NW` miną końce sąsiednich aut (`min(NE, NW) = 5.00 ≥ 3.00 m`) → reguła 4 daje `STOP`;
    * w prawej luce: odległość tyłu od rzędu aut po przeciwnej stronie ulicy (`min(SE, SW)`) przekroczy `3.36 m` → reguła 4 daje `STOP`.
  * *Zabezpieczenie `overshoot_guard` (reguła 6):* gdyby w lewej (otwartej z tyłu) zatoce z jakiegoś powodu `dc` nie odczytało `clear`, a przód czołgu już wyjechałby z drugiej strony aut (`fs["outside"]` przy `rs["inside"]`), reguła 6 awaryjnie zatrzymuje czołg, żeby nie przejechał zatoki na wylot.

##### Pod-system 4b: Centrowanie boczne i ochrona antykolizyjna (`steer_sim`)
* `side_diff = WN - EN` ∈ $[-2.5, 2.5]$ (ujemne = bliżej lewego auta → skręć w prawo; dodatnie = bliżej prawego → skręć w lewo):
  * `much_closer_left`: `trapmf([-2.5, -2.5, -0.7, -0.35])`
  * `closer_left`: `trimf([-0.55, -0.22, -0.05])`
  * `centered`: `trimf([-0.12, 0.0, 0.12])`
  * `closer_right`: `trimf([0.05, 0.22, 0.55])`
  * `much_closer_right`: `trapmf([0.35, 0.7, 2.5, 2.5])`
* `min_side = min(WN, EN)` ∈ $[0, 5]$ (strażnik kolizji):
  * `danger_close`: `trapmf([0, 0, 0.40, 0.58])`
  * `safe`: `trapmf([0.45, 0.65, 5.0, 5.0])`
* `max_side = max(WN, EN)` ∈ $[0, 5]$ (bramka aktywacji centrowania z progiem `st = side_thresh`):
  * `both_in_bay`: `trapmf([0, 0, st-0.15, st+0.15])`
  * `outside_bay`: `trapmf([st-0.05, st+0.25, 5.0, 5.0])`
* `steer` (wyjście) ∈ $[-1.1, 1.1]$:
  * `hard_right`: `trapmf([-1.1, -1.1, -0.80, -0.45])`, `right`: `trimf([-0.60, -0.32, -0.05])`, `straight`: `trimf([-0.12, 0.0, 0.12])`, `left`: `trimf([0.05, 0.32, 0.60])`, `hard_left`: `trapmf([0.45, 0.80, 1.1, 1.1])`.

* **Reguły `steer_sim` (6):**
  Definiujemy warunek aktywacji `engaged = mx["both_in_bay"] | mn["danger_close"]`:
  1–5. `engaged & sd[term]` → odpowiadający `steer` (`hard_right`, `right`, `straight`, `left`, `hard_left`)
  6. `mx["outside_bay"] & mn["safe"]` → `straight` *(poza zatoką jedź prosto, nie reaguj na asymetrię narożników)*
* **Dlaczego potrzebne jest bramkowanie `engaged` (`both_in_bay | danger_close`)?**
  Zanim czołg wjedzie między auta, jeden z bocznych czujników często widzi jeszcze pustą ulicę (`5.0 m`), a drugi już łapie narożnik auta (`2.1 m`). Bez `max_side["both_in_bay"]` zwykły regulator `WN - EN` od razu skręciłby maksymalnie (`±0.85`) jeszcze przed wlotem i wbił czołg w sąsiednie auto! Dopiero gdy **oba** boki są w zatoce (`max(WN, EN) ≤ side_thresh`) albo któryś bok niebezpiecznie się zbliży (`min(WN, EN) ≤ 0.58 m`), aktywuje się płynna korekta (`±0.32` lub `±0.85`). Maksymalna wartość `steer` jest ograniczona do `1.1`, więc przy `fwd = 1.60` żadna gąsienica nie cofa się w miejscu (`1.60 - 1.10 = 0.50 > 0`) — skręt pozostaje płynnym łukiem naprzód.

> **Ważne na obronę — dlaczego przy wjeździe w PRAWE miejsce w [logs_right.md](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/logs_right.md#L210-L301) jest cały czas `STEER=-0.00`?**
> Prawa luka równoległa jest szeroka (`WN ≈ 1.5 m`, `EN ≈ 0.68 m`), a czołg celowo wjeżdża w nią bliżej dolnego auta R2 i dopiero w Step 3 obraca się równolegle. Dlatego dla prawej luki ustawiono `side_thresh=0.55` (`both_in_bay` wymagałoby obu boków `< 0.70 m`, więc zwykłe centrowanie nie skręca czołgu podczas wjazdu prostopadłego), a `danger_close` (`< 0.58 m`) pozostaje aktywne jako **zabezpieczenie antykolizyjne** — w logu bliższy bok zszedł tylko do `0.68 m`, więc korekta nie była potrzebna.

##### Różnice konfiguracji `enter_bay_fuzzy` dla obu miejsc ([ex2/run.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/run.py#L279-L289), [L334-L344](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/run.py#L334-L344))

| Parametr | Lewe miejsce (prostopadłe) | Prawe miejsce (równoległe) | Uzasadnienie |
| :--- | :---: | :---: | :--- |
| `inside_dist` | `0.68 m` | `0.95 m` | Wąska zatoka vs szersza luka równoległa |
| `clear_thresh` | `3.00 m` | `3.36 m` | Otwarcie przodu za autami vs dystans tyłem od lewego rzędu aut |
| `side_thresh` | `1.15 m` | `0.55 m` | Aktywne centrowanie w wąskiej zatoce vs tylko strażnik kolizji w luce |
| `depth_mode` | `"front"` (`min(NE, NW)`) | `"rear_ref"` (mediana `min(SE, SW)`) | W lewej zatoce przód wychodzi za krawędź aut; w prawej głębokość mierzymy od aut za plecami |
| `overshoot_guard` | `True` | `False` | Lewa zatoka jest otwarta od tyłu — chroni przed wyjechaniem na wylot |

---

#### 5) `ParallelHeadingFuzzyController` ([L404-L473](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/fuzzy_controller.py#L404-L473), wykres: [parallel_heading_mf.png](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/parallel_heading_mf.png))
* **Zadanie (Step 3a prawego miejsca):** Obrót o `+90°` w lewo wewnątrz prawej luki, aby ustawić czołg równolegle do pasa między autem z przodu (R3) a autem z tyłu (R2).

| Zmienna | Uniwersum | Termy i funkcje przynależności |
| :--- | :---: | :--- |
| `front_max = max(NE, NW)` | $[0, 5]$ | `close`: `trapmf([0, 0, 2.3, 2.7])`, `open`: `trapmf([2.4, 2.9, 5.0, 5.0])` |
| `rear_min = min(SE, SW)` | $[0, 5]$ | `close`: `trapmf([0, 0, 2.2, 2.6])`, `open`: `trapmf([2.3, 2.8, 5.0, 5.0])` |
| `front_diff = NE - NW` | $[-2.5, 2.5]$ | `much_left`: `trapmf([-2.5, -2.5, -0.70, -0.28])`<br/>`slightly_left`: `trimf([-0.45, -0.20, -0.06])`<br/>`aligned`: `trimf([-0.14, 0.0, 0.14])`<br/>`slightly_right`: `trimf([0.06, 0.20, 0.45])`<br/>`much_right`: `trapmf([0.28, 0.70, 2.5, 2.5])` |
| `turn_cmd` (wyj.) | $[-4, 4]$ | `fast_right`: `trapmf([-4.0, -4.0, -2.9, -2.1])`, `slow_right`: `trimf([-2.5, -1.8, -0.9])`<br/>`stop`: `trimf([-0.35, 0.0, 0.35])`<br/>`slow_left`: `trimf([0.9, 1.8, 2.5])`, `fast_left`: `trapmf([2.1, 2.9, 4.0, 4.0])` |

* **Reguły (7):**
  1. `fm["open"]` → `fast_left`
  2. `fm["close"] & rm["open"]` → `slow_left`
  3–7. `fm["close"] & rm["close"] & fd[much_right | slightly_right | aligned | slightly_left | much_left]` → `fast_left | slow_left | stop | slow_right | fast_right`
* **Jak działa krok po kroku i dlaczego `max(NE, NW)` z przodu, a `min(SE, SW)` z tyłu?**
  * *Dlaczego `max` z przodu?* Aby bezpiecznie wyrównywać kąt przez `NE - NW`, **OBA** przednie czujniki muszą jednocześnie widzieć zderzak auta R3 (jeśli tylko `NW` go widzi, a `NE` wciąż wynosi `5.00`, to `max(NE, NW) = 5.00` = `open`, więc czołg nie przechodzi jeszcze do precyzyjnego wyrównywania — nadal kręci szybko `TURN_L(3.23)`).
  * *Dlaczego `min` z tyłu?* Z tyłu wystarczy, aby **co najmniej jeden** czujnik (`SE` albo `SW`) potwierdził obecność tylnego auta R2 (`< 2.2 m`), co gwarantuje, że czołg jest obrócony w stronę północną, a nie np. zahaczył przypadkiem narożnikiem o inne auto.
  * *Przebieg z [logs_right.md](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/logs_right.md#L305-L373):* na starcie `NE=5.00, NW=5.00` → reguła 1 (`TURN_L(3.23)`). W połowie obrotu `NW` łapie R3 (`1.34 m`), ale `NE` wciąż `5.00` (`max=5.00` → dalej `TURN_L(3.23)`). Na L361 w końcu **oba** czujniki łapią R3 (`NE=0.98, NW=0.85`, tył `SE=1.44, SW=1.26` też `close`) → odpalają się reguły 3–7 (`diff=+0.13 → TURN_L(1.60)`), które w kilku krokach sprowadzają różnicę do **`NE=0.78, NW=0.78` (`diff = 0.00`) → `STOP`**!

---

#### 6) `ParallelAlignFuzzyController` ([L476-L529](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/fuzzy_controller.py#L476-L529), wykres: [parallel_align_mf.png](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/parallel_align_mf.png))
* **Zadanie (Step 3b prawego miejsca):** Wyśrodkowanie wzdłużne (przód–tył) dokładnie w połowie między autem z przodu (`front = min(NE, NW)`) a autem z tyłu (`rear = min(SE, SW)`).

| Zmienna | Uniwersum | Termy i funkcje przynależności |
| :--- | :---: | :--- |
| `fb_diff = front - rear` | $[-2.5, 2.5]$ | `rear_much_more`: `trapmf([-2.5, -2.5, -0.7, -0.3])`<br/>`rear_more`: `trimf([-0.50, -0.24, -0.07])`<br/>`balanced`: `trimf([-0.14, 0.0, 0.14])`<br/>`front_more`: `trimf([0.07, 0.24, 0.50])`<br/>`front_much_more`: `trapmf([0.3, 0.7, 2.5, 2.5])` |
| `move_cmd` (wyj.) | $[-4, 4]$ | `backward`: `trapmf([-4.0, -4.0, -2.5, -1.5])`<br/>`slow_backward`: `trimf([-2.0, -1.0, -0.1])`<br/>`stop`: `trimf([-0.4, 0.0, 0.4])`<br/>`slow_forward`: `trimf([0.1, 1.0, 2.0])`<br/>`forward`: `trapmf([1.5, 2.5, 4.0, 4.0])` |

* **Reguły (5):** bezpośrednie mapowanie 1:1 (`rear_much_more -> backward`, `rear_more -> slow_backward`, `balanced -> stop`, `front_more -> slow_forward`, `front_much_more -> forward`).
* **Jak działa krok po kroku i dlaczego tu `slow_forward/backward` zaczyna się już od `±0.1` (bez przerwy jak w kontrolerach obrotu)?**
  * W przeciwieństwie do obrotu w miejscu (gdzie gąsienice ślizgają się bokiem po podłożu z ogromnym tarciem), jazda **prosto przód/tył** ma bardzo małe opory toczenia — czołg płynnie pełza nawet przy małej komendzie `0.6–1.0`. Dlatego w `ParallelAlignFuzzyController` zbiory `slow_forward` (`[0.1, 1.0, 2.0]`) i `slow_backward` (`[-2.0, -1.0, -0.1]`) płynnie nakładają się na `stop` (`[-0.4, 0.0, 0.4]`).
  * W [logs_right.md](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/logs_right.md#L374-L396) po obrocie czołg stoi bliżej przedniego auta (`F=0.78, R=1.32, diff=-0.54` → `rear_much_more` + `rear_more`) → cofa płynnie: `BWD(2.89) → BWD(2.11) → BWD(1.31) → BWD(1.03) → BWD(0.67) → STOP` dokładnie przy `F=1.04 m, R=1.07 m` (`diff = -0.03 m`).
  * Użycie `min(NE, NW)` i `min(SE, SW)` jest konserwatywne pod kątem bezpieczeństwa — zawsze mierzy dystans do **najbliższego** narożnika sąsiedniego auta.

---

### 5.4 Preprocessing sygnałów i stabilizacja w [ex2/run.py](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/run.py)
* **Filtry medianowe (`collections.deque`):** krótkie okna 3-próbkowe (`rear_window`, `se_window`, `en_window`, `wn_window`, `es_window`) i 5-próbkowe (`depth_window` z odrzucaniem chwilowych zaników `5.0`) eliminują jednoklatkowe „szpilki” z nadkoli i krawędzi karoserii bez zniekształcania trendu.
* **Warunki przejścia między etapami:** aby chwilowy pojedynczy tick `STOP` nie przerwał manewru w trakcie ruchu, wymagane jest ustabilizowanie komendy `abs(cmd) <= STOP_TOL` (`0.35`) przez **`3–4` kolejne ticki** (`0.3–0.4 s`), a między etapami następuje `tank.stop()` + `time.sleep(0.3)` na wygaszenie bezwładności.
* **Zabezpieczenie czasowe (timeout):** każda pętla ma bezpiecznik czasowy (`15–25 s`) i blok `finally` zatrzymujący czołg oraz zamykający połączenie V-REP.

### 5.5 Obserwowane wyniki z rzeczywistych logów
1. **Parkowanie w lewo ([ex2/logs_left.md](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/logs_left.md)):**
   * Step 1 (`approach`): płynne wyhamowanie z `FWD(4.46)` → `FWD(2.00)` → `STOP` na `NE = 1.58 m`.
   * Step 2 (`turn_L`): szybki obrót `3.23`, po otwarciu `SE` płynne zwolnienie do `1.73`, czyste zatrzymanie na pierwszym przejściu bez oscylacji (`SE=1.93, EN=2.18, NE=1.76, NW=1.77 -> STOP`, 3 ticki).
   * Step 3 (`entry`): aktywne centrowanie boczne wewnątrz zatoki (`STEER` w zakresie `±0.32`), zatrzymanie na pełnej głębokości: **`WN = 0.46 m`, `EN = 0.55 m`** (różnica tylko 9 cm!), `NE = 5.00, NW = 5.00, rs = 0.55 m`.
2. **Parkowanie w prawo ([ex2/logs_right.md](file:///e:/Repositories/introduction-to-ai/4_fis/ex2/logs_right.md)):**
   * Step 1 (`approach`): czyste zatrzymanie na `NE = 1.31 m`.
   * Step 2a (`turn_R`): płynny obrót `-90°` i zatrzymanie na pierwszym przejściu (`ES=2.47, NW=5.00 -> STOP`).
   * Step 2b (`entry`): wjazd w głąb luki (`FWD=1.60` → `0.53` → `STOP`), zatrzymanie przy `rs = 0.83 m`, `dc = 3.35 m`.
   * Step 3a (`head`): obrót `+90°` i perfekcyjne wyrównanie równoległe do przedniego auta: **`NE = 0.78 m`, `NW = 0.78 m`** (`diff = 0.00 m`!).
   * Step 3b (`center`): płynne cofanie (`BWD(2.89)` → `BWD(0.67)` → `STOP`) do idealnego środka: **przód `1.04 m`, tył `1.07 m`** (różnica zaledwie **3 cm**!).

---

## 6. Podział odpowiedzialności: co jest rozmyte, a co ostre?

Warto jasno rozumieć granicę między logiką rozmytą a warstwą wykonawczą — prowadzący bardzo często o to pytają:

| Warstwa | Co realizuje | Rozmyta (FIS) czy ostra (Python)? | Dlaczego? |
| :--- | :--- | :---: | :--- |
| **Generowanie komend napędu** | Prędkość jazdy przód/tył, prędkość obrotu, skręt różnicowy | **100% FIS (`scikit-fuzzy`)** | Ciągłe, płynne, odporne na szum sterowanie na bazie reguł lingwistycznych |
| **Wewnętrzne bramkowanie w ramach etapu** | Np. „czy `NW` już widzi lukę”, „czy `SE` się otworzyło”, „czy oba boki są w zatoce” | **FIS (*fuzzy gating*)** | Zrealizowane trapezami `blocked`/`open` bezpośrednio w regułach zamiast flag `bool` |
| **Przełączanie faz manewru** | Kolejność Step 1 → Step 2 → Step 3, licznik `3–4` ticków `STOP`, pauza `0.3 s` | **Ostra maszyna stanów** | Czysty Mamdani FIS jest bezstanowy; unika eksplozji reguł ($3^8$) i aliasingu percepcyjnego |
| **Odszumianie i warstwa API** | Filtr medianowy `deque`, obsługa `detected==False`, próg `tank.stop()` | **Ostra warstwa sygnałowa / API** | Wymuszone przez szum nadkoli i dyskretny hamulec `side_handles` w `tank.py` |
| **Wybór miejsca (`left`/`right`)** | Flaga CLI `--spot` | **Parametr użytkownika** | Czujniki zbliżeniowe nie wykrywają koloru oznaczonej podłogi, tylko bryły aut |

*(Dodatek na pytanie „czy da się pójść jeszcze dalej w rozmytość?”: dla lewego parkowania można zastąpić 3 fazy jednym 2-wyjściowym FIS `(forward, turn)` skręcającym po płynnym łuku, a dla równoległego zastąpić sztywne przełączanie faz nadrzędnym kontrolerem rozmytym — tzw. **Fuzzy Finite State Machine / behavior blending** — oraz scalić `speed_sim` i `steer_sim` w jedno 2-wyjściowe `ControlSystem`.)*

---

## 7. Szybka ściągawka — najczęstsze pytania na obronę (Q&A)

1. **Co to jest system Mamdaniego i jakie ma 4 etapy?**
   * Rozmywanie (*fuzzification* — przypisanie stopni przynależności $\mu \in [0, 1]$) → wnioskowanie (*inference* — `AND` = $\min$, `OR` = $\max$, przycięcie zbiorów wyjściowych) → agregacja (*aggregation* — złożenie przyciętych zbiorów przez $\max$) → wyostrzanie (*defuzzification* — środek ciężkości / centroid).
2. **Czym różni się Mamdani od Takagi–Sugeno?**
   * Mamdani ma w następnikach reguł zbiory rozmyte i wyostrza centroidem (intuicyjny, łatwy do zaprojektowania ręcznie); Sugeno ma w następnikach funkcje liniowe lub stałe i liczy średnią ważoną (szybszy, używany m.in. w ANFIS).
3. **Dlaczego funkcje przynależności muszą na siebie zachodzić?**
   * Żeby uniknąć martwych stref (gdzie żadna reguła nie ma aktywacji $> 0$ i `scikit-fuzzy` rzuca błąd) oraz zapewnić płynną interpolację komendy sterującej bez skoków.
4. **Dlaczego zbiór `stop` ma uniwersum zaczynające się od `-1.0` (lub `-0.35`) zamiast od `0.0`?**
   * Bo środek ciężkości trójkąta `[0, 0, 1]` wynosi `0.33`, a symetrycznego trójkąta `[-1, 0, 1]` wynosi dokładnie **`0.0`**.
5. **Skąd w Zadaniu 1 bierzesz prędkość czołgu i dlaczego w ogóle jest potrzebna jako drugie wejście?**
   * Odczytujemy ją z V-REP przez `simxGetObjectVelocity` na uchwycie `tank.left_back_handle` i liczymy normę płaską $\sqrt{v_x^2 + v_y^2}$. Jest potrzebna, bo czołg ma bezwładność — przy `medium` odległości jadąc szybko musi już mocno zwalniać (`creep`), a jadąc wolno może jeszcze utrzymać `medium`.
6. **Co zwraca `simxReadProximitySensor`, gdy przed czujnikiem nic nie ma, i jak to obsłużyłeś?**
   * Zwraca `detected = False` i `point = [0, 0, 0]`, co dałoby odległość `0.0 m`. Dlatego przy `not detected` podstawiamy `max_dist` (`10.0 m` w Zad. 1, `5.0 m` w Zad. 2).
7. **Dlaczego w `run.py` wywołujesz osobno `tank.stop()` przy małym wyjściu FIS zamiast zawsze `tank.forward(cmd)`?**
   * W [tank.py](file:///e:/Repositories/introduction-to-ai/4_fis/tank.py) `forward(0)` ustawia tylko docelową prędkość tylnych kół na `0` przy zwolnionych hamulcach (`side_handles force=0`), przez co czołg jeszcze się toczy. Dopiero `tank.stop()` odłącza napęd i załącza tarcie na 12 przegubach bocznych (`force=10`).
8. **Dlaczego w Zadaniu 2 nie zrobiłeś jednego kontrolera FIS ze wszystkimi 8 czujnikami naraz?**
   * Ze względu na **eksplozję liczby reguł** ($3^8 = 6561$ reguł) oraz **brak pamięci stanu** w czystym FIS (w parkowaniu równoległym te same lokalne układy przeszkód wymagają innego ruchu na początku i na końcu manewru). Podział na hierarchiczny zestaw 6 małych, wyspecjalizowanych FIS-ów jest standardem w robotyce rozmytej.
9. **Czy w Zadaniu 2 korzystasz z pozycji globalnej (`simxGetObjectPosition`) do parkowania?**
   * **Nie** — `simxGetObjectPosition` występuje wyłącznie w diagnostycznym `inspect_scene.py`. Całe parkowanie w `run.py` korzysta wyłącznie z 8 czujników zbliżeniowych (`Proximity_sensor_*`).
10. **Dlaczego przy wjeździe w prawe miejsce w logach `STEER` wynosi cały czas `0.00`?**
    * Celowo — prawa luka równoległa jest szeroka (`WN ≈ 1.5 m`, `EN ≈ 0.68 m`), więc próg `side_thresh=0.55` wyłącza tam zwykłe centrowanie `both_in_bay` (które przekrzywiałoby czołg przed obrotem w Step 3), pozostawiając aktywną regułę `danger_close` (`< 0.58 m`) jako zabezpieczenie antykolizyjne.
11. **Po co są filtry medianowe (`deque(maxlen=3)`) w Zadaniu 2?**
    * Siatki 3D zaparkowanych aut w V-REP mają wnęki na koła i ostre krawędzie, przez co czujniki potrafią na 1 klatkę przeskoczyć z `0.6 m` na `5.0 m`. Mediana z 3 próbek skutecznie odrzuca pojedyncze skoki bez wprowadzania dużego opóźnienia.
12. **Dlaczego `LeftTurnFuzzyController` ma 3 wejścia i jest jednokierunkowy?**
    * Obrót dwukierunkowy na `EN - WN` wpadał w oscylacje na skokowej krawędzi aut (`2.2 m ↔ 5.0 m`). Jednokierunkowe wyjście `[-1, 4]` usuwa oscylacje, `en_dist["detected"]` do `3.35 m` radzi sobie nawet gdy gąsienice zniosą czołg lekko na wschód, a `side_diff` pilnuje, by nie zatrzymać się za wcześnie zaraz po otwarciu `SE`.
13. **Jak uruchomić kod i wygenerować wykresy funkcji przynależności?**
    * Wykresy (bez uruchamiania CoppeliaSim): `python 4_fis/ex1/fuzzy_controller.py` oraz `python 4_fis/ex2/fuzzy_controller.py`.
    * Symulacja (z uruchomioną odpowiednią sceną `.ttt` w CoppeliaSim): `python 4_fis/ex1/run.py`, `python 4_fis/ex2/run.py --spot left`, `python 4_fis/ex2/run.py --spot right`.

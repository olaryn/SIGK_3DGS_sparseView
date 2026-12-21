---
title: Literature overview

---

# Literature overview

## 3D Gaussian Splatting for Real-Time Radiance Field Rendering 


Artykuł autorstwa Kerbla i współautorów z 2023 roku jest pierwszą publikacją przedstawiającą metodę **3D Gaussian Splatting (3DGS)**. Celem autorów było opracowanie sposobu rekonstrukcji i renderowania scen 3D na podstawie zdjęć, który umożliwia generowanie nowych widoków w czasie rzeczywistym.

### 1. Idea 3DGS

Scena 3D reprezentowana jest za pomocą zbioru trójwymiarowych Gaussianów, zamiast klasycznej siatki mesh lub sieci neuronowej MLP, jak w NeRF.

Każdy Gaussian posiada:
- pozycję w przestrzeni 3D,
- skalę i rotację,
- opacity (przezroczystość),
- kolor zależny od kierunku obserwacji, opisany przez Spherical Harmonics (SH).

Gaussiany mogą mieć różne kształty i rozmiary, dzięki czemu dopasowują się do powierzchni obiektów.

### 2. Pipeline 3DGS

**1. Zdjęcia wejściowe**

Zbieramy zdjęcia tej samej sceny wykonane z różnych pozycji kamery.

**2. SfM (Structure from Motion)**

Za pomocą np. COLMAP wyznaczane są pozycje i orientacje kamer oraz tworzona jest rzadka chmura punktów 3D (*sparse point cloud*). Punkty te stanowią podstawę do inicjalizacji Gaussianów.

**3. Inicjalizacja Gaussianów**

Punkty z chmury są wykorzystywane jako początkowe pozycje Gaussianów. Przypisywane są im również początkowe parametry, takie jak skala, rotacja i opacity.

**4. Optymalizacja**

Optymalizowane są bezpośrednio parametry Gaussianów, a nie wagi sieci neuronowej.

Proces:
- Renderujemy obraz z aktualnej reprezentacji Gaussianów dla wybranej kamery treningowej.
- Porównujemy go z oryginalnym zdjęciem.
- Obliczamy funkcję straty.
- Za pomocą backpropagation wyznaczamy gradienty i aktualizujemy parametry Gaussianów.

W artykule wykorzystano funkcję straty łączącą L1 i D-SSIM.

**5. Adaptive Density Control**

Podczas treningu zmieniana jest liczba Gaussianów:
- **Cloning** – duplikowanie małych Gaussianów w obszarach wymagających większej szczegółowości.
- **Splitting** – dzielenie dużych Gaussianów na mniejsze.
- **Pruning** – usuwanie Gaussianów o zbyt niskiej opacity.

**6. Rendering nowych widoków**

Po treningu możemy generować obrazy z nowych pozycji kamery. Wykorzystywane są następujące operacje:

1. **Projekcja** – Gaussiany 3D rzutowane są na płaszczyznę obrazu jako elipsy 2D.
2. **Tiling** – obraz dzielony jest na kafelki 16 × 16 pikseli. Do każdego przypisywane są Gaussiany, które go pokrywają.
3. **Sortowanie** – Gaussiany w obrębie kafelka sortowane są według głębokości, od najbliższych do najdalszych.
4. **Rasteryzacja** – obliczany jest wkład poszczególnych Gaussianów w piksele obrazu.
5. **Alpha blending** – kolory Gaussianów łączone są z uwzględnieniem ich przezroczystości.

Wynikiem jest obraz przedstawiający scenę z wybranej pozycji kamery.

### Znaczenie artykułu dla naszego projektu

Artykuł Kerbla i współautorów przedstawia podstawową metodę 3D Gaussian Splatting, która stanowi punkt wyjścia do naszego projektu. Pokazuje, jak na podstawie zdjęć i informacji o położeniu kamer można utworzyć reprezentację sceny 3D, a następnie renderować ją z nowych punktów widzenia.

W naszym projekcie chcemy sprawdzić, jak 3DGS radzi sobie przy **małej liczbie zdjęć**. Oryginalna metoda zakłada optymalizację parametrów Gaussianów na podstawie dostępnych obrazów. Gdy zdjęć jest niewiele, model ma mniej informacji o geometrii i wyglądzie sceny. Może to prowadzić do artefaktów, nieprawidłowej rekonstrukcji lub słabej jakości obrazów generowanych z nowych kątów.

Artykuł pozwala nam zrozumieć podstawowy pipeline, który będziemy wykorzystywać:
- SfM (np. COLMAP) do wyznaczenia pozycji kamer i sparse point cloud,
- inicjalizację Gaussianów na podstawie uzyskanych punktów 3D,
- optymalizację parametrów Gaussianów,
- renderowanie sceny z nowych punktów widzenia.

Naszym rozszerzeniem będzie sprawdzenie, czy **model dyfuzyjny może poprawić rezultaty uzyskane przez 3DGS**. Chcemy zbadać, czy wykorzystanie dodatkowych informacji generowanych przez model dyfuzyjny pozwoli uzyskać lepszą rekonstrukcję przy ograniczonej liczbie zdjęć.

Wyniki będziemy porównywać z podstawowym 3DGS, m.in. na podstawie jakości renderowanych obrazów (PSNR, SSIM, LPIPS) oraz wizualnej oceny artefaktów i spójności sceny dla nowych widoków.

## Generative Sparse-View Gaussian Splatting

### 1. Cel artykułu i problem, który rozwiązujemy

W klasycznym 3D Gaussian Splatting do rekonstrukcji sceny wykorzystujemy zdjęcia wykonane z różnych pozycji kamery. Na ich podstawie tworzymy reprezentację sceny za pomocą trójwymiarowych Gaussianów, a następnie optymalizujemy ich parametry, aby renderowane obrazy były jak najbardziej zbliżone do zdjęć treningowych.

Problem pojawia się, gdy dysponujemy bardzo małą liczbą zdjęć (sparse views). Model otrzymuje wtedy niewiele informacji o geometrii i wyglądzie sceny. Może dobrze odtwarzać zdjęcia treningowe, ale mieć problemy z renderowaniem widoków z nowych perspektyw. Mogą pojawiać się artefakty, zniekształcenia obiektów i brakujące fragmenty sceny.

Autorzy proponują GS-GS (Generative Sparse-View Gaussian Splatting), czyli metodę wykorzystującą modele dyfuzyjne do generowania dodatkowych widoków sceny (pseudo-view). Wygenerowane obrazy są wykorzystywane jako dodatkowe dane treningowe dla 3DGS.

### 2. Przebieg metody

#### Krok 1. Przygotowanie danych i wstępny trening 3DGS

Na początku mamy niewielką liczbę zdjęć przedstawiających tę samą scenę z różnych perspektyw.

Wykorzystujemy SfM (Structure-from-Motion), np. COLMAP, do oszacowania pozycji kamer i utworzenia początkowej rzadkiej chmury punktów 3D.

Na tej podstawie inicjalizujemy i trenujemy model 3DGS. Przy małej liczbie zdjęć jego reprezentacja sceny może być jednak niedokładna.

#### Krok 2. Wybór nowej perspektywy i rendering

Wybieramy nową pozycję kamery, z której chcemy zobaczyć scenę. Nazywamy ją pseudo-view, ponieważ nie posiadamy rzeczywistego zdjęcia wykonanego z tej perspektywy.

Wykorzystujemy aktualną reprezentację 3DGS, aby wyrenderować obraz z wybranej pozycji kamery.

Rendering może zawierać artefakty wynikające z niewystarczającej liczby danych treningowych.

#### Krok 3. Estymacja mapy głębi

Dla wyrenderowanego obrazu szacujemy mapę głębi za pomocą modelu DPT (Dense Prediction Transformer).

Mapa głębi dostarcza informacji o odległości poszczególnych fragmentów sceny od kamery. Dzięki temu model dyfuzyjny otrzymuje nie tylko informację o wyglądzie obrazu, ale również o jego strukturze przestrzennej.

#### Krok 4. Generowanie pseudo-view

Wykorzystujemy wcześniej wytrenowany model dyfuzyjny SDXL oraz Depth Adapter.

Model otrzymuje rendering 3DGS i odpowiadającą mu mapę głębi. Na tej podstawie generuje bardziej realistyczny obraz sceny z wybranej perspektywy, czyli pseudo-view.

SDXL nie tworzy bezpośrednio reprezentacji 3D. Generuje dodatkowy obraz, który później wykorzystujemy do optymalizacji 3DGS.

#### Krok 5. Zapewnienie spójności geometrycznej za pomocą DIFT i warping

Samo generowanie realistycznych obrazów nie wystarczy. Model dyfuzyjny może zmienić wygląd lub położenie obiektów pomiędzy różnymi widokami.

Autorzy wykorzystują DIFT (Diffusion Features), czyli cechy uzyskiwane z modelu dyfuzyjnego, które pozwalają znajdować odpowiadające sobie fragmenty obrazów.

Aby wymusić spójność geometryczną, wykonujemy następujące operacje:

1. Bierzemy rendering wykonany z nowej pozycji kamery (pseudo-view).
2. Wykonujemy warping, czyli przekształcamy ten obraz do perspektywy jednej ze znanych kamer treningowych.
3. Otrzymujemy dwa obrazy przedstawiające scenę z tej samej perspektywy: prawdziwe zdjęcie treningowe oraz przekształcony rendering.
4. Oba obrazy przepuszczamy przez pipeline ekstrakcji cech dyfuzyjnych i otrzymujemy odpowiadające im reprezentacje cech.
5. Porównujemy te cechy.

DIFT nie porównuje bezpośrednio wartości RGB pikseli, lecz reprezentacje cech modelu dyfuzyjnego. Pozwala to rozpoznawać odpowiadające sobie fragmenty sceny.

#### Krok 6. Wspólna optymalizacja 3DGS i LoRA

To ważny element metody GS-GS. Autorzy jednocześnie optymalizują:

- **3DGS:** pseudo-view są dodawane do zbioru treningowego i wykorzystywane do poprawiania reprezentacji sceny.
- **LoRA (Low-Rank Adaptation):** dodatkowe parametry wstawione do wcześniej wytrenowanego modelu dyfuzyjnego są trenowane na podstawie obrazów treningowych, pseudo-view i dodatkowej straty geometry-aware.

LoRA pozwala dostosować model dyfuzyjny do konkretnej sceny bez aktualizowania wszystkich oryginalnych wag SDXL.

Oznacza to, że model dyfuzyjny i reprezentacja 3DGS są ulepszane równolegle. Lepsze pseudo-view pomagają trenować 3DGS, a aktualizowane parametry LoRA pomagają generować bardziej spójne obrazy w kolejnych iteracjach.

Cały proces jest iteracyjny: na podstawie aktualnej reprezentacji generujemy kolejne pseudo-view i ponownie optymalizujemy oba elementy.

### Odniesienie do naszego projektu

Nasz projekt zakłada sprawdzenie możliwości rekonstrukcji scen 3D na podstawie niewielkiej liczby widoków z wykorzystaniem 3D Gaussian Splatting.

Chcemy zbadać, jak ograniczona liczba zdjęć wpływa na jakość rekonstrukcji, szczególnie podczas renderowania sceny z nowych perspektyw.

Problem badawczy jest podobny do tego opisywanego w GS-GS. W obu przypadkach:
- wykorzystujemy 3DGS do reprezentacji sceny,
- ograniczamy liczbę zdjęć treningowych,
- analizujemy jakość renderowania z nowych perspektyw,
- interesują nas artefakty i zniekształcenia wynikające z niewystarczającej ilości informacji o scenie.

GS-GS proponuje rozszerzenie klasycznego 3DGS o modele generatywne, które tworzą dodatkowe widoki i pomagają uzupełnić brakujące informacje.

## NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis (2020)
[Źródło](https://arxiv.org/abs/2003.08934)

### 1. Cel artykułu i problem, który rozwiązujemy
Metoda NeRF rozwiązuje problem syntezy nowych widoków, czyli generacji widoku 2D z innej perspektywy (pozycji kamery) mając do dyspozcji ustaloną liczbę  zdjęć 2D. Dotychczasowe metody korzystały z reguły z kilku podejść:
1. siatka trójkątów - polegała na przedstawianiu powierzchni sceny jako siatka koordynatów (wierzchołków trójkątów połączonych w jedną siatkę), na którą później trzeba było rzutować kolory; niestety metoda ta wymagała ustalonej topologii sceny/obiektu 
2. siatki vokseli - polegała na przestawianiu sceny w postaci pikseli 3D (kolor, przezroczystość); wymagająca pamięciowo
3. Neural 3D representation - reprezentacje neuronowe mapujące współrzędne 3D na funkcje odledgości; wymagały pierwotnie dostępu do jakiejś wzorcowej geometrii 3D (co później zostało zmineione dzięki różniczkowalnemu renderowaniu); metody te sprawdzały się dobrze tylko dla obiektów o niskiej złożoności geometrycznej o generowały rozmyte obrazy


NeRF natomiast wprowadza nowe rozwiązanie - traktuje całą geometrię sceny, kolory czy odbicia jako wagi sieci neuronowej (MLP), czyli de facto uczy się reprezentacji 3D, w celu generowania obrazu 2D.
### 2. Przebieg metody
#### Główna idea

NeRF traktuje scene jako funkcję ciągłą, którą sieć MLP aproksymuje:

$$F_\Theta : (x, y, z, \theta, \phi) \rightarrow (R, G, B, \sigma)$$

Wejście:
- koordynaty punktu w przestrzeni 3D $(x, y, z)$
- kierunek z którego spoglądamy na punkt $(\theta, \phi)$

Wyjście:
- kolor $(R,G,B)$
- gęstość objętościowa $\sigma$ (w uproszczeniu jest to stopień nieprzeryczystości w danym punkcie)


#### Voluma rendering

NeRF wykorzystuje renderowanie objętosćiowe do generowania obrazu:

1. Dla kazdego piksela kamery wirtualnej wypuszcza się promień $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$
2. Próbkuje się zestaw punktów wzdłuż promienia
3. Dla każdej z próbek przeprowadza się inferencje MLP, otrzymując przy tym kolor i $\sigma$
4. Wartości te sumowane są w odpowiedni sposób, tak by uwzględnić ich ew. przesłanianie.


Proces volume renderingu jest w pełni różniczkowalny, co umowżliwia łatwe uczenie sieci przy użyciu spadku gradientu oraz błędu średniokwadratowego.

Samo renderowanie objętościowe jednak wg autorów to za mało, aby osiągnąć satysfakcujnoujące rezultaty, z tej perspektywy posunęli się do dwóch dodatkowych metod. 
#### Positional encoding
Autorzy zaznaczają, że mimo tego, że MLP jest teoretycznie uniwersalnym aproskymatore funkcji, to operowanie bezpośrednio na wartościowach wektora wejściwego prowadzi do niesatysackjonującej reprezentacji "wysokoczęstotliościowych wariacji w kolorze czy geometrii".

Używają z tej perspektywy zdefiniowanej w artykule funkcji $\gamma$, która transforumuje wektor wejściowy w wielowymiariowe wejście, używając przy tym funkcji $\sin$ oraz $\cos$

Badania ablacyjne pokazują, że wyłączenie kodowania pozycyjnego zmniejsza metrykę PSNR oraz prowadzi do zaniku drobnych faktur na obrazach.
#### Hierarchical Volume Sampling

W przypadku wypuszczenia promienia z kamery, większość drogi może byc pusta (powietrze). Z tej perspektywy, NeRF dzieli proces na dwie sieci - **coarse** i **fine**

1. Dzieli promień na $N_c$ równych odcinków i losuje (stratified sampling) po jednym punkcie z z każdego odcinka. Punkty te są przepuszczane przez sieć **coarse**.
2. Kolor z tej sieci jest zapisany jak suma ważona i generuje swego rodzaju funkcję gęstości prawdopodobieństwa.
3. Losujmy $N_f$ punktów z tego rozkładu, które skupiają się wśród istotnych rejonów priomienia.
4. Sieć **fine** jest odpytana dla punktów $N_c$ oraz $N_f$. Na podstawie tego wyniku, generowany jest ostateczny kolor piksela.

### 3. Wady i zalety

Zalet:
- sam model jest niewielki, około 5MB (mniejszy niż metoda LLFF oraz zdjęcia wejściowe)
- SoTA w momencie prezentacji artykułu
- ciągłość reprezentacji
- brak wymogu dostarczania danych 3D
- dobre wyniki na małych zbiorach treningowych

Wady:
- relatywnie długi czas treningu (1-2dni na 1x NVDIAv100; 6 lat temu)
- każda scena (zbiór treningowy) wymaga trenowania nowej sieci
- brak realtime
- tylko sceny statyczne
- wymaga dostarczenia pozycji kamer w zbiorze wejściowym





## How to Use Diffusion Priors under Sparse Views? (NeurIPS 2024)
Paweł

## FewViewGS (NeurIPS 2024)
### Problem:
Synteza nowych widoków sceny (Novel View Synthesis, NVS) na podstawie niewielkiej liczby obrazów wejściowych, np. trzech zdjęć.

Standardowy 3D Gaussian Splatting (3DGS) reprezentuje scenę za pomocą trójwymiarowych rozkładów Gaussa, których parametrami są położenie, macierz kowariancji, przezroczystość oraz kolor zależny od kierunku obserwacji.

Gdy mamy niewielka liczbe przykładów pojawiaja się następujące problemy:
- overfitting
- zła rekonstrukcja geometrii
- występują artefakty
- jakosc renderu jest niska


### Proponowane rozwiązanie:

Autorzy proponują wykorzystanie korespondencji pomiędzy pikselami znanych obrazów oraz wieloetapowego procesu treningowego. Optymalaizacja uwzględnia więc widoki wirtualne (nie tylko te dostępne w zbiorze danych).


#### Dopasowanie pikseli (Feature Matching)
Dla pary obrazów treningowych $(I_i)$ oraz $(I_j)$ wyznaczane są korespondencje pomiędzy pikselami za pomocą sieci RoMa (Robust Dense Feature Matching).

Korespondencja oznacza, że dwa piksele znajdujące się na różnych obrazach odpowiadają temu samemu punktowi fizycznemu sceny 3D.
$p_i \leftrightarrow p_j$ 



Wykorzystanie modelu RoMa zamiast klasycznych algorytmów, takich jak SIFT, pozwala uzyskać większą liczbę dopasowań, szczególnie w przypadku znacznych różnic pomiędzy perspektywami kamer.
2.2. Generowanie wirtualnych widoków (Novel View Sampling)
Na podstawie znanych pozycji i orientacji kamer $(P_i)$ oraz $(P_j)$ losowana jest nowa pozycja kamery $(P_k)$, znajdująca się pomiędzy nimi.


Dla tego widoku nie istnieje rzeczywisty obraz referencyjny (ground truth). Konieczne jest więc wygenerowanie dodatkowych danych nadzorujących proces treningowy na podstawie dostępnych obrazów.

#### Reprojekcja pikseli (Image Warping)
Wykorzystując mapy głębi uzyskane podczas wstępnego treningu 3DGS, dopasowane piksele są przekształcane do przestrzeni trójwymiarowej, a następnie rzutowane na płaszczyznę wirtualnej kamery.


$$
C_{u,i}=\pi\left(P_k\cdot\pi^{-1}(C_i,Z_i)\right)
$$

gdzie:
- $C_i$ – współrzędne dopasowanych pikseli,
- $Z_i$ – wartości głębi uzyskane z modelu 3DGS,
- $P_k$ – parametry zewnętrzne wirtualnej kamery,
- $\pi^{-1}$ – transformacja punktu z przestrzeni 2D do 3D,
- $\pi$ – projekcja punktu 3D na płaszczyznę obrazu.


#### Filtracja niewiarygodnych danych
Ze względu na niedokładności map głębi oraz błędy dopasowania pikseli autorzy wprowadzają trzy mechanizmy zwiększające odporność metody na błędy:
- Agreement Masking – odrzucanie danych, dla których wartości głębi po reprojekcji z dwóch znanych widoków różnią się powyżej ustalonego progu.
- Color Gradient Weighting – zmniejszenie znaczenia pikseli znajdujących się w obszarach o dużym gradiencie koloru, np. na krawędziach obiektów.
- Minimum Loss – wybór mniejszego błędu spośród dwóch wartości obliczonych względem obrazów źródłowych.
Mechanizmy te ograniczają wpływ niedokładnych pseudoetykiet na proces optymalizacji.

#### Wymuszanie spójności nowych widoków
Wygenerowane dane wykorzystywane są do optymalizacji parametrów rozkładów Gaussa na trzech poziomach:
| Rodzaj spójności | Przedmiot optymalizacji |
| --- | --- |
| Geometryczna | Zgodność wartości głębi |
| Kolorystyczna | Zgodność wartości RGB |
| Semantyczna | Zgodność cech obrazu ekstrahowanych przez VGG1 |

W ten sposób model otrzymuje dodatkowy sygnał treningowy również dla perspektyw, dla których nie wykonano rzeczywistych zdjęć.

#### Główna idea:
Główną ideą FewViewGS jest zwiększenie zdolności generalizacji modelu 3D Gaussian Splatting poprzez efektywniejsze wykorzystanie informacji zawartych w niewielkiej liczbie obrazów wejściowych. Zamiast ograniczać proces optymalizacji do rzeczywistych zdjęć, autorzy wprowadzają dodatkowy nadzór w postaci wirtualnych widoków generowanych pomiędzy znanymi pozycjami kamer.

## Wybrane datasety

## 1. DTU MVS Dataset

[Oficjalna strona](https://roboimagedata.compute.dtu.dk/?page_id=36)

| Parametr | Wartość |
|---|---|
| Rodzaj danych źródłowych | Fotografie RGB |
| Charakter scen | Obiekty laboratoryjne |
| Liczba scen | 124 |
| Liczba różnych widoków na scenę | 49 lub 64 |
| Rozdzielczość obrazów | 1600 × 1200 px |
| Zakres perspektyw | Wielokierunkowy |
| Rozmiar pakietu danych | 123 GB (Rectified) |
| Dostępność mniejszego pakietu | SampleSet – 6,3 GB |
| Parametry kamer | Tak |
| Referencyjna geometria 3D | Tak |

**Jakość danych:** precyzyjna kalibracja kamer, kontrolowane warunki laboratoryjne, 7 wariantów oświetlenia każdej sceny.

**Przydatność w projekcie:** kontrolowane badanie rekonstrukcji z małej liczby widoków oraz ocena, czy modele dyfuzyjne poprawiają rzeczywistą geometrię, czy jedynie jakość wizualną.

## 2. LLFF – Local Light Field Fusion

[GitHub](https://github.com/Fyusion/LLFF) 

| Parametr | Wartość |
|---|---|
| Rodzaj danych źródłowych | Fotografie RGB |
| Charakter scen | Naturalne obiekty i wnętrza |
| Liczba scen | 8 |
| Liczba różnych widoków na scenę | 20–62 |
| Rozdzielczość obrazów | 4032 × 3024 px |
| Zakres perspektyw | Ograniczony (*forward-facing*) |
| Rozmiar pakietu danych | 1,79 GB (NerfBaselines) |
| Dostępność mniejszego pakietu | Pojedyncze sceny – 121–400 MB |
| Parametry kamer | Tak |
| Referencyjna geometria 3D | Nie |

**Jakość danych:** fotografie wysokiej rozdzielczości, naturalne oświetlenie i realistyczne tekstury. Ograniczona różnorodność kierunków obserwacji.

**Przydatność w projekcie:** generowanie dodatkowych widoków pomiędzy znanymi pozycjami kamer, ocena jakości syntezy obrazów oraz porównanie wyników z FewViewGS.

## 3. Mip-NeRF 360

[Oficjalna strona](https://jonbarron.info/mipnerf360/)

| Parametr | Wartość |
|---|---|
| Rodzaj danych źródłowych | Fotografie RGB |
| Charakter scen | Złożone sceny indoor i outdoor |
| Liczba scen | 9 |
| Liczba różnych widoków na scenę | Ok. 150–350 |
| Rozdzielczość obrazów | Ok. 5000 × 3300 px (outdoor), 3100 × 2100 px (indoor) |
| Zakres perspektyw | Wielokierunkowy, wokół obiektu |
| Rozmiar pakietu danych | Ok. 17 GB |
| Dostępność mniejszego pakietu | 7 scen – 12,5 GB; 2 sceny – 4,5 GB |
| Parametry kamer | Tak |
| Referencyjna geometria 3D | Nie |

**Jakość danych:** wysoka szczegółowość obrazów, złożone tekstury, naturalne oświetlenie i szeroki zakres perspektyw.

**Przydatność w projekcie:** badanie spójności wielowidokowej obrazów generowanych przez modele dyfuzyjne oraz rekonstrukcji nieobserwowanych fragmentów złożonych scen.

## 4. Tanks and Temples

[Oficjalna strona](https://www.tanksandtemples.org/download/) 
| Parametr | Wartość |
|---|---|
| Rodzaj danych źródłowych | Nagrania wideo RGB |
| Charakter scen | Pojazdy, budynki, wnętrza, rzeźby |
| Liczba scen | 21 |
| Liczba różnych widoków na scenę | 251 (Truck), 301 (Train) |
| Rozdzielczość obrazów | 1920 × 1080 px (pakiet 3DGS) |
| Zakres perspektyw | Wielokierunkowy |
| Rozmiar pakietu danych | Brak potwierdzonego rozmiaru pełnego zbioru |
| Dostępność mniejszego pakietu | 683 MB (Train, Truck i Deep Blending) |
| Parametry kamer | Tak, w pakiecie 3DGS |
| Referencyjna geometria 3D | Tak, dostępność zależna od sceny |

**Jakość danych:** realistyczne sceny o dużej skali i złożonej geometrii. Możliwe artefakty kompresji oraz rozmycie ruchu charakterystyczne dla materiałów wideo.

**Przydatność w projekcie:** weryfikacja skuteczności metody na dużych rzeczywistych scenach oraz ocena zdolności modeli dyfuzyjnych do zachowania spójności geometrycznej.




## Narzędzia i środowiska programistyczne 


### Graphdeco 3DGS

[GitHub](https://github.com/graphdeco-inria/gaussian-splatting) · [Strona projektu](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

Oryginalna implementacja 3D Gaussian Splatting, stanowiąca punkt odniesienia dla późniejszych metod rekonstrukcji scen 3D.

| Parametr | Opis |
|---|---|
| Rodzaj narzędzia | Implementacja referencyjna |
| Technologie | Python, PyTorch, C++, CUDA |
| Dane wejściowe | Zdjęcia RGB, parametry kamer, chmura punktów |
| Dane wyjściowe | Reprezentacja Gaussowska sceny, renderowane obrazy |
| Rekonstrukcja 3D | Tak |
| Modele dyfuzyjne | Brak w podstawowej implementacji |
| Interfejs | CLI, przeglądarka scen 3D |
| Możliwości modyfikacji | Funkcje straty, optymalizacja, rasteryzacja, zagęszczanie Gaussów |

**Przydatność w projekcie:** implementacja metody bazowej (baseline) oraz wprowadzanie dodatkowego nadzoru pochodzącego z modeli dyfuzyjnych. Umożliwia ocenę wpływu własnych modyfikacji na jakość rekonstrukcji.


### Nerfstudio

[GitHub](https://github.com/nerfstudio-project/nerfstudio) · [Dokumentacja](https://docs.nerf.studio/)

Modularne środowisko do prowadzenia eksperymentów z rekonstrukcją i renderowaniem scen 3D. Zawiera implementację Gaussian Splatting o nazwie **Splatfacto**, wykorzystującą bibliotekę gsplat.

| Parametr | Opis |
|---|---|
| Rodzaj narzędzia | Framework eksperymentalny |
| Technologie | Python, PyTorch, CUDA |
| Dane wejściowe | Zdjęcia, klatki wideo, parametry kamer |
| Dane wyjściowe | Reprezentacja sceny 3D, renderowane obrazy, metryki |
| Rekonstrukcja 3D | Tak – m.in. Splatfacto i NeRF |
| Modele dyfuzyjne | Wymagają dodatkowej integracji |
| Interfejs | CLI, Python API, przeglądarka internetowa |
| Możliwości modyfikacji | Modele, funkcje straty, pipeline treningowy, przetwarzanie danych |

**Przydatność w projekcie:** budowa kompletnego środowiska eksperymentalnego, integracja modeli dyfuzyjnych, automatyzacja treningu i ewaluacji oraz porównywanie wariantów opracowanej metody.


### gsplat

[GitHub](https://github.com/nerfstudio-project/gsplat) · [Dokumentacja](https://docs.gsplat.studio/)

Biblioteka różniczkowalnej rasteryzacji rozkładów Gaussa. Dostarcza komponenty umożliwiające budowę własnych algorytmów Gaussian Splatting.

| Parametr | Opis |
|---|---|
| Rodzaj narzędzia | Biblioteka renderująca |
| Technologie | Python, PyTorch, C++, CUDA |
| Dane wejściowe | Parametry Gaussów, parametry kamer |
| Dane wyjściowe | Obrazy RGB, mapy głębi, gradienty |
| Rekonstrukcja 3D | Wymaga pipeline'u optymalizacyjnego |
| Modele dyfuzyjne | Brak bezpośredniej integracji |
| Interfejs | Python API |
| Możliwości modyfikacji | Rasteryzacja, renderowanie, strategie optymalizacji |

**Przydatność w projekcie:** implementacja własnego algorytmu 3DGS, w którym gradienty lub dodatkowe funkcje straty pochodzące z modeli dyfuzyjnych wpływają bezpośrednio na optymalizację parametrów Gaussów.


###  COLMAP

[GitHub](https://github.com/colmap/colmap) · [Dokumentacja](https://colmap.github.io/)

Narzędzie do rekonstrukcji geometrii sceny wykorzystujące Structure from Motion (SfM) oraz Multi-View Stereo (MVS).

| Parametr | Opis |
|---|---|
| Rodzaj narzędzia | System rekonstrukcji geometrycznej |
| Technologie | C++, CUDA, Python (PyCOLMAP) |
| Dane wejściowe | Zdjęcia RGB lub klatki wideo |
| Dane wyjściowe | Parametry kamer, korespondencje pikseli, chmury punktów |
| Rekonstrukcja 3D | Tak – SfM i MVS, bez Gaussian Splatting |
| Modele dyfuzyjne | Nie |
| Interfejs | GUI, CLI, Python API |
| Możliwości modyfikacji | Dopasowanie cech, triangulacja, estymacja kamer |

**Przydatność w projekcie:** przygotowanie własnych danych wejściowych, estymacja parametrów kamer i inicjalizacja położenia Gaussów. Pozwala również badać wpływ ograniczonej liczby obrazów na jakość inicjalizacji rekonstrukcji.

###  Hugging Face Diffusers

[GitHub](https://github.com/huggingface/diffusers) · [Dokumentacja](https://huggingface.co/docs/diffusers/index)

Modularna biblioteka umożliwiająca wykorzystanie wcześniej wytrenowanych modeli dyfuzyjnych oraz tworzenie własnych pipeline'ów generatywnych.

| Parametr | Opis |
|---|---|
| Rodzaj narzędzia | Biblioteka modeli generatywnych |
| Technologie | Python, PyTorch |
| Dane wejściowe | Tekst, obrazy, maski, mapy głębi, krawędzie |
| Dane wyjściowe | Wygenerowane lub zmodyfikowane obrazy |
| Rekonstrukcja 3D | Nie bezpośrednio |
| Modele dyfuzyjne | Tak – m.in. Stable Diffusion, SDXL |
| Interfejs | Python API |
| Możliwości modyfikacji | Image-to-image, inpainting, ControlNet, schedulery, fine-tuning |

**Przydatność w projekcie:** generowanie dodatkowych obrazów treningowych, poprawianie wyrenderowanych widoków, uzupełnianie brakujących fragmentów obrazu oraz kontrolowanie generacji za pomocą informacji geometrycznej.

Standardowe modele dyfuzyjne nie gwarantują spójności pomiędzy obrazami przedstawiającymi tę samą scenę z różnych perspektyw.




### PyTorch3D

[GitHub](https://github.com/facebookresearch/pytorch3d) · [Dokumentacja](https://pytorch3d.org/)

Biblioteka opracowana przez Meta AI, przeznaczona do głębokiego uczenia z wykorzystaniem danych trójwymiarowych.

**Funkcjonalności:**
- różniczkowalne renderowanie,
- operacje na chmurach punktów i siatkach trójkątów,
- modele kamer i transformacje geometryczne,
- metryki geometryczne, np. Chamfer Distance,
- wyszukiwanie najbliższych sąsiadów (KNN).

**Przydatność w projekcie:** implementacja geometrycznych funkcji straty, regularyzacja przestrzennego rozmieszczenia Gaussów oraz porównywanie zrekonstruowanej geometrii z danymi referencyjnymi.

 
### Kornia

[GitHub](https://github.com/kornia/kornia) · [Dokumentacja](https://kornia.readthedocs.io/)

Biblioteka różniczkowalnych algorytmów Computer Vision działających bezpośrednio na tensorach PyTorch, z możliwością akceleracji GPU.

**Funkcjonalności:**
- geometria wielowidokowa,
- projekcja i reprojekcja punktów,
- transformacje obrazów (image warping),
- operacje na mapach głębi,
- detekcja i dopasowywanie cech (SIFT, LoFTR, LightGlue),
- funkcje straty i przetwarzanie obrazów.

**Przydatność w projekcie:** implementacja ograniczeń spójności geometrycznej pomiędzy rzeczywistymi i wygenerowanymi widokami. Szczególnie przydatna przy weryfikacji, czy obrazy wygenerowane przez model dyfuzyjny są zgodne z rekonstruowaną sceną 3D.


### Torchvision

[GitHub](https://github.com/pytorch/vision) · [Dokumentacja](https://docs.pytorch.org/vision/stable/index.html)

Oficjalna biblioteka ekosystemu PyTorch przeznaczona do przetwarzania i analizy obrazów.

**Funkcjonalności:**
- wcześniej wytrenowane sieci VGG, ResNet i Vision Transformer,
- ekstrakcja cech obrazów,
- przetwarzanie i augmentacja danych,
- segmentacja obrazów,
- estymacja przepływu optycznego za pomocą RAFT.

**Przydatność w projekcie:** implementacja percepcyjnych i semantycznych funkcji straty, porównywanie cech obrazów rzeczywistych i generowanych oraz wykrywanie niespójności wizualnych.

### RoMa (romatch)

[GitHub](https://github.com/Parskatt/RoMa) · [Strona projektu](https://parskatt.github.io/RoMa/)

Implementacja modelu *Robust Dense Feature Matching* (CVPR 2024), przeznaczonego do gęstego dopasowywania obrazów.

**Funkcjonalności:**
- wyznaczanie korespondencji pomiędzy pikselami dwóch obrazów,
- dopasowywanie obrazów wykonanych z różnych perspektyw,
- estymacja wiarygodności dopasowań,
- wyznaczanie gęstych map transformacji pomiędzy obrazami.

**Przydatność w projekcie:** weryfikacja zgodności wygenerowanych widoków z rzeczywistymi zdjęciami oraz odrzucanie niewiarygodnych fragmentów obrazów generowanych przez modele dyfuzyjne.

Jest to model dopasowania obrazów wykorzystany bezpośrednio w FewViewGS.


## Do przejrzenia później

1. Difix3D+ (CVPR 2025) 
2. 3DGS-Enhancer (NeurIPS 2024)
3. Generative Sparse-View Gaussian Splatting (CVPR 2025)
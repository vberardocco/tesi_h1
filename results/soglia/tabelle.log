# Step 1 · Confronti di dimensionalità alla pari

Commit a277e83. Bin di FALCON (replica rep/19250108T110520 e sessioni S2, S5), canali attivi ≥ 0,5 Hz, bin dei trial senza Intertrial e senza il bin con etichetta vuota. Valori: mediana [min-max] su 20 estrazioni di canali (semi 0-19); con 'tutti i canali' un solo valore. Nullo: circular shift indipendente per canale (criteri dello Step 2), 20 surrogati per estrazione; si riporta la mediana sulle estrazioni della mediana dei surrogati e la differenza dati − nullo calcolata estrazione per estrazione. Il nullo è una colonna in più: non è nelle regole committate (7cde125) e non cambia i verdetti.

## Regole R1-R4

| Regola | Fonte | Criterio | Valore della fonte | S1 | S2 | S5 | nullo S1 / S2 / S5 | dati − nullo S1 / S2 / S5 | Verdetto S1 / S2 / S5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | Gallego 2018 | varianza dei primi 12 PC, 66 canali, radice, σ 50 ms, senza z-score (%) | ≥ 60 (media 73,4 ± 6,5) | 51.4 [47.8-55.2] | 52.0 [48.8-55.8] | 54.4 [51.2-59.6] | 45.2 / 46.0 / 45.2 | +6.2 [+4.6-+7.3] / +6.2 [+4.8-+7.5] / +9.0 [+6.2-+10.4] | sotto / sotto / sotto |
| R2 | Silvernagel 2026 | componenti per l'80%, 96 canali, σ 30 ms, senza z-score | 31-38 | 35.0 [33.0-39.0] | 35.0 [32.0-37.0] | 33.5 [32.0-37.0] | 37.0 / 36.5 / 35.5 | -2.0 [-2.0--1.0] / -2.0 [-2.0--1.0] / -2.0 [-3.0--1.0] | in linea / in linea / in linea |
| R3 | Oby 2019 | dimensioni FA per il 95% condiviso, 90 canali, 45 ms, K* (K* = 12, 8, 10) | 5-11 (media 8,4) | 11.0 [11.0-11.0] | 8.0 [8.0-8.0] | 9.0 [9.0-9.0] | — | — | in linea / in linea / in linea |
| R3 | Degenhart 2020 | dimensioni FA per il 95% condiviso, 75 canali, 45 ms, K* (K* = 10, 8, 10) | 4-8 | 9.0 [9.0-10.0] | 8.0 [8.0-8.0] | 9.0 [9.0-9.0] | — | — | più alta / in linea / più alta |
| R4 | Degenhart 2020 | quota condivisa di popolazione, 75 canali, 45 ms, K*, senza z-score (K* = 10, 8, 10) | 32% | 14.3% [10.6%-17.6%] | 13.8% [11.6%-20.3%] | 15.9% [13.8%-18.2%] | — | — | nessun verdetto (R4) |

R3 richiede entrambe le condizioni (Oby 5-11 a 90 canali e Degenhart 4-8 a 75 canali): S1 non in linea, S2 in linea, S5 non in linea. K* è il massimo della curva di cross-validation media su 5 estrazioni (semi 0-4); i K* delle singole estrazioni sono in step1c_cv.csv.

R1, banda 73,4 ± 2 × 6,5% (60,4-86,4%): S1 fuori, S2 fuori, S5 fuori.

## Varianti (senza verdetto)

| Fonte | Criterio | S1 | S2 | S5 | nullo S1 / S2 / S5 | dati − nullo S1 / S2 / S5 |
| --- | --- | --- | --- | --- | --- | --- |
| variante 1a | come R1 con z-score | 31.2 [29.6-33.4] | 31.9 [30.4-34.1] | 33.4 [31.3-35.1] | 24.5 / 24.5 / 24.9 | +6.7 / +7.5 / +8.4 |
| variante 1a | come R1 con tutti i canali attivi | 35.9 [35.9-35.9] | 36.6 [36.6-36.6] | 39.9 [39.9-39.9] | 25.0 / 25.3 / 24.0 | +10.9 / +11.3 / +15.8 |
| variante 1a | come R1 con tutti i canali attivi e z-score | 21.5 [21.5-21.5] | 21.9 [21.9-21.9] | 23.5 [23.5-23.5] | 12.8 / 12.6 / 13.1 | +8.6 / +9.3 / +10.4 |
| variante 1b | come R2 con z-score | 67.0 [66.0-68.0] | 67.0 [66.0-67.0] | 66.0 [64.0-66.0] | 71.0 / 71.0 / 71.0 | -4.0 / -4.0 / -5.0 |
| variante 1b | come R2 con tutti i canali attivi | 58.0 [58.0-58.0] | 57.0 [57.0-57.0] | 56.0 [56.0-56.0] | 61.0 / 61.0 / 60.0 | -3.0 / -4.0 / -4.0 |
| variante 1b | come R2 con tutti i canali attivi e z-score | 107.0 [107.0-107.0] | 110.0 [110.0-110.0] | 108.0 [108.0-108.0] | 115.0 / 118.0 / 117.0 | -8.0 / -8.0 / -9.0 |
| variante 1c | Oby con K = 10 | 9.0 [9.0-10.0] | 9.0 [9.0-10.0] | 9.0 [9.0-9.0] | — | — |
| variante 1c | Oby con K = 20 | 18.0 [18.0-18.0] | 18.0 [18.0-19.0] | 18.0 [18.0-18.0] | — | — |
| variante 1c | Oby con K*, senza z-score | 10.5 [10.0-11.0] | 7.0 [7.0-8.0] | 9.0 [8.0-9.0] | — | — |
| variante 1c | Degenhart con K = 10 | 9.0 [9.0-10.0] | 9.0 [9.0-10.0] | 9.0 [9.0-9.0] | — | — |
| variante 1c | Degenhart con K = 20 | 18.0 [18.0-18.0] | 18.0 [18.0-18.0] | 18.0 [18.0-18.0] | — | — |
| variante 1c | Degenhart con K*, senza z-score | 9.0 [8.0-9.0] | 7.0 [7.0-7.0] | 9.0 [9.0-9.0] | — | — |
| variante 1c | quota condivisa di popolazione, 90 canali | 15.4% [12.8%-17.5%] | 13.5% [10.2%-16.7%] | 16.3% [13.8%-18.0%] | — | — |
| variante 1c | quota condivisa per canale, mediana, 75 canali | 4.5% [3.1%-5.0%] | 3.7% [2.1%-4.5%] | 4.5% [3.2%-6.5%] | — | — |

## 1e · PC per il 60% (analisi a posteriori, non sostituisce R1)

Gallego 2018 sceglie m = 12 perché garantisce "at least 60%" in tutti i dataset, con una media del 73,4%: molti loro dataset arrivano al 60% con meno di 12 PC. Silvernagel 2026 (p. 7): 16 e 13 per le scimmie O e U con la soglia al 60%.

| Criterio | Valore della fonte | S1 | S2 | S5 | nullo S1 / S2 / S5 [min-max] | dati − nullo S1 / S2 / S5 |
| --- | --- | --- | --- | --- | --- | --- |
| PC per il 60%, pipeline 1a, 66 canali | m = 12 (Gallego); 16 e 13 (Silvernagel) | 16.0 [15.0-18.0] | 16.0 [14.0-18.0] | 15.0 [13.0-17.0] | 19.0 [17.0-20.5] / 18.0 [16.0-21.0] / 18.0 [15.0-19.0] | -2.0 [-3.0--1.0] / -2.0 [-3.0--2.0] / -3.0 [-4.0--2.0] |
| PC per il 60%, pipeline 1b, 96 canali | 16 e 13 | 19.5 [18.0-23.0] | 19.0 [17.0-20.0] | 18.0 [17.0-20.0] | 22.0 [21.0-25.0] / 21.0 [19.0-23.0] / 21.5 [20.0-23.0] | -3.0 [-3.0--2.0] / -2.0 [-3.0--2.0] / -3.0 [-4.0--2.0] |
| PC per il 60%, pipeline 1a, tutti i canali attivi | — | 33.0 [33.0-33.0] | 33.0 [33.0-33.0] | 31.0 [31.0-31.0] | 41.0 [41.0-42.0] / 42.0 [42.0-42.0] / 41.0 [41.0-42.0] | -8.0 [-8.0--8.0] / -9.0 [-9.0--9.0] / -10.0 [-10.0--10.0] |
| PC per il 60%, pipeline 1b, tutti i canali attivi | — | 31.0 [31.0-31.0] | 30.0 [30.0-30.0] | 28.0 [28.0-28.0] | 36.0 [36.0-36.0] / 35.0 [35.0-35.0] / 36.0 [35.0-36.0] | -5.0 [-5.0--5.0] / -5.0 [-5.0--5.0] / -8.0 [-8.0--8.0] |

Con tutti i canali il nullo è su 20 surrogati: mediana [min-max] dei surrogati.

## R5 · Parallel Analysis (Step 2)

| Sessione | Pipeline | N | k_PA (circular shift) | k_PA/N | k_PA (shuffle di Altan) |
| --- | --- | --- | --- | --- | --- |
| S1 | 02 | 160 | 19 | 11.9% | 50 |
| S1 | gallego | 160 | 11 | 6.9% | 18 |
| S2 | 02 | 166 | 17 | 10.2% | 51 |
| S2 | gallego | 166 | 9 | 5.4% | 11 |
| S5 | 02 | 165 | 15 | 9.1% | 47 |
| S5 | gallego | 165 | 11 | 6.7% | 12 |

R5: sì (soglia minima k_PA ≥ 1 in tutte le sessioni e pipeline). Dettagli in step2_pa.md.

## R6 · Saturazione (1d, solo S1, N = 20-160)

| Misura | AIC lineare | AIC potenza | AIC plateau | Verdetto |
| --- | --- | --- | --- | --- |
| dim95 | 4.79 | 0.94 | -0.90 | non satura nel range osservato |
| n80 | -6.84 | -7.28 | -5.33 | non satura nel range osservato |
| var12 | 36.48 | -0.46 | 8.23 | non satura nel range osservato |

Figura: step1_saturazione.png.

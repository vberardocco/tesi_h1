# Step 4 · Controlli di robustezza

Commit fe12d79.

## 4a · Soglia di attività a 1 Hz invece di 0,5 Hz (S1)

Cunningham & Yu 2014 (p. 1506): neuroni sotto circa 1 spike/s "should typically be excluded".

| Soglia | canali | PR (σ 50 ms, z-score) | componenti per l'80% | K* (FA, CV) | dimensioni FA per il 95% |
| --- | --- | --- | --- | --- | --- |
| 0.5 Hz | 160 | 106.1 | 100 | 15 | 14 |
| 1 Hz | 148 | 96.7 | 92 | 15 | 14 |

Differenze (1 Hz − 0,5 Hz): canali -12, PR -9.4, componenti per l'80% -8, K* +0, dimensioni per il 95% +0. Canali persi (indici originali): [1, 2, 9, 10, 11, 12, 22, 26, 27, 30, 73, 80].

Log-likelihood di cross-validation per K (media sui 5 blocchi):

| Soglia | K = 2 | K = 5 | K = 10 | K = 15 | K = 20 | K = 30 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 Hz | -226.6431 | -226.4798 | -226.3340 | -226.3154 | -226.3309 | -226.3919 |
| 1 Hz | -209.5671 | -209.4026 | -209.2504 | -209.2285 | -209.2388 | -209.2921 |

## 4b · Medie per condizione (16 condizioni × 50 bin, z-score, σ 50 ms)

| Sessione | canali | ripetizioni per condizione | primi 2 PC | primi 3 PC | primi 6 PC | primi 10 PC | PR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 160 | 7-8 | 25.7% | 31.3% | 43.0% | 51.8% | 19.7 |
| S2 | 166 | 7-8 | 30.1% | 34.5% | 45.2% | 54.0% | 16.1 |
| S5 | 165 | 7-8 | 24.5% | 29.1% | 39.5% | 49.3% | 21.6 |

Confronti: Churchland 2012 usa 6 PC (k = 6) e 2-3 piani jPCA catturano il 50-70% della varianza totale; Pandarinath 2015: il primo piano jPCA cattura il 61% (T6) e il 27% (T7), 28% in media nel macaco. La varianza dei primi 2 PC è il massimo su qualunque piano, quindi è un tetto per il primo piano jPCA. Condizioni, finestre e preprocessing sono diversi (16 condizioni, 1 s dall'inizio della fase, z-score): il confronto è solo indicativo.

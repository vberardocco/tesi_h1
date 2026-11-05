# Fase 2 · R10 · Nullo TME per la struttura non lineare

Commit 880a3fc. Regole: docs/soglia/regole_decisione.md (commit 1aa7c5d), precisazioni P3-P5. TME: src/tesi_h1/tme.py, porting del codice MATLAB ufficiale (github.com/gamaleldin/TME), tipo TNC.

**Nota.** Per costruzione il TME conserva la covarianza tra neuroni, quindi conserva anche lo spettro PCA. Per questo non serve a testare la dimensionalità lineare, ma solo ciò che va oltre le covarianze marginali. Qui si usa per la struttura non lineare della slide 8.

## Validazione dei surrogati (errore relativo di Frobenius sulle covarianze marginali)

| Sessione | T × N × C | attesa: tempo / neuroni / condizioni | media di 100 surrogati | singolo surrogato (mediana) | valida |
| --- | --- | --- | --- | --- | --- |
| S1 | 50 × 160 × 16 | 0,000% / 0,000% / 0,000% | 4,5% / 10,0% / 5,6% | 23,1% / 78,7% / 43,9% | sì |
| S2 | 50 × 166 × 16 | 0,000% / 0,000% / 0,000% | 4,7% / 9,6% / 6,1% | 26,1% / 76,6% / 46,7% | sì |
| S5 | 50 × 165 × 16 | 0,000% / 0,000% / 0,000% | 4,4% / 9,3% / 5,3% | 22,9% / 75,2% / 42,4% | sì |

Il criterio del 5% (P3) si applica alle covarianze attese della distribuzione adattata. La media dei surrogati e il singolo surrogato si allontanano per il solo rumore di campionamento (i surrogati sono centrati sul tensore delle medie dei dati, M.TNC).

## Statistica: vantaggio Isomap − PCA a d = 3 sulle medie per condizione

| Sessione | dati | nullo TME: mediana [95° percentile; max] | p |
| --- | --- | --- | --- |
| S1 | +8,1 | +8,0 [+18,6; +24,0] | 0,495 |
| S2 | +4,5 | +6,6 [+21,6; +32,6] | 0,614 |
| S5 | +0,1 | +12,5 [+27,5; +45,0] | 0,950 |

**R10**: spiegata dalle marginali.

## Singolo trial con i bin di FALCON (aggiorna +3,6 e −9,6 della slide 8)

| Sessione | punti | dati, d = 3 | gemelli, media [min, max] | gemelli sotto i dati |
| --- | --- | --- | --- | --- |
| S1 | 1099 | +5,3 | −9,2 [−13,5, −5,3] | 5 su 5 |
| S2 | 1037 | +6,2 | −9,7 [−10,6, −8,3] | 5 su 5 |
| S5 | 1137 | +0,9 | −9,0 [−10,7, −5,8] | 5 su 5 |

Controllo con i bin legacy in S1 (1106 punti) contro il notebook 03: dati +3,58 (atteso +3,6), gemelli media −9,55 (atteso −9,6), gemello migliore −5,35 (atteso −5,3): riprodotto.

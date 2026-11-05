# Collaudo dei riferimenti (5/11, ambiente cloud di Claude)

Python 3.13.18, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.9.1, DADApy 0.3.1, scikit-dimension 0.5.0.

Nel test 1 le implementazioni di riferimento di verifica_stimatori_id.py coincidono con le librerie: TwoNN di Facco = DADApy = scikit-dimension; MLE di MacKay-Ghahramani = scikit-dimension. La MLE di Levina-Bickel (media delle stime locali) è circa il 10% più alta: è una variante nota, non un errore.

Lo script è stato collaudato anche con un repo finto corretto (tutte le righe "ok") e con uno che usa le distanze al quadrato (stime dimezzate: tutte le righe "DIVERSO").

Parametri: n = 4000, D = 160, k = 10, seme 0, tolleranza 5%.

| test | caso | d vero | w | TwoNN Facco | TwoNN DADApy | TwoNN skdim | TwoNN repo | MLE LB | MLE MG | MLE skdim | MLE repo | esito |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cerchio | 1 |  | 1.02 | 1.02 | 1.02 | — | 1.13 | 1.00 | 1.00 | — | solo riferimenti |
| 1 | piano (quadrato) | 2 |  | 2.01 | 2.01 | 2.01 | — | 2.23 | 1.99 | 1.99 | — | solo riferimenti |
| 1 | swiss roll (curvo) | 2 |  | 1.99 | 1.99 | 1.99 | — | 2.20 | 1.94 | 1.94 | — | solo riferimenti |
| 1 | sfera S^3 | 3 |  | 3.05 | 3.05 | 3.05 | — | 3.37 | 3.00 | 3.00 | — | solo riferimenti |
| 1 | ipercubo 5D | 5 |  | 4.62 | 4.62 | 4.62 | — | 5.16 | 4.57 | 4.57 | — | solo riferimenti |
| 1 | sfera S^6 (d di Altan) | 6 |  | 5.90 | 5.90 | 5.90 | — | 6.64 | 5.90 | 5.90 | — | solo riferimenti |
| 1 | ipercubo 10D | 10 |  | 8.73 | 8.73 | 8.73 | — | 9.45 | 8.41 | 8.41 | — | solo riferimenti |
| 2 | 3 segnali lenti | 3 | 0 | 3.01 | — | — | — | 3.36 | 2.97 | — | — | solo riferimenti |
| 2 | 3 segnali lenti | 3 | 1 | 3.02 | — | — | — | 3.41 | 3.02 | — | — | solo riferimenti |
| 2 | 3 segnali lenti | 3 | 3 | 3.04 | — | — | — | 3.44 | 3.03 | — | — | solo riferimenti |
| 2 | 3 segnali lenti | 3 | 5 | 3.04 | — | — | — | 3.44 | 3.03 | — | — | solo riferimenti |
| 2 | 3 segnali lenti | 3 | 10 | 3.04 | — | — | — | 3.44 | 3.03 | — | — | solo riferimenti |
| 2 | 3 segnali lenti | 3 | 20 | 3.04 | — | — | — | 3.44 | 3.03 | — | — | solo riferimenti |
| 2 | 3 segnali lenti | 3 | 40 | 3.04 | — | — | — | 3.44 | 3.03 | — | — | solo riferimenti |
| 2 | 160 canali di rumore lento | 160 | 0 | 32.65 | — | — | — | 1.68 | 1.67 | — | — | solo riferimenti |
| 2 | 160 canali di rumore lento | 160 | 1 | 18.95 | — | — | — | 3.21 | 3.17 | — | — | solo riferimenti |
| 2 | 160 canali di rumore lento | 160 | 3 | 15.23 | — | — | — | 16.01 | 14.93 | — | — | solo riferimenti |
| 2 | 160 canali di rumore lento | 160 | 5 | 99.56 | — | — | — | 80.61 | 66.08 | — | — | solo riferimenti |
| 2 | 160 canali di rumore lento | 160 | 10 | 174.78 | — | — | — | 88.73 | 72.01 | — | — | solo riferimenti |
| 2 | 160 canali di rumore lento | 160 | 20 | 174.65 | — | — | — | 88.69 | 71.97 | — | — | solo riferimenti |
| 2 | 160 canali di rumore lento | 160 | 40 | 174.54 | — | — | — | 88.69 | 71.96 | — | — | solo riferimenti |

**Verdetto.** Nessuna funzione del repo collegata: stampati solo i riferimenti.

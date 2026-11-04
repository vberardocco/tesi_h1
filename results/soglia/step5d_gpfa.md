# Step 5d · GPFA su 61 canali (opzionale, solo S1)

Commit 0d4b8bf. Procedura del notebook 02 (par. 10.2) su 61 canali estratti a caso tra i 160 attivi, 10 estrazioni; 119 finestre da 1 s, radice dei conteggi, 500 iterazioni, 5 blocchi contigui di finestre, voto = log-likelihood per bin sulle finestre lasciate fuori.

| | d scelto (regola del notebook) | d con il voto medio più alto |
| --- | --- | --- |
| H1, S1, 61 canali (mediana [min-max] su 10 estrazioni) | 22.5 [20-25] | 25.0 [25-25] |
| H1, S1, 160 canali (replica) | 25 | — |
| Yu 2009, 61 unità (18 single unit + 43 multiunit), leave-neuron-out | p* = 10 (8-12 per target) | — |

Voto medio sulle finestre lasciate fuori, per d (mediana sulle estrazioni, differenza da d = 2):

| d = 2 | d = 5 | d = 8 | d = 10 | d = 12 | d = 15 | d = 20 | d = 25 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| +0.0000 | +0.1305 | +0.1982 | +0.2301 | +0.2527 | +0.2710 | +0.2962 | +0.3026 |

Avvertenze: Yu 2009 sceglie p* con l'errore leave-neuron-out, qui con la log-likelihood sulle finestre lasciate fuori; Yu stima un target alla volta, qui tutte le fasi insieme. Nei test (tests/test_soglia.py) la stessa procedura su conteggi di Poisson con un'esponenziale di 3 latenti sceglie 8 fattori: con dati non lineari la d scelta per cross-validation è un tetto per la dimensione dei latenti, non una stima.

**Al bordo della griglia**: il voto medio più alto è a d = 25 in 10 estrazioni su 10, e la curva sale ancora tra d = 20 e 25. La d di H1 con 61 canali è quindi almeno quella riportata: un limite inferiore, non una stima chiusa. Per trovare il massimo servono valori più alti (il notebook 02 arrivava a 50).

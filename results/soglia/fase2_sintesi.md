# Fase 2 · Sintesi per le slide (R8-R10 e verifica del p di R7)

Generato da scripts/soglia_fase2_sintesi.py (commit 9821d43). Regole e precisazioni P1-P8: docs/soglia/regole_decisione.md, commit 1aa7c5d (prima dei calcoli). Codice dei calcoli: commit 880a3fc. Tutti i numeri con i bin di FALCON, salvo dove è scritto "bin legacy". Percorsi relativi a ~/tesi_h1_work/ (copia in ~/tesi_h1_git/).

## In evidenza: risultati che vanno contro la tesi

- **R10: la struttura non lineare delle medie per condizione è spiegata dalle covarianze marginali** (p = 0,495 / 0,614 / 0,950): il vantaggio di Isomap non supera il nullo TME (results/soglia/step10_tme.csv).
- **Validazione del TME e lettura della regola.** Con la precisazione P3 (5% sulle covarianze attese, fissata prima dei risultati) il TME è valido: errore 0,000% / 0,000% / 0,000%. Se invece il 5% si applicasse alla media dei 100 surrogati, la validazione fallirebbe sui neuroni (10,0% / 9,6% / 9,3%) e R10 sarebbe "inapplicabile". L'errore della media viene dal campionamento (100 surrogati), non dall'adattamento (results/soglia/step10_tme.csv).
- **R9: previsione P2 non confermata** — La previsione P2, che abbiamo derivato da Altan 2021, non è confermata in nessuna delle 15 celle (5 stimatori × 3 sessioni). (a) è instabile in 15 celle su 15, come previsto; ma (b) è instabile in 15, (c) in 12, e (a) è distinguibile dai gemelli in 14 (con TwoNN e CorrInt di 6-9 unità, con MLE e DANCo di 0,2 o meno). Stime stabili solo in: DANCo su (c), S1 1,8, S2 1,8, S5 1,8. Su (c) lo stesso valore viene dai surrogati TME (tabella sotto). La frase "nessuna dimensione intrinseca netta" regge, la previsione dichiarata no (dettaglio sotto e in results/soglia/step9_iddim.md).

## Verdetti

| Regola | Verdetto |
| --- | --- |
| R8 · Parallel Analysis e preprocessing | esistenza robusta |
| R9 · dimensione intrinseca (previsione P2, derivata da Altan) | previsione P2 non confermata |
| R10 · nullo TME per la struttura non lineare | spiegata dalle marginali |
| R7 · verifica del p | 200 permutazioni (non 99): nessun rilancio, verdetto invariato (sì) |

## R8 · Parallel Analysis al variare del preprocessing

**Verdetto: esistenza robusta** (k_PA ≥ 1 in 27 combinazioni su 27: 9 preprocessing × 3 sessioni).

Controllo: 02 con σ = 50 ms e z-score = 19 / 17 / 15; Gallego con σ = 50 ms = 11 / 9 / 11 (riprodotti).

Numeri per la slide (S1 / S2 / S5):

- k_PA, intervallo min-max sui 9 preprocessing: 9-21 / 3-20 / 7-16
- k_PA / N: 5,6-13,1% / 1,8-12,0% / 4,2-9,7%
- solo pipeline del notebook 02 (σ 20-100 ms, con e senza z-score): 9-21 / 3-20 / 7-16
- solo pipeline di Gallego (σ 20-100 ms): 10-11 / 7-9 / 10-11

Nullo di riferimento: circular shift indipendente per canale (2 s - T − 2 s, esclusi ±2 s attorno ai multipli della durata del trial), 200 surrogati, 95° percentile dello stesso rango.
Fonte: results/soglia/step8_sigma.csv; tabella completa in results/soglia/step8_sigma.md; figura results/soglia/step8_sigma.png.

Tabella (k_PA):

| Combinazione | S1 | S2 | S5 |
| --- | --- | --- | --- |
| 02_s20_z | 21 (13,1%) | 20 (12,0%) | 16 (9,7%) |
| 02_s20_noz | 9 (5,6%) | 5 (3,0%) | 9 (5,5%) |
| 02_s50_z | 19 (11,9%) | 17 (10,2%) | 15 (9,1%) |
| 02_s50_noz | 10 (6,2%) | 4 (2,4%) | 9 (5,5%) |
| 02_s100_z | 17 (10,6%) | 15 (9,0%) | 14 (8,5%) |
| 02_s100_noz | 9 (5,6%) | 3 (1,8%) | 7 (4,2%) |
| gallego_s20 | 11 (6,9%) | 8 (4,8%) | 11 (6,7%) |
| gallego_s50 | 11 (6,9%) | 9 (5,4%) | 11 (6,7%) |
| gallego_s100 | 10 (6,2%) | 7 (4,2%) | 10 (6,1%) |

### Quota condivisa per canale (FA, K per cross-validation): i numeri della slide 5 con i bin di FALCON

- conteggi grezzi: 3,9 / 2,8 / 3,2% (K* 15 / 10 / 15)
- σ = 20 ms: 9,5 / 9,2 / 9,0% (K* 20 / 20 / 20)
- σ = 50 ms: 16,7 / 18,2 / 15,4% (K* 20 / 20 / 15)
- σ = 100 ms: 18,9 / 20,8 / 22,0% (K* 15 / 15 / 15)
- controllo con i bin legacy in S1: 3,8% e 16,7% (notebook 02: 3,8% e 16,7%)

Senza nullo (descrittivo). Fonte: results/soglia/step8_quota.csv.

## R9 · Stimatori di dimensione intrinseca (alla Altan 2021)

**Verdetto: previsione P2 non confermata.** La previsione P2, che abbiamo derivato da Altan 2021, non è confermata in nessuna delle 15 celle (5 stimatori × 3 sessioni). La previsione: (a) instabile e non distinguibile dai gemelli, (b) e (c) stabili. La MLE usa la variante di Levina-Bickel (media delle stime locali, `comb="mean"`), circa il 10% sopra MacKay-Ghahramani su dati puliti (verifica_id.md). DANCo: 5 estrazioni per n (riduzione P7).

Numeri per la slide, con tutti i punti (S1 / S2 / S5):

- TwoNN: (a) 20,1 / 20,5 / 20,8 [gemelli 28,4-29,5 / 29,5-30,1 / 28,7-29,2]; (b) GPFA 5,9 / 8,0 / 7,7; (c) medie 28,0 / 28,6 / 26,8 [TME 24,2-27,6 / 23,6-28,5 / 24,1-26,4]
- MLE10: (a) 1,7 / 1,7 / 1,7 [gemelli 1,7-1,7 / 1,6-1,6 / 1,6-1,7]; (b) GPFA 1,6 / 1,5 / 1,6; (c) medie 1,6 / 1,7 / 1,7 [TME 1,6-1,6 / 1,7-1,7 / 1,7-1,7]
- MLE20: (a) 2,8 / 2,8 / 2,8 [gemelli 2,7-2,7 / 2,6-2,7 / 2,6-2,7]; (b) GPFA 2,1 / 2,0 / 2,2; (c) medie 2,4 / 2,5 / 2,4 [TME 2,5-2,7 / 2,6-2,7 / 2,6-2,8]
- CorrInt: (a) 16,9 / 15,3 / 14,9 [gemelli 7,9-8,5 / 7,7-8,2 / 7,7-8,5]; (b) GPFA 3,7 / 3,2 / 4,1; (c) medie 6,3 / 6,1 / 5,3 [TME 7,6-9,0 / 7,4-9,7 / 6,5-7,8]
- DANCo: (a) 1,9 / 1,8 / 1,8 [gemelli 1,9-1,9 / 1,8-1,8 / 1,8-1,8]; (b) GPFA 1,9 / 1,9 / 1,9; (c) medie 1,8 / 1,8 / 1,8 [TME 1,8-1,8 / 1,8-1,8 / 1,8-1,8]

Stabilità (sì/no per S1 / S2 / S5) e distinguibilità di (a):

| Stimatore | (a) stabile | (a) distinguibile dai gemelli | (b) stabile | (c) stabile | (c) distinguibile dal TME | previsione |
| --- | --- | --- | --- | --- | --- | --- |
| TwoNN | no / no / no | sì / sì / sì | no / no / no | no / no / no | sì / sì / sì | no / no / no |
| MLE10 | no / no / no | no / sì / sì | no / no / no | no / no / no | sì / no / no | no / no / no |
| MLE20 | no / no / no | sì / sì / sì | no / no / no | no / no / no | sì / sì / sì | no / no / no |
| CorrInt | no / no / no | sì / sì / sì | no / no / no | no / no / no | sì / sì / sì | no / no / no |
| DANCo | no / no / no | sì / sì / sì | no / no / no | sì / sì / sì | sì / sì / sì | no / no / no |

Distanza di (a) dal gemello più vicino, con tutti i punti (0 = dentro l'intervallo dei gemelli):

- TwoNN: −8,311 / −8,963 / −7,915
- MLE10: +0,000 / +0,016 / +0,009
- MLE20: +0,141 / +0,131 / +0,134
- CorrInt: +8,414 / +7,148 / +6,407
- DANCo: −0,003 / −0,003 / −0,002

Lettura (non è un'analisi nuova): tutti gli stimatori cambiano molto con n, anche su (b), (c), sui gemelli e sui surrogati TME. MLE con k = 10 su (a), dal n più piccolo a tutti i punti: 21,9 → 1,7 / 20,5 → 1,7 / 21,9 → 1,7; su (b): 7,5 → 1,6 / 7,0 → 1,5 / 7,6 → 1,6; TwoNN su (a): 2,1 → 20,1 / 2,1 → 20,5 / 2,2 → 20,8. Con più punti i vicini più prossimi diventano bin consecutivi della stessa traiettoria liscia (la "catena del tempo" misurata nel notebook 03, par. 2): MLE e DANCo scendono verso 1,6-1,9, cioè vedono una curva; TwoNN sale perché i due vicini più prossimi (il bin prima e quello dopo) sono quasi alla stessa distanza. È probabile che le stime misurino questo campionamento più che il manifold; controllato a posteriori con la finestra di Theiler (R9b, sezione "Analisi a posteriori").

TwoNN su (a), mediane da n = 500 a tutti i punti, tutte le sessioni: da 1,7 a 20,8; sui gemelli da 1,7 a 30,1.

Nulli di riferimento: per (a) i 5 gemelli lineari e gaussiani (fasi casuali, stessa covarianza e stessa autocorrelazione); per (c) 5 surrogati TME.
Fonti: results/soglia/step9_criteri.csv (criteri), results/soglia/step9_iddim.csv (mediane e IQR per n), results/soglia/step9_stime.csv (tutte le stime); figura results/soglia/step9_iddim.png.

Dove la previsione non torna (da results/soglia/step9_iddim.md):

- S1, TwoNN: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S1, MLE10: (b) instabile, (c) instabile
- S1, MLE20: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S1, CorrInt: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S1, DANCo: (a) distinguibile dai gemelli, (b) instabile
- S2, TwoNN: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S2, MLE10: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S2, MLE20: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S2, CorrInt: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S2, DANCo: (a) distinguibile dai gemelli, (b) instabile
- S5, TwoNN: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S5, MLE10: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S5, MLE20: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S5, CorrInt: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S5, DANCo: (a) distinguibile dai gemelli, (b) instabile

## R10 · Nullo TME per la struttura non lineare

**Verdetto: spiegata dalle marginali.**

Validazione (errore relativo di Frobenius delle covarianze marginali attese, tempo / neuroni / condizioni, per S1 / S2 / S5): S1 0,000% / 0,000% / 0,000%; S2 0,000% / 0,000% / 0,000%; S5 0,000% / 0,000% / 0,000%. Media di 100 surrogati: S1 4,5% / 10,0% / 5,6%; S2 4,7% / 9,6% / 6,1%; S5 4,4% / 9,3% / 5,3%. Singolo surrogato (mediana): S1 23,1% / 78,7% / 43,9%; S2 26,1% / 76,6% / 46,7%; S5 22,9% / 75,2% / 42,4%.

Numeri per la slide (S1 / S2 / S5):

- medie per condizione, vantaggio Isomap − PCA a d = 3: +8,1 / +4,5 / +0,1 punti
- nullo TME (100 surrogati): mediana +8,0 / +6,6 / +12,5, 95° percentile +18,6 / +21,6 / +27,5
- p = 0,495 / 0,614 / 0,950
- lettura: i surrogati TME, gaussiani e senza struttura oltre le covarianze marginali, danno già un vantaggio di Isomap mediano di +8,0 / +6,6 / +12,5 punti; i dati non se ne staccano
- singolo trial (bin di FALCON), d = 3: dati +5,3 / +6,2 / +0,9; gemelli, media −9,2 / −9,7 / −9,0; gemello migliore −5,3 / −8,3 / −5,8; gemelli sotto i dati 5 / 5 / 5 su 5

Nullo di riferimento: TME (Elsayed & Cunningham 2017) con le tre covarianze marginali del tensore 50 × N × 16; per il singolo trial, 5 gemelli lineari e gaussiani. Il TME conserva la covarianza tra neuroni e quindi lo spettro PCA: non testa la dimensionalità lineare, solo ciò che va oltre le marginali.
Fonti: results/soglia/step10_tme.csv, results/soglia/step10_nullo.csv, results/soglia/step10_singolo.csv; figure results/soglia/step10_tme.png e results/soglia/step10_isomap_singolo.png.

## R7 · Verifica del p

Le permutazioni sono 200 (condizione 3_orologio, results/soglia/step3_orologio.csv), non 99: per la regola non si rilancia e la condizione 7b_orologio_999 non esiste. Il p minimo possibile è 1/201 = 0,005; il p osservato è 0,010 / 0,010 / 0,010 perché con il seme 0 una delle 200 estrazioni lascia i trial al loro posto in tutti e 5 i blocchi (il massimo del nullo coincide con il dato: 71,3 / 73,5 / 75,4 contro 71,3 / 73,5 / 75,4). Il verdetto di R7 resta "sì".

## Cosa cambia nelle slide

**Slide 5** (oggi i due numeri della quota condivisa sono "bin legacy", solo S1):

- quota condivisa per canale sui conteggi: 3,8% → 3,9 / 2,8 / 3,2% (S1 / S2 / S5, bin di FALCON; results/soglia/step8_quota.csv)
- quota condivisa con σ = 50 ms: 16,7% → 16,7 / 18,2 / 15,4% (results/soglia/step8_quota.csv)
- tolta l'etichetta "bin legacy" da questi due numeri.

**Slide 6** (k_PA oggi solo con σ = 50 ms):

- restano 19 / 17 / 15 (pipeline 02) e 11 / 9 / 11 (Gallego), riprodotti identici;
- da aggiungere: "su 9 preprocessing (σ 20-100 ms, con e senza z-score, radice): k_PA 9-21 / 3-20 / 7-16" e il verdetto R8 "esistenza robusta" (results/soglia/step8_sigma.csv).

**Slide 8** (oggi Isomap e TwoNN sono "bin legacy", solo S1):

- Isomap sul singolo trial, d = 3: +3,6 contro −9,6 (gemello migliore −5,3) → +5,3 / +6,2 / +0,9 contro −9,2 / −9,7 / −9,0 (gemello migliore −5,3 / −8,3 / −5,8), S1 / S2 / S5 (results/soglia/step10_singolo.csv);
- curva della figura (d = 1-10, S1): dati +4,7 / +3,4 / +5,3 / +4,1 / +2,4 / +2,3 / +0,8 / +0,3 / −0,6 / −1,0; gemelli (media) −4,3 / −7,2 / −9,2 / −11,6 / −12,9 / −14,2 / −15,4 / −15,9 / −16,5 / −17,2;
- TwoNN "da 7,5 a 67,7, uguale sul gemello" → R9: TwoNN su (a) da 1,7 a 20,8, gemelli da 1,7 a 30,1; verdetto R9 "previsione P2 non confermata" (results/soglia/step9_iddim.csv, results/soglia/step9_criteri.csv). Il setup cambia: 160 canali invece di 25 PC, nessuna finestra di Theiler, estrazioni di n punti;
- nuovo: medie per condizione contro il nullo TME, Isomap − PCA a d = 3 +8,1 / +4,5 / +0,1, p = 0,495 / 0,614 / 0,950; verdetto R10 "spiegata dalle marginali" (results/soglia/step10_tme.csv);
- messaggio della slide ("C'è struttura non lineare, ma modesta"): sul singolo trial i dati battono i 5 gemelli in 3 sessioni su 3; sulle medie per condizione il vantaggio di Isomap è spiegato dalle covarianze marginali (R10). Il messaggio va precisato: la struttura non lineare sul singolo trial supera un nullo gaussiano, quella delle medie per condizione non supera il TME.

## Analisi a posteriori

Nessuna analisi delle regole R8-R10 è stata rilanciata o modificata dopo aver visto i risultati. Le precisazioni P1-P8 sono state scritte e committate prima dei calcoli (1aa7c5d).

### R9b · A POSTERIORI: R9 con la finestra di Theiler

Chiesta da Valerio dopo aver visto R9, per controllare la lettura sulla "catena del tempo". Non ha un verdetto e non cambia R9 ("previsione P2 non confermata"). Tra i vicini di un punto non si contano i punti dello stesso trial (per le medie: della stessa condizione) entro la finestra; finestre 0 ms, 100 ms, 200 ms, 500 ms (0 = R9: controllo riprodotto). Stessi ingressi, estrazioni e n di R9; DANCo escluso.

| finestra | (a) stabile | (a) distinguibile dai gemelli | (b) stabile | (c) stabile | previsione di Altan |
| --- | --- | --- | --- | --- | --- |
| 0 ms | 0/12 | 11/12 | 0/12 | 0/12 | 0/12 |
| 100 ms | 8/12 | 11/12 | 10/12 | 12/12 | 0/12 |
| 200 ms | 2/12 | 12/12 | 3/12 | 8/12 | 0/12 |
| 500 ms | 2/12 | 12/12 | 3/12 | 7/12 | 0/12 |

Mediane da n = 500 a tutti i punti (S1 / S2 / S5):

- MLE con k = 10, (a) singolo trial: 0 ms: 21,9 → 1,7 / 20,5 → 1,7 / 21,9 → 1,7; 100 ms: 38,9 → 41,5 / 39,2 → 38,9 / 39,2 → 39,8; 200 ms: 42,4 → 67,9 / 43,2 → 66,3 / 42,6 → 65,5; 500 ms: 42,6 → 68,6 / 43,6 → 67,3 / 43,1 → 66,6
- MLE con k = 10, (b) GPFA: 0 ms: 7,5 → 1,6 / 7,0 → 1,5 / 7,6 → 1,6; 100 ms: 11,6 → 12,9 / 11,4 → 12,1 / 11,7 → 14,5; 200 ms: 13,3 → 23,6 / 13,3 → 24,6 / 12,9 → 23,8; 500 ms: 13,7 → 25,6 / 13,7 → 27,7 / 13,3 → 25,0
- TwoNN, (a) singolo trial: 0 ms: 2,1 → 20,1 / 2,1 → 20,5 / 2,2 → 20,8; 100 ms: 34,0 → 23,2 / 32,5 → 22,1 / 33,4 → 23,2; 200 ms: 47,8 → 159,6 / 49,1 → 156,0 / 47,6 → 157,2; 500 ms: 47,4 → 164,3 / 48,9 → 164,8 / 47,6 → 162,2
- CorrInt, (a) singolo trial: 0 ms: 19,5 → 16,9 / 20,5 → 15,3 / 20,8 → 14,9; 100 ms: 19,9 → 26,4 / 21,1 → 27,2 / 21,1 → 28,0; 200 ms: 20,1 → 26,4 / 21,1 → 27,5 / 21,1 → 28,3; 500 ms: 20,1 → 26,4 / 21,1 → 27,6 / 21,1 → 28,3

Lettura: cambio relativo mediano (sulle 3 sessioni) da n = 500 a tutti i punti, MLE con k = 10 su (a): 0 ms −92%; 100 ms +1%; 200 ms +54%; 500 ms +54%. Senza finestra la stima crolla con n (la catena del tempo); con 100 ms quasi non cambia; con finestre più larghe torna a salire. Il valore a cui la stima si ferma dipende quindi dalla finestra scelta: anche così nessuna dimensione intrinseca netta. Con le finestre ≥ 100 ms CorrInt dà sui dati valori più bassi dei gemelli; MLE con k = 10 più alti con 100 ms e più bassi con 200-500 ms.

Fonti: results/soglia/step9b_theiler_criteri.csv, results/soglia/step9b_theiler.csv, results/soglia/step9b_theiler.md; figura results/soglia/step9b_theiler.png.

# 04 esteso: verdetti (notte del 16/11, Passo 2c)

Regole: docs/notte_16_11/regole.md (scritte prima di guardare i numeri, commit d6ec7ea). Numeri: rep/tabelle/
19250108T110520_estesa.md (originale → rif. S1) e rep/19250108T110520/04_rep_estesa.out.ipynb (nella copia di
lavoro ~/tesi_h1_work). Esiti: **regge** / **non regge** / **terzo esito** (regge, ma dentro l'intervallo dei semi, o al
bordo del rumore, o pareggio per la regola del §14).

Da sapere per leggere i confronti: con i bin di FALCON cambiano anche i **trial di test dei 5 blocchi**. I blocchi sono
fatti da `GroupKFold` sui punti di valutazione (un bin di movimento ogni 100 ms), che passano da 1106 a 1099; la
divisione greedy per trial cambia di conseguenza (blocco 0: [3, 8, 14] → [3, 14, 15]; così gli altri). Era già così
nella replica del 29/10. Ogni differenza originale → rif. S1 qui sotto somma quindi il binning e una diversa scelta dei
trial di test: non è un effetto del solo spostamento di 20 ms.

## Controllo (Passo 2a)

- **Celle fino al §13.4 uguali alla replica del 29/10** (rep/19250108T110520/04_rep.out.ipynb, celle 0-143):
  80 celle con lo stesso codice, 80 con le stesse uscite (a parte le righe "Allenamenti: … riletti dal disco").
  Le 13 celle con codice diverso (intestazione, caricamento con `bins="falcon"`, definizioni delle celle tolte allora)
  danno anch'esse le stesse uscite; l'unica riga diversa è un testo scritto a mano nel sorgente (cella delle
  finestre, "Nel 03 … consistenza per versione 0.109, 0.122, 0.144", corretto il 29/10 nel sorgente di lavoro).
- **Basi a 12 trial e tesi** (Tabelle 5.2-5.4): i valori del 04 esteso sono quelli della colonna "rif. S1" di
  rep/tabelle/confronto.csv, cioè quelli della tesi: fase (tetto) GPFA alla pari 49.9, LFADS 45.7 (5 semi, 44.9-46.4),
  FA 21.2; bit per spike FA 0.0357, GPFA 0.0426, LFADS 0.0389 (5 semi), GPFA + Poisson 0.0479, smoothing + GLM 0.0417.
  Nessuna differenza da spiegare. Dove la tesi dà gli stessi modelli con 3 semi (2 × 2 del §14.5, curva del §13.5)
  i valori sono LFADS 45.3 (44.9-45.9) e 0.0388: stessi modelli, semi 0-2 invece di 0-4.
- Nessun errore nelle 202 celle; cache: 2.055 archivi scritti stanotte, nessuno troncato (controlla_cache.py).

## §7 · CEBRA: sensibilità e alternative (regole §5)

| id | originale | bin di FALCON | esito |
|---|---|---|---|
| 7a.1 numero di dimensioni conta di più | 8 dim +7.8, 16 dim +6.5 | 8 dim +7.8 (+8.3 +7.3 +7.9), 16 dim +8.7 (+8.7 +8.7 +8.5): la differenza più grande, positiva con 3 semi | **regge** |
| 7a.2 CEBRA vale UMAP e supera la PCA a parità di coordinate | 7 coord.: 43.9 / 43.3 / 39.0; 15: 42.6 / 43.6 / 40.7 | 7 coord.: 42.5 / 39.8 / 35.3 (CEBRA − UMAP +2.7); 15: 43.3 / 39.5 / 39.5 (**+3.8**) | **non regge** per "vale UMAP" a 15 coordinate: CEBRA è sopra UMAP di 3.8 punti, oltre il rumore (±3.0). "Supera la PCA" regge (PCA fuori dall'intervallo dei semi) |
| 7a.3 distanza euclidea +4.3, pari a CEBRA 4 dim (coseno) | +4.3 (+5.0 +4.2 +3.9); 40.4 contro 40.4 | +3.1 (+3.9 +2.7 +2.7); 37.7 contro 40.3 | **non regge** per "pari a CEBRA 4 dim": 2.6 punti sotto (soglia ±2.0). Positiva con 3 semi: regge |
| 7a.4 la temperatura non conta | +1.5, +0.1, +0.7 | +0.7 (−0.8 +4.3 −1.5), +0.9 (+1.2 +1.8 −0.5), +0.8 (+1.5 −0.3 +1.3): segni misti | **regge** |
| 7a.5 la finestra conta poco; 720 ms +2.5 con 3 semi | −1.0, +1.2, +2.5 | −0.7 (segni misti), +1.6 (segni misti), +2.7 (+1.7 +5.5 +1.0, positiva con 3 semi) | **regge** |
| 7a.6 5000 passi −2.0 con 3 semi: allenare di più peggiora | 5000: −2.0 (−1.2 −3.1 −1.7) | 5000: **+2.7** (+4.6 +1.7 +1.7); 2000: +1.7 (tutti positivi); 500: +0.5 (segni misti) | **non regge**: con i bin di FALCON allenare di più non peggiora, migliora leggermente con tutti e 3 i semi |
| 7b.1 160 canali senza PCA entro il rumore | −1.3 | +0.1 (−0.9 +3.1 −2.0) | **regge** |
| 7b.2 conteggi grezzi: CEBRA quasi uguale, UMAP e classificatore al caso | −2.1; UMAP 15.4, classificatore 16.8 | −2.2; UMAP 14.0, classificatore 15.3 | **regge** |
| 7b.3 fattori GPFA l'input migliore; CEBRA ~8 punti sotto UMAP e classificatore | +7.0; 43.1 contro 51.0 e 50.7 | +6.5 (+6.4 +9.8 +3.3), il più alto; 41.1 contro 49.8 e 50.2 | **regge** |
| 7b.4 solo bin di movimento: le pause aiutano | −6.7 | −6.2 (−8.7 −5.0 −4.9) | **regge** |
| 7c.1 nessuna etichetta batte CEBRA-Time | 25.3 / 31.5 / 30.2 / 32.7 contro 36.1 | 22.8 / 28.6 / 27.1 / 31.4 contro 34.6 | **regge** |
| 7c.2 togliere le posizioni fa guadagnare 6 punti | +6.2 | +5.8 | **regge** |
| 7c.3 mano e polso non aggiungono | −1.3 | −1.5 | **regge** |
| 7c.4 fasi: CEBRA-B sotto CEBRA-Time; LDA ~10 punti meglio e sopra UMAP 2 coord. | 32.7; LDA 43.2; UMAP 41.2 | 31.4; LDA 40.8 (+9.4); UMAP 39.6 (39.1-40.2) | **regge** |
| 7c.5 PLS come la PCA a 2 componenti | 27.3 e 25.4 contro 26.0 | 26.8 e 26.9 contro 27.7 | **regge** |

### §8 · "Che cosa abbiamo imparato su CEBRA" (punti 1, 3, 6, 7, 8)

| punto | esito | perché |
|---|---|---|
| 1 · con 2-3 coordinate CEBRA-Time tra Isomap e UMAP; con 7 vale UMAP e arriva al tetto | **terzo esito** | l'ordine delle medie regge (2 coord.: Isomap 34.0 < CEBRA 35.5 < UMAP 39.6; 3: 36.8 < 40.3 < 40.9), ma a 2 coordinate Isomap (34.0) cade nell'intervallo dei semi di CEBRA (33.0-37.3) e a 3 gli intervalli di CEBRA (38.7-41.6) e UMAP (40.3-41.5) si sovrappongono. Con 7 coordinate CEBRA 42.5, UMAP 39.8 (+2.7, "vale" entro il rumore), tetto dei 25 PC 41.4 (raggiunto) |
| 3 · overfitting: allenare di più peggiora anche sui trial di test (§3.2, §6.2, §7a) | **non regge** per il §7a (vedi 7a.6); §3.2 e §6.2 non sono stati rifatti (la griglia del §3 e le iterazioni del §6 restano quelle del primo binning) |
| 6 · conteggi grezzi il punto di forza; sui fattori GPFA 8 punti sotto il classificatore | **regge** | −2.2 e UMAP 14.0; 41.1 contro 50.2 (9.1 punti) |
| 7 · CEBRA-Behavior non batte il lineare con le stesse etichette | **terzo esito**, come nell'originale | con le fasi 31.4 contro LDA 40.8; con posizione + velocità a 2 coordinate 23.8 contro PLS 26.8, ma a 3 coordinate 30.3 (28.3-32.4) contro PLS 29.5: la PLS cade nell'intervallo dei semi (nell'originale 28.7, 27.3-30.1, contro 28.3: lo stesso) |
| 8 · l'orologio sopra ogni mappa sui 25 PC | **regge** | orologio 50.1 (era 48.5); il massimo sui 25 PC è CEBRA a 8 dimensioni 42.5 e il tetto alla pari 43.6. Nota: l'orologio ora pareggia il classificatore sui 25 fattori GPFA (50.2) |

## §13.5-13.7 · Quanti trial servono (regole §6)

| id | originale | bin di FALCON | esito |
|---|---|---|---|
| 13.1 LFADS sotto la GPFA a ogni quantità, nessun seme sopra | 6.0 / 7.2 / 5.2 / 4.5 punti | 7.3 [6.6, 7.8] / 5.3 [5.1, 5.6] / 4.5 [3.2, 6.1] / 4.6 [4.1, 5.0]; nessun seme sopra | **regge** |
| 13.2 con più trial LFADS guadagna più della GPFA | fase +6.3 contro +4.7; nascosti +0.0159 contro +0.0080 | fase +3.6 (41.7 → 45.3) contro +1.0 (48.9 → 49.9); nascosti +0.0180 contro +0.0111 | **regge** |
| 13.3 la GPFA con 4 trial quanto LFADS con 12 | 46.7 contro 47.0 (45.9-47.7) | 48.9 contro 45.3 (44.9-45.9) | **regge** (più forte: la GPFA con 4 trial sta sopra LFADS con 12) |
| 13.4 i primi 3 fattori di LFADS non migliorano | 20-23% contro 30-32% | LFADS 22.1 / 20.9 / 19.2 / 20.1 (−2.0 da 4 a 12) contro GPFA 28.5 / 32.4 / 31.8 / 31.7; distanze 6.4 / 11.5 / 12.6 / 11.6 | **regge** |
| 13.5 la regola delle 200 epoche non penalizza LFADS | 39.8 contro 40.7; 0.0142 contro 0.0228 | 40.4 contro 41.7; 0.0082 contro 0.0209 | **regge** |
| 13.6a sui nascosti la distanza si accorcia con regolarità | 0.0114 → 0.0084 → 0.0050 → 0.0035 | 0.0106 → 0.0065 → 0.0046 → 0.0037 | **regge** |
| 13.6b LFADS sopra la GPFA in 0/15 a 4, 7, 10 trial e 1/15 a 12 | 0, 0, 0, 1 su 15 | 0, 0, **1**, **3** su 15 | **non regge** (la frase sui conteggi): a 12 trial 3 casi su 15 (blocco × seme) |
| 13.7 la classifica sui nascosti | smoothing + GLM sotto LFADS a 4 trial e sopra a 10-12; LFADS sopra la FA solo da 10; GPFA + Poisson la migliore | stessi ordini (4 trial: 0.0050 < 0.0209; 10: 0.0388 > 0.0368; 12: 0.0417 > 0.0388; LFADS sotto la FA a 7, 0.0318 < 0.0328, sopra a 10; GPFA + Poisson in testa a ogni quantità) | **regge** |
| 13.8 la distanza si accorcia ma entro la sessione non si chiude | | 13.1 e 13.6a reggono; a 12 trial LFADS sotto la GPFA su entrambe le misure | **regge** |

## §14 · La regola del §12 (regole §4): semi sopra la GPFA alla pari con gli stessi fattori

| variante | misura | originale | bin di FALCON | categoria |
|---|---|---|---|---|
| §14a fattori 10 | nascosti | 1 su 3 | 2 su 3 | pareggio → pareggio (uguale) |
| §14a altre varianti (fattori 40, generatore 32 e 128, KL × 0.1, L2 × 10) | entrambe | 0 su 3 | 0 su 3 | non cambia (uguale) |
| §14b **pezzi da 400 ms** | nascosti | 2 su 3 (0.0423 contro 0.0420) | **3 su 3** (0.0435 [0.0431, 0.0438] contro 0.0422) | pareggio → **cambia il verdetto** |
| §14b pezzi da 1 s | entrambe | 0 su 3 | 0 su 3 | non cambia (uguale) |
| §14b controller | nascosti | 3 su 3 (0.0631) | 3 su 3 (0.0649) | cambia → cambia (uguale) |
| §14b controller | fase | 0 su 3 (41.8) | 0 su 3 (39.6) | non cambia (uguale) |
| §14c VAE per bin | entrambe | sotto la FA e la GPFA | 17.1 e 0.0345, sotto la FA (21.2, 0.0357) | non cambia (uguale) |
| §14c LFADS + Poisson contro GPFA + Poisson | nascosti | 0 su 5 | 0 su 5 (0.0407 contro 0.0479) | non cambia (uguale) |
| §14d 28 trial, senza controller | fase | 2 su 3 (51.7 contro 51.1) | **1 su 3** (50.6 [49.7, 52.0] contro 51.2; la media ora è sotto) | pareggio → pareggio (uguale categoria, segno della media rovesciato) |
| §14d 28 trial, senza controller | nascosti | **3 su 3** (0.0460 contro 0.0449) | **2 su 3** (0.0448 [0.0441, 0.0452] contro 0.0451) | **cambia → pareggio** |
| §14d 28 trial, con il controller | nascosti | 3 su 3 (0.0742) | 3 su 3 (0.0748) | cambia → cambia (uguale) |
| §14d 28 trial, con il controller | fase | 0 su 3 (45.8) | 0 su 3 (45.0) | non cambia (uguale) |

**In sintesi.** Con i bin di FALCON il verdetto del §12 cambia ancora sui canali nascosti con il controller (12 e 28
trial, 3 semi su 3), **non più** con i soli dati in più (28 trial: pareggio, 2 semi su 3, media 0.0448 contro 0.0451),
e **in più** con i pezzi da 400 ms (12 trial, 3 semi su 3: 0.0435 contro 0.0422 della GPFA sugli stessi pezzi). Sulla
fase nessuna variante porta LFADS sopra la GPFA con 3 semi; con 28 trial la media di LFADS ora sta sotto (50.6 contro
51.2).

Nota sul §14a: le iperparametrizzazioni del §3 (CEBRA) e la griglia del §11b (LFADS) non sono state rifatte: sono
quelle scelte con il primo binning (BEST_CFG (0.05, 0.3, 0.0), N_ITER 1000, N_EP_LF 200). Da dire nella stesura (6.4).

# Notte del 16/11 · regole scritte prima dei calcoli

Scritte il 16/11/2026 alle 16:50, prima di qualunque allenamento o esecuzione del 04 esteso. Valgono per il
Passo 2 (verdetti del 04 esteso) e per il Passo 4 (frasi della stesura). Non si cambiano dopo aver visto i numeri;
se un caso non è previsto, la scelta si scrive nel resoconto come presa a posteriori.

## 1 · Che cosa si confronta

- **Originale**: il notebook 04_deep (notebooks/04_deep.ipynb), sessione 19250108T110520 (S1_set_1), caricata con
  `bins="legacy"` (il bin k conta gli spike nei 20 ms *dopo* il campione k).
- **Rif. S1 (bin di FALCON)**: il 04 esteso di stanotte (rep/19250108T110520/04_rep_estesa.out.ipynb), stessa
  sessione caricata con `bins="falcon"` (il bin k conta gli spike nei 20 ms *prima* del campione k, come FALCON).
- **Tutto il resto è uguale**: stesso sorgente del notebook (notebooks/.src_04_deep.py, con i soli `bins` cambiati),
  stessi semi (CEBRA 0-2 nel §7, 0-4 nel §4; LFADS 0-2 nel §13b e nel §14, 0-4 nel §12), stessi blocchi di trial,
  stessi iperparametri. I valori che nel 04 vengono da una scelta (§3: 1000 passi di CEBRA; §6.2: 1000 passi di
  CEBRA-Behavior; §11b: dropout 0.05, KL × 0.3, CD 0.0, 200 epoche) sono **fissati** come nella replica del 29/10 e
  **non** si scelgono di nuovo: erano stati scelti con i bin vecchi.
- Le sezioni confrontate stanotte: §7 (7a, 7b, 7c), §8, §13.5-13.7, §14 (14a, 14b con i tre controlli del
  controller, 14c, 14d), §15. Le celle fino al §13.4 (tranne §7-§8) sono già nella replica del 29/10 e devono dare
  gli stessi numeri (Passo 2a).

## 2 · I tre esiti

Per ogni conclusione (del notebook o della stesura) l'esito è uno di tre:

1. **regge**: ogni confronto e ogni ordine che la frase afferma resta vero con i numeri nuovi, e (se la frase
   confronta modelli con semi) il margine è fuori dall'intervallo dei semi, come definito sotto;
2. **non regge** (cambia): almeno un confronto o un ordine che la frase afferma si rovescia con i numeri nuovi
   (il segno della differenza tra medie cambia), oppure una frase "con tutti e 3 i semi" / "in tutti i 5 semi" /
   "in nessun caso" non è più vera nel conteggio dei semi, oppure una frase "entro il rumore" esce dal rumore
   (definito al §3);
3. **regge, ma dentro l'intervallo dei semi**: il segno della differenza tra le medie è quello che la frase
   afferma, ma l'ordine non vale per ogni seme. Si riconosce così:
   - confronto tra un modello con semi (CEBRA, LFADS, UMAP) e un valore unico (GPFA, FA, PCA, orologio, tetto):
     il valore unico cade **dentro** l'intervallo minimo-massimo dei semi del modello (estremi compresi);
   - confronto tra due configurazioni con gli stessi semi, fatto seme per seme (§7, §14): le differenze seme per
     seme **non hanno tutte lo stesso segno** della differenza tra le medie (un seme a 0 o di segno opposto basta);
   - confronto tra due modelli con semi non appaiati (per esempio LFADS 5 semi contro UMAP 5 semi): gli
     intervalli minimo-massimo dei due si sovrappongono.
   Se una frase afferma esplicitamente "con tutti e 3 i semi" e il conteggio scende, l'esito è **non regge**, non il
   terzo: la frase afferma il conteggio.

Una frase senza confronti (solo un valore) **regge** se il numero cambia ma la frase non dice nulla che dipenda dal
suo ordine rispetto ad altri; si aggiorna solo il numero. Una frase con più confronti prende l'esito peggiore tra i
suoi confronti (non regge < terzo esito < regge).

Gli stessi tre esiti e le stesse definizioni valgono per le frasi della stesura nel Passo 4a.

## 3 · Il rumore tra semi (frasi "entro il rumore", "cambia poco", "non conta")

Il §7 lo dice in testa: "Differenze di 2-3 punti restano dentro il rumore". Una frase che dice che una variante
**non conta** o è **entro il rumore** rispetto alla principale:
- **regge** se le differenze seme per seme non hanno tutte lo stesso segno, oppure se la media è entro ±2.0 punti;
- **non regge** se le 3 differenze hanno tutte lo stesso segno **e** la media supera 3.0 punti in valore assoluto;
- negli altri casi (stesso segno, media tra 2.0 e 3.0 punti) l'esito è il terzo: "regge, ma al bordo del rumore",
  e la frase proposta lo dice.
Per i bit per spike (§13b, §14) la soglia corrispondente non c'è nel notebook: per le frasi "entro il rumore" sui
nascosti vale solo il criterio del segno dei semi.

## 4 · La regola del §14, come è scritta nel notebook (cella 198 del sorgente)

> **La regola, fissata prima di guardare**: il verdetto del §12 cambia se una variante porta LFADS **sopra la GPFA
> alla pari con lo stesso numero di fattori**, con tutti e 3 i semi, su una delle due misure (tetto della fase o
> nascosti). Per le varianti con 10 e 40 fattori stimiamo anche la GPFA alla pari con 10 e 40 fattori.

Applicazione stanotte, per ogni variante del §14a, §14b, §14c (VAE e regressione di Poisson: per il §14.6 il
confronto è con la GPFA con la stessa regressione, come nel notebook, in tutti i 5 semi) e §14d:
- **cambia il verdetto**: 3 semi su 3 sopra la GPFA alla pari con gli stessi fattori su una misura;
- **pareggio** (terzo esito): 1 o 2 semi su 3 sopra, oppure la media sopra ma non tutti i semi (è il caso "2 semi
  su 3, pareggio per la regola" del §14.8 originale);
- **non cambia**: 0 semi su 3 sopra.
Il confronto originale → rif. S1 di ogni variante dice se il suo esito è lo stesso (stessa categoria) o diverso.

## 5 · Quando "cambia" una conclusione del §7 (dalle Letture del notebook)

Ogni punto è una conclusione delle Letture del §7a (cella 88), §7b (cella 91), §7c (cella 94) e del riepilogo del
§8 (cella 98). Differenze "seme per seme" rispetto alla principale con i semi 0-2, come nel notebook.

| id | conclusione (originale) | regge se, con i bin di FALCON |
|---|---|---|
| 7a.1 | "Il numero di dimensioni è la scelta che conta di più" (8 dim +7.8, 16 dim +6.5) | 8 o 16 dimensioni danno la differenza media più grande tra le varianti del §7a esclusa la distanza euclidea (che è un altro modo di avere più coordinate), positiva con tutti e 3 i semi |
| 7a.2 | "A parità di coordinate libere CEBRA-Time vale UMAP e supera la PCA" (7 coord.: 43.9 contro 43.3 e 39.0; 15 coord.: 42.6 contro 43.6 e 40.7) | "vale UMAP": la differenza CEBRA − UMAP a 7 e a 15 coordinate è entro ±3.0 punti (rumore del §3); "supera la PCA": CEBRA > PCA a 7 e a 15 coordinate. Terzo esito se la PCA cade dentro l'intervallo dei semi di CEBRA |
| 7a.3 | "Distanza euclidea: +4.3, da +3.9 a +5.0", pari a CEBRA a 4 dimensioni con il coseno (§4) | differenza positiva con tutti e 3 i semi; "lo stesso valore": entro ±2.0 punti da CEBRA a 4 dimensioni del §4 della replica |
| 7a.4 | "La temperatura non conta" (τ = 0.1 +1.5, 2.25 +0.1, imparata +0.7) | ogni variante di τ è "entro il rumore" secondo il §3 |
| 7a.5 | "La finestra della rete conta poco": senza finestra −1.0, 100 ms +1.2, 720 ms +2.5 positivo con 3 semi | offset1 e offset5 entro il rumore (§3); offset36 positivo con 3 semi (se non lo è più, la frase "positivo con tutti e tre i semi" non regge, ma la conclusione "conta poco" regge se è entro il rumore) |
| 7a.6 | "I passi: 5000 −2.0 (negativo con tutti e tre i semi). Allenare di più peggiora" | 5000 passi negativo con tutti e 3 i semi; 500 e 2000 entro il rumore |
| 7b.1 | "160 canali senza PCA: −1.3, entro il rumore" | entro il rumore (§3) |
| 7b.2 | "Conteggi grezzi: CEBRA quasi come con i dati smussati (−2.1), UMAP e il classificatore al caso" | CEBRA perde al massimo 3.0 punti (media), e UMAP e il classificatore sui conteggi grezzi restano sotto il 20% (caso 12.5%, classe più frequente 17.9%) |
| 7b.3 | "Fattori GPFA: +7.0, l'input migliore anche per CEBRA; ma UMAP e il classificatore sullo stesso input stanno ~8 punti sopra" | positivo con 3 semi e il più alto dei quattro input; CEBRA sotto UMAP e sotto il classificatore sugli stessi fattori |
| 7b.4 | "Solo i bin di movimento: −6.7, le pause aiutano" | negativo con tutti e 3 i semi |
| 7c.1 | "Nessuna delle etichette provate fa meglio di CEBRA-Time senza etichette" | ogni CEBRA-Behavior (posizione + velocità, solo velocità, mano e polso, fasi) ha la media sotto CEBRA-Time semi 0-2 |
| 7c.2 | "Togliere le posizioni fa guadagnare 6 punti" | solo velocità > posizione + velocità (media), con differenza > 3.0 punti (fuori dal rumore) |
| 7c.3 | "Tenere solo mano e polso non aggiunge altro" | mano e polso − solo velocità entro ±3.0 punti o negativo |
| 7c.4 | "Con le fasi CEBRA-Behavior sotto CEBRA-Time; la LDA ~10 punti meglio, e sopra UMAP con 2 coordinate" | CEBRA-Behavior (fasi) < CEBRA-Time; LDA 2 comp. > CEBRA-Behavior (fasi) di più di 3.0 punti; LDA 2 comp. > UMAP 2 coord. |
| 7c.5 | "La PLS con le velocità vale quanto la PCA con 2 componenti" | PLS (le due) entro ±3.0 punti dalla PCA a 2 componenti |
| 8.x | i punti 1, 3, 6, 7 e 8 di "Che cosa abbiamo imparato su CEBRA" | ogni confronto che il punto afferma, con le regole qui sopra; il punto 8 ("l'orologio sopra ogni mappa sui 25 PC") regge se l'orologio è sopra tutti i metodi sui 25 PC della tabella del §8 |

## 6 · Quando "cambia" una conclusione del §13.5-13.7 (Letture delle celle 192, 194, 197)

| id | conclusione (originale) | regge se, con i bin di FALCON |
|---|---|---|
| 13.1 | "LFADS resta sotto la GPFA a ogni quantità di dati" sulla fase (distanza 6.0 / 7.2 / 5.2 / 4.5 punti) e "nessun seme di LFADS arriva alla GPFA" | a 4, 7, 10 e 12 trial la media di LFADS (tetto) < GPFA alla pari, e nessun seme sopra (se un seme arriva sopra: terzo esito per "resta sotto", non regge per "nessun seme") |
| 13.2 | "Con più trial LFADS guadagna più della GPFA" (fase: +6.3 contro +4.7; nascosti +0.0159 contro +0.0080 da 4 a 12 trial) | guadagno di LFADS da 4 a 12 trial > guadagno della GPFA, su ognuna delle due misure |
| 13.3 | "La GPFA ha bisogno di pochi dati: con 4 trial quanto LFADS con 12" (46.7 contro 47.0) | GPFA a 4 trial entro l'intervallo dei semi di LFADS a 12 trial, o sopra la sua media |
| 13.4 | "I primi 3 fattori ordinati di LFADS non migliorano con i dati" (20-23% contro 30-32% della GPFA) | LFADS primi 3 sotto la GPFA primi 3 a ogni quantità, con distanza ≥ 5 punti, e variazione di LFADS da 4 a 12 trial entro ±3.0 punti |
| 13.5 | "La regola delle 200 epoche non penalizza LFADS": a 4 trial con i passi del §12 va peggio (39.8 contro 40.7; 0.0142 contro 0.0228) | il controllo con i passi del §12 ha la media sotto quella con 200 epoche, su entrambe le misure |
| 13.6 | "Sui nascosti la distanza tra GPFA e LFADS si accorcia con regolarità" (0.0114 → 0.0084 → 0.0050 → 0.0035) e "LFADS supera la GPFA alla pari in 0 su 15 casi a 4, 7, 10 trial, 1 su 15 a 12" | la distanza (GPFA − LFADS) decresce a ogni passo 4 → 7 → 10 → 12 ed è positiva a 12; i conteggi dei casi sopra la GPFA restano ≤ 1 su 15 a ogni quantità (altrimenti non regge la frase sui conteggi) |
| 13.7 | La classifica: "smoothing + GLM sotto LFADS a 4 trial, sopra a 10 e 12; LFADS supera la FA solo da 10 trial; la GPFA con la regressione di Poisson la migliore a ogni quantità" | ogni ordine elencato vale con le medie dei semi |
| 13.8 | Il §13 nel complesso: "con più trial la distanza si accorcia, ma entro i dati di questa sessione non si chiude" | 13.1 e 13.6 reggono (anche col terzo esito) e a 12 trial LFADS è ancora sotto la GPFA su entrambe le misure |

## 7 · Le frasi della stesura (Passo 4a)

- Una frase **non regge** se il numero nuovo cambia un confronto o un ordine che la frase afferma (esempi: "LFADS
  51.7 contro 51.1 della GPFA", "supera la GPFA con 3 semi su 3", "nessuna supera i 25 PC", "da d = 10 Isomap scende
  sotto PCA"). Si propone la frase riscritta, con il motivo; va in cima al resoconto.
- **Terzo esito**: come al §2 (un valore unico dentro l'intervallo dei semi del modello con semi; intervalli
  sovrapposti; differenze seme per seme di segno misto). La frase proposta attenua il confronto ("alla pari, entro
  la variazione tra semi").
- Un numero che cambia senza toccare confronti: **regge**, si aggiorna solo il numero (e si toglie il †).
- Il confronto si fa sulla stessa grandezza con lo stesso protocollo (stessa tabella, stessi semi). Dove la stesura
  dà la stessa grandezza con protocolli diversi (es. LFADS sotto GPFA: 4.2 con 5 semi, 4.4 nel 2 × 2 del §14.5 con 3
  semi, 4.5 nella curva del §13.5), ogni frase si confronta con il suo protocollo e non si unificano.

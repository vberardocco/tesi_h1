# Mappa dei † e del testo che dipende dagli stessi calcoli (notte del 16/11)

Stato: **A1-A28 compilate** (17/11, 01:00). Prima: scheletro (Passo 1.3, 16/11 sera). Valori nuovi solo dove erano già con i bin di FALCON nelle repliche del
29/10; gli altri arrivano dal 04 esteso (Passo 2) e dal 03 rieseguito (Passo 3d). Esiti secondo
docs/notte_16_11/regole.md (regge / non regge / regge, ma dentro l'intervallo dei semi).

Doc: **L** = "Tesi H1 - lettura" (0772f208…, tab cap. 5 `efe9eb1d-ed3a`, cap. 6 `0f922c7e-6e96`, Abstract/App.
`a0428fe8-9180`, Checks `9a842155-3300`); **X** = "Tesi H1 - LaTeX" (c380d59a…, cap. 5 `a1d48e0f-f4e8`, cap. 6
`94e6c4bc-cabc`, Abstract/App. `dd082a17-bf7b`, Sources and notes `a668c033-93fc`). I blocchi indicati sono quelli del
doc L alla lettura delle 16:45 (rev 5 del cap. 5, rev 8 del cap. 6); prima di scrivere si rileggono.

Ricerca del 16/11 alle 16:45: nel doc L, "†" compare solo nei tab cap. 5 (27 volte, più la frase che lo definisce) e
cap. 6 (1 volta); nessuno nel tab Abstract/App. (la Tabella C.3 ha "with our first binning" nella didascalia) né nel
tab Checks (la nota "Valori con †" lo nomina a parole). Nel doc X, tab Sources and notes: il "†" nella frase iniziale e
in 7 righe della tabella "Numero → file". La ricerca di "dagger" nel doc X va rifatta al Passo 4 (blocchi di codice).

Struttura del doc X (letta il 16/11 alle 17:40): ogni sezione è **un solo blocco di codice** con il LaTeX della
sezione, il † è scritto `$^\dagger$` (nel segno meno: `$-0.0181^\dagger$`). Cap. 5 (rev 8): apertura `mnrw6kfzxm8.230` (la
frase che definisce il †), 5.1 `.1083`, 5.2 `.8219`, 5.3 `.11434`, 5.4 `.14125`, 5.5 `.19880`, 5.6 `.22691`, 5.7
`.26154` (5.7.1 `.28532`, 5.7.2 `.29921`, 5.7.3 `.31303`), 5.8 `.33073`, 5.9 `.36843`. Cap. 6 (rev 8): apertura `.108`, 6.1 `.900`, 6.2 `.3011`, 6.3 `.5262`, 6.4 `.7360`, 6.5 `.9585`, 6.6
`.10760`. Didascalie e tabelle stanno dentro gli stessi blocchi (`\caption{…}`, `tabular`).

## A · I 28 † (cap. 5 e cap. 6)

| # | blocco (L) | frase com'è (parte con †) | vecchio → nuovo | fonte del nuovo | esito | frase proposta |
|---|---|---|---|---|---|---|
| A1 | cap.5 `.1458` (5.1) | "With windows taken at random times it stays between 49.5 and 51.6†." | 49.5-51.6 → **49.5-52.1** (49.5 / 50.4 / 52.1 / 51.6 con 1, 2, 4, 7 ripetizioni) | rep/19250108T110520/02_rep.out.ipynb cella 39 (S2 51.1/51.1/50.4/50.6; S5 47.6/47.7/49.0/48.7) | **regge** (la frase dice che con finestre casuali il PR non scende: resta vero; cambia solo l'estremo alto, 52.1 con 4 ripetizioni) | "With windows taken at random times it stays between 49.5 and 52.1 (50.4 to 51.1 in S2 and 47.6 to 49.0 in S5)." |
| A2 | cap.5 `.7955` (5.2) | "…the roughness of the PCA and FA projections is 6.9 and 7.09†." | 6.9 → **6.95** (6.9453); 7.09 = 7.0871 invariato | 02_rep.out.ipynb cella 66 (§10.5): S2 6.7156 e 6.7277, S5 5.7806 e 5.7409 | **regge** (stessi valori; 6.9 diventa 6.95, con la precisione di 7.09) | "Without smoothing the roughness of the PCA and FA projections is 6.95 and 7.09 (6.72 and 6.73 in S2, 5.78 and 5.74 in S5)." |
| A3 | cap.5 `.7955` | "Smoothing lowers it to 0.012†" | 0.012 = 0.0122 invariato | 02_rep cella 66: S2 0.0117, S5 0.0100 | **regge** (valore identico) | "Smoothing lowers it to 0.012 (0.012 and 0.010 in S2 and S5) and GPFA to 0.0108 (0.0044 and 0.0049 in S2 and S5)." |
| A4 | cap.5 `.10554` (5.3) | "the classifier reaches 32.4%† from PCA" | 32.4 → **30.9** | 04_rep.out.ipynb cella 10, colonna "qui" | **regge** ("the nonlinear maps keep more of the phase than PCA": 36.8 e 40.9 contro 30.9) | "In S1 with d = 3 the classifier reaches 30.9% from PCA, 36.8% from Isomap and 40.9% from UMAP (40.3 to 41.5 over the seeds)." |
| A5 | cap.5 `.10554` | "36.0%† from Isomap" | 36.0 → **36.8** | 04_rep cella 10 | regge (vedi A4) | (nella frase di A4) |
| A6 | cap.5 `.10554` | "42.6%† from UMAP (41.9 to 43.2 over the seeds)" | 42.6 (41.9-43.2) → **40.9 (40.3-41.5)** | 04_rep cella 10 | regge (vedi A4) | (nella frase di A4) |
| A7 | cap.5 `.10554` | "None of them exceeds the 42.2%† of the 25 PCs" | 42.2 → **41.4** | 04_rep cella 10 | **regge, ma dentro l'intervallo dei semi** (regole §2: il valore unico 41.4 cade nell'intervallo dei semi di UMAP, 40.3-41.5). Con i numeri vecchi la frase era falsa (UMAP 42.6 > 42.2) | "None of them exceeds on average the 41.4% of the 25 PCs on which they are fitted; the best UMAP seed reaches it (41.5%)." |
| A8 | cap.5 `.10554` | "From d = 10 Isomap falls below PCA, 38.9% against 41.7%†." | 38.9 / 41.7 → **38.1 / 38.5** (d = 25: 39.4 / 41.4; d = 5: 38.6 / 33.4) | 03 rieseguito (rep/notte_16_11/nb/03_geometric_figen.out.ipynb nella copia di lavoro, cella 35; registro replica_03) | **regge** (Isomap sotto la PCA da d = 10, ma a d = 10 di soli 0.4 punti; valori unici, senza semi) | Paragrafo .10554 intero, una scheda con A4-A8: "In S1 with d = 3 the classifier reaches 30.9% from PCA, 36.8% from Isomap and 40.9% from UMAP (40.3 to 41.5 over the seeds). None of them exceeds on average the 41.4% of the 25 PCs on which they are fitted; the best UMAP seed reaches it (41.5%). From d = 10 Isomap falls below PCA, 38.1% against 38.5%." |
| A9 | cap.5 `.10995` | "UMAP also preserves more neighbours … 38.6% against 12.0% and 14.6%†" | 38.6 / 12.0 / 14.6 → **38.9 / 11.8 / 14.9** | 03 rieseguito, cella 59 (vicini conservati, d = 3, dati veri; UMAP media di 5 semi) | **regge** | Paragrafo .10995, una scheda con A9-A10: "…at d = 3: 38.9% against 11.8% and 14.9%. It does the same on the surrogates, 32.8% against 9.8% for PCA…" |
| A10 | cap.5 `.10995` | "…on the surrogates, 32.6% against 9.8%† for PCA" | 32.6 / 9.8 → **32.8 / 9.8** | 03 rieseguito, cella 59 (gemelli) | **regge** | (in A9) |
| A11 | cap.5 `.13960` (5.4) | "Without time FA reaches 25.8%†" | 25.8 → **21.2** | 04_rep_estesa.out.ipynb §14.5 (= Tabella 5.3) | **regge** (VAE 17.1, 16.3-17.6, sotto la FA 21.2; LFADS 45.3, 44.9-45.9, sotto la GPFA 49.9; il tempo vale 28.7 e 28.2 punti, dentro "25 to 30") | Paragrafo intero, una scheda: "Without time FA reaches 21.2% and the per-bin autoencoder 17.1%. With time GPFA reaches 49.9% and LFADS 45.3%. Modelling time is worth 25 to 30 points. The nonlinear map adds nothing, with or without time. The held-out channels in the right panel give the same order: 0.0357 and 0.0345 without time, 0.0426 and 0.0388 with time." |
| A12 | cap.5 `.13960` | "and the per-bin autoencoder 17.1%†" | 17.1 → **17.1** (16.3-17.6) | §14.5 | regge (vedi A11) | (in A11) |
| A13 | cap.5 `.13960` | "With time GPFA reaches 51.4%†" | 51.4 → **49.9** | §14.5 (= Tabella 5.3) | regge (vedi A11) | (in A11) |
| A14 | cap.5 `.13960` | "and LFADS 47.0%†" | 47.0 → **45.3** (44.9-45.9, semi 0-2) | §14.5 | regge (vedi A11) | (in A11) |
| A15 | cap.5 `.13960` | "0.0358 and 0.0348 without time, 0.0422 and 0.0387 with time†" (un † per 4 numeri) | 0.0358 / 0.0348 / 0.0422 / 0.0387 → **0.0357 / 0.0345 / 0.0426 / 0.0388** | §14.5 | regge (stesso ordine; VAE 0.0341-0.0351 sotto la FA, LFADS 0.0386-0.0390 sotto la GPFA) | (in A11) |
| A16 | cap.5 `.14945` | "LFADS then reaches 51.7%† on the phase" | 51.7 → **50.6** (49.7-52.0) | §14.8 | **non regge** (con A17-A18): LFADS ora sotto la GPFA sulla media, 1 seme su 3 sopra | Paragrafo: "**More data and inferred inputs.** We tried two changes to move LFADS above GPFA. We report both with their limits (Table C.3). The first is more data. We added the 16 trials of two other sessions of the same day to the 12 training trials. LFADS then reaches GPFA without passing it: 50.6% on the phase (49.7 to 52.0 over the seeds) against 51.2%, and 0.0448 against 0.0451 on the held-out channels, with 1 and 2 seeds of 3 above GPFA. GPFA gains little from the extra trials, 1.3 points on the phase." |
| A17 | cap.5 `.14945` | "against 51.1%† for GPFA" | 51.1 → **51.2** | §14.8 | non regge (vedi A16) | (in A16) |
| A18 | cap.5 `.14945` | "it passes GPFA with 3 seeds of 3, 0.0460 against 0.0449†" | 0.0460 / 0.0449, 3 semi su 3 → **0.0448 (0.0441-0.0452) / 0.0451, 2 semi su 3** | §14.8 (testo stampato: "semi sopra la GPFA: 2 su 3") | **non regge**: "passes GPFA with 3 seeds of 3" diventa un pareggio per la regola del §14 | (in A16) |
| A19 | cap.5 `.15358` | "It raises the held-out score to 0.0631†, above every other model" | 0.0631 → **0.0649** (0.0646-0.0654) | §14b (Il controller… tre controlli; §14.4) | **regge** (sopra ogni altro modello: GPFA + Poisson 0.0479) | Paragrafo, una scheda con A19-A23: "…to 0.0649, above every other model, and lowers the phase to 39.6%. … (−0.0197) … 32.4% of their variance between 16 and 20 Hz, against 0.1% without the controller." |
| A20 | cap.5 `.15358` | "and lowers the phase to 41.8%†" | 41.8 → **39.6** (38.8-40.8) | §14.4 | regge | (in A19) |
| A21 | cap.5 `.15358` | "the score falls below zero (−0.0181†)" | −0.0181 → **−0.0197** | §14b controllo 1 | regge (sotto zero, come gli altri: senza controller −0.0177) | (in A19) |
| A22 | cap.5 `.15358` | "The predicted rates have 32.0%† of their variance between 16 and 20 Hz" | 32.0 → **32.4** | §14b controllo 2 | regge | (in A19) |
| A23 | cap.5 `.15358` | "against 0.1%† without the controller" | 0.1 → **0.1** | §14b controllo 2 | regge | (in A19) |
| A24 | cap.5 `.17952` (5.5) | "below GPFA on the phase by 6.0, 7.2, 5.2 and 4.5 points†" | 6.0 / 7.2 / 5.2 / 4.5 → **7.3 / 5.3 / 4.5 / 4.6** | §13.6 (testo stampato) | **regge** (LFADS sotto a ogni quantità, nessun seme sopra) | Paragrafo, una scheda con A24-A27: "…by 7.3, 5.3, 4.5 and 4.6 points. On the held-out channels the gap narrows from 0.0106 with 4 trials to 0.0037 with 12 and closes with 28 (Section 5.4). GPFA is already near its level with 12 trials: 49.9% with 12 and 51.2% with 28. FA gains nothing from the extra trials, 0.0357 against 0.0359." |
| A25 | cap.5 `.17952` | "the gap narrows from 0.0114 with 4 trials to 0.0035 with 12†" | 0.0114 → 0.0035 → **0.0106 → 0.0037** | §13.7 | regge (la distanza si accorcia a ogni passo; con 28 trial 0.0003, pareggio: "closes" regge) | (in A24) |
| A26 | cap.5 `.17952` | "51.4% with 12 and 51.1% with 28†" | 51.4 / 51.1 → **49.9 / 51.2** | §13.6 / §14.8 | regge, con una sfumatura: la GPFA ora guadagna 1.3 punti da 12 a 28 trial (prima −0.3); entro ±2.0, quindi "già al suo livello" regge; proposto "near its level" | (in A24) |
| A27 | cap.5 `.17952` | "FA gains nothing from the extra trials, 0.0358 against 0.0360†" | 0.0358 / 0.0360 → **0.0357 / 0.0359** | §14.8 | regge | (in A24) |
| A28 | cap.6 `.682` (6.1) | "the per-bin autoencoder is 8.7 points below FA and LFADS is 4.4 points below GPFA†" (il † copre i due numeri) | 8.7 = 25.8 − 17.1 → **4.1** = 21.2 − 17.1; 4.4 = 51.4 − 47.0 → **4.6** = 49.9 − 45.3 | §14.5 | **regge** (entrambe negative, fuori dagli intervalli dei semi). Nota: con i bin di FALCON il costo della mappa non lineare è quasi uguale con e senza il tempo (4.1 e 4.6), prima 8.7 e 4.4; la frase non trae conclusioni dalla differenza | "In S1 the per-bin autoencoder is 4.1 points below FA and LFADS is 4.6 points below GPFA." |

Conteggio: A1-A27 = 27 † nel cap. 5; A28 = 1 † nel cap. 6 (A3 e A2 stanno nella stessa frase ma sono due †).

## B · Il † come segno e le note che lo descrivono

| # | dove | testo com'è | proposta |
|---|---|---|---|
| B1 | L cap.5 `.188` (e gemello in X) | "A dagger (†) marks a value computed on S1 with our first binning (Appendix A)." | togliere la frase |
| B2 | L Checks `.2289`-`.2301` | "Valori con †: vengono dai notebook 02, 03 e 04 sulla sola S1 con il primo binning. Le varianti di LFADS, la fase da Isomap e UMAP e la curva dei trial non sono state replicate con i bin di FALCON." | riscritta: ora tutti i valori sono con i bin di FALCON (Passo 4b) |
| B3 | X Sources `.52` | "Il segno † nel testo indica i valori calcolati su S1 con il primo binning: vengono dai notebook, non dalle repliche con i bin di FALCON." | frase iniziale senza il † |
| B4 | X Sources `.567` | "finestre casuali 49.5-51.6 †" → notebooks/02_new.ipynb | "finestre casuali 49.5-52.1" → rep/19250108T110520/02_rep.out.ipynb cella 39 |
| B5 | X Sources `.1786` | "roughness 6.9, 7.09, 0.012 †" → notebooks/02_new.ipynb §10.5-10.7 | "roughness 6.95, 7.09, 0.012" → 02_rep.out.ipynb cella 66 |
| B6 | X Sources `.2183` | "fase con d = 3: 32.4, 36.0, 42.6 (41.9-43.2); tetto 42.2; d = 10: 38.9 e 41.7; vicini 38.6 / 12.0 / 14.6; surrogati 32.6 / 9.8 †" → notebooks/03_geometric.ipynb | valori nuovi → 04_rep.out.ipynb cella 10 e 03 rieseguito (registro "replica_03") |
| B7 | X Sources `.2631` | "2 × 2: 25.8, 17.1, 51.4, 47.0; 0.0358, 0.0348, 0.0422, 0.0387 †" → 04_deep.ipynb celle 218-219 | → 04_rep_estesa.out.ipynb (celle da annotare) |
| B8 | X Sources `.2746` | "28 trial: 51.7 e 51.1; 0.0460 e 0.0449; controller 45.8 e 0.0742 †" → 04_deep.ipynb celle 227-229 | → 04_rep_estesa |
| B9 | X Sources `.2854` | "controller: 0.0631; 41.8; −0.0181; 32.0% e 0.1%; 3.5 Hz; pezzi da 400 ms e 1 s; regressione di Poisson 0.0404 e 0.0474 †" → 04_deep.ipynb celle 213-215, 220-222 | → 04_rep_estesa |
| B10 | X Sources `.3596` | "curva dei trial: 6.0, 7.2, 5.2, 4.5 punti; 0.0114 → 0.0035; FA 0.0358 e 0.0360 †" → 04_deep.ipynb §13b, celle 223 e 227 | → 04_rep_estesa |
| B11 | X Sources, tabella delle figure (`.9778`) | colonna "Testo nella figura": italiano, da rigenerare | file `_en` (dall'ELENCO del Passo 3f) |
| B12 | X Sources `.11500` "LFADS in S1" | "45.7% con i bin di FALCON e 5 semi, 46.5% con il primo binning e 5 semi, 47.0% con il primo binning e 3 semi. La tabella 5.3 usa 45.7, la figura 5.3 e la tabella C.3 usano 47.0" | valori di stanotte (3 semi con i bin di FALCON) |
| B13 | L Abstract/App. `.6639` Tabella C.3 | "Table C.3. LFADS variants in S1, with our first binning. …" e le 11 righe (sotto) | valori nuovi, didascalia senza "with our first binning" |
| B14 | L App. A `.2671` Run registry | "The registry has 177,340 rows: 95,550 …, 81 for the replication of the decoders and 34 for the minival decoders." | conteggio nuovo, fatto per ultimo (dopo replica_04_estesa e replica_03) |

### Tabella C.3 (L `.6906`), valori vecchi (bin legacy)

| riga | trial | fase (%) | bit per spike | fonte nuova (04 esteso) |
|---|---|---|---|---|
| GPFA on the same pieces | 12 | 51.4 | 0.0422 | §14b (GPFA sugli stessi pezzi, 600 ms) |
| LFADS, pieces of 600 ms | 12 | 47.0 (45.9 to 47.7) | 0.0387 (0.0383 to 0.0393) | §14b principale, semi 0-2 |
| LFADS, pieces of 400 ms | 12 | 46.2 | 0.0423 | §14b |
| LFADS, pieces of 1 s | 12 | 41.7 | 0.0296 | §14b |
| LFADS with the controller | 12 | 41.8 (40.5 to 43.6) | 0.0631 (0.0628 to 0.0636) | §14b |
| Per-bin autoencoder | 12 | 17.1 (16.5 to 17.6) | 0.0348 (0.0345 to 0.0349) | §14.5 |
| LFADS and Poisson regression | 12 | n/a | 0.0404 (0.0399 to 0.0409) | §14.6 (5 semi) |
| GPFA and Poisson regression | 12 | n/a | 0.0474 | §14.6 |
| GPFA on the same pieces | 28 | 51.1 | 0.0449 | §14.8 |
| LFADS, pieces of 600 ms | 28 | 51.7 (50.7 to 52.4) | 0.0460 (0.0457 to 0.0462) | §14.8 |
| LFADS with the controller | 28 | 45.8 | 0.0742 (0.0737 to 0.0746) | §14.8 |

### Tabella C.3, valori nuovi (bin di FALCON, 04 esteso)

| riga | trial | fase (%) | bit per spike | dove |
|---|---|---|---|---|
| GPFA on the same pieces | 12 | 49.9 | 0.0426 | §14.4 (pezzi da 600 ms) |
| LFADS, pieces of 600 ms | 12 | 45.3 (44.9 to 45.9) | 0.0388 (0.0386 to 0.0390) | §14.4 principale, semi 0-2 |
| LFADS, pieces of 400 ms | 12 | 45.4 (44.6 to 46.1) | 0.0435 (0.0431 to 0.0438) | §14.4 (GPFA sugli stessi pezzi da 400 ms: 47.3 e 0.0422) |
| LFADS, pieces of 1 s | 12 | 43.3 (40.0 to 45.8) | 0.0295 (0.0284 to 0.0305) | §14.4 (GPFA sui pezzi da 1 s: 50.0 e 0.0428) |
| LFADS with the controller | 12 | 39.6 (38.8 to 40.8) | 0.0649 (0.0646 to 0.0654) | §14.4 |
| Per-bin autoencoder | 12 | 17.1 (16.3 to 17.6) | 0.0345 (0.0341 to 0.0351) | §14.5 |
| LFADS and Poisson regression | 12 | n/a | 0.0407 (0.0401 to 0.0413) | §14.6 (5 semi) |
| GPFA and Poisson regression | 12 | n/a | 0.0479 | §14.6 |
| GPFA on the same pieces | 28 | 51.2 | 0.0451 | §14.8 |
| LFADS, pieces of 600 ms | 28 | 50.6 (49.7 to 52.0) | 0.0448 (0.0441 to 0.0452) | §14.8 |
| LFADS with the controller | 28 | 45.0 (44.2 to 46.2) | 0.0748 (0.0741 to 0.0755) | §14.8 |

Didascalia proposta: "Table C.3. LFADS variants in S1. …" senza "with our first binning" (il resto della didascalia da
rileggere al momento del suggerimento).

**Nuovo, senza †: i pezzi da 400 ms (proposta di frase in più, cap. 5.4, dopo il paragrafo del controller `.15358`).**
Con i bin di FALCON LFADS con pezzi da 400 ms supera la GPFA sugli stessi pezzi sui nascosti con 3 semi su 3 (con il
primo binning 2 su 3): per la regola del §14 il verdetto del §12 cambia anche qui. Frase proposta: "Shorter pieces
have a smaller effect of the same kind. With pieces of 400 ms instead of 600 ms LFADS passes GPFA on the same pieces on
the held-out channels with 3 seeds of 3, 0.0435 against 0.0422, and stays below it on the phase, 45.4% against 47.3%
(Table C.3)."

Nota: nella Tabella C.3 "GPFA on the same pieces, 12" ha 0.0422, mentre la Tabella 5.4 (bin di FALCON, stessi pezzi
del §12) ha 0.0426: sono la stessa misura con i due binning. "GPFA and Poisson regression" 0.0474 (C.3, legacy) e 0.0479
(Tabella 5.4, FALCON). Da riportare nell'elenco delle grandezze con due valori (Passo 4a).

## C · Testo senza † che dipende dagli stessi calcoli

| # | blocco (L) | frase com'è | dipende da | esito | proposta |
|---|---|---|---|---|---|
| C1 | cap.5 `.13960` | "Modelling time is worth 25 to 30 points." | §14.5: GPFA − FA e LFADS − VAE | **regge** (28.7 e 28.2 punti) | nessuna |
| C2 | cap.5 `.13960` | "The nonlinear map adds nothing, with or without time." | §14.5: VAE < FA e LFADS < GPFA (anche per seme) | **regge** (VAE < FA e LFADS < GPFA, anche seme per seme) | nessuna |
| C3 | cap.5 `.13960` | "The held-out channels in the right panel give the same order" | §14.5 nascosti | **regge** | numeri in A15 |
| C4 | cap.5 `.15358` | "above every other model" | §14b controller contro GPFA + Poisson, smoothing + GLM | **regge** (0.0649 contro GPFA + Poisson 0.0479 e smoothing + GLM 0.0417) | nessuna |
| C5 | cap.5 `.15358` | "The gain sits in the channels above 3.5 Hz." | §14b controllo 2 (fasce) | **regge** (fascia 0.5-2.5 Hz: −0.0216 contro −0.0055 senza controller; sopra 3.5 Hz il controller guadagna in ogni fascia) | nessuna |
| C6 | cap.5 `.15358` | "The model follows a rhythm at 18 Hz that is common to the population…" | §14b controllo 2-3 | **regge** (32.4% della variazione a 16-20 Hz; picco a 18.08 Hz con entrambi i bin) | nessuna |
| C7 | cap.5 `.14945` | "GPFA does not gain from the extra trials." | §14.8 GPFA 12 → 28 | regge al limite: la GPFA guadagna 1.3 punti sulla fase (49.9 → 51.2) e 0.0025 sui nascosti (prima −0.3 e 0.0027) | in A16: "GPFA gains little from the extra trials, 1.3 points on the phase." |
| C8 | cap.5 `.17952` | "On the held-out channels the gap narrows … and closes with 28 (Section 5.4)." | §13.7 e §14.8 | **regge** (con 28 trial distanza 0.0003, pareggio) | numeri in A25 |
| C9 | cap.5 `.17952` | "LFADS needs more trials than GPFA." | §13.6-13.7, §14.8 | **regge** | nessuna |
| C10 | cap.6 `.1172` (6.1) | "With 28 trials it reaches GPFA on the phase and passes it on the held-out channels. With inferred inputs it becomes the best model of the held-out channels and a worse description of the phase." | §14.8, §14b | **non regge** ("passes it on the held-out channels": ora 2 semi su 3, pareggio) | "With 28 trials it reaches GPFA on both measures without passing it. With inferred inputs it becomes the best model of the held-out channels and a worse description of the phase." |
| C11 | cap.6 `.7540` (6.4) | "The LFADS variants, the phase decoding from Isomap and UMAP and the data-efficiency curves exist only for S1 and with our first binning." | resta "only for S1"; al posto del primo binning: gli iperparametri fissati (scelte del §3 e griglia del §11b) sono stati scelti con il primo binning | **non regge** nella seconda metà: ora tutto è con i bin di FALCON; restano "only for S1" e gli iperparametri scelti con il primo binning | da rileggere il blocco: "…exist only for S1. They use the FALCON bins, but the hyperparameters of CEBRA and the grid of LFADS were chosen with our first binning and were not chosen again." |
| C12 | cap.6 `.11000` (6.6) | "For LFADS a next step would be to train one model with the controller on the 13 held-in sessions and to measure whether its gain on the held-out channels becomes a gain in velocity decoding." | §14b (il controller resta sopra?) | **regge** (il controller resta il migliore sui nascosti) | nessuna |
| C13 | cap.6 `.11191` (6.6) | "The rhythm at 18 Hz remains unexplained. …" | §14b controllo 2 e §11 (ritmo a 18 Hz) | **regge** | nessuna |
| C14 | L `.14577` didascalia fig. 5.3 | "Figure 5.3 (file 04_lfads_nodynamics.png). Time against nonlinearity in S1. Left: … Right: bits per spike on the 40 held-out channels…" | §14.5 e figura nuova | **regge**: la `_en` dal 04 esteso (docs/figures_en/tesi/04_lfads_nodynamics_en.png) ha a sinistra le quattro barre (21.2, 17.1, 49.9, 45.3) con le linee dei semi, a destra gli 8 modelli; "Bars: mean over seeds. Lines: range over seeds." corrisponde. Nota: a destra LFADS è con 5 semi (0.0389), il testo del 2 × 2 usa 3 semi (0.0388), come prima (0.0388 contro 0.0387) | nessuna |
| C15 | L `.6639` didascalia Tab. C.3 | "LFADS variants in S1, with our first binning. …" | vedi B13 | **cambia**: valori nuovi, didascalia senza "with our first binning" | Tabella C.3 nuova sotto (B13) |
| C16 | cap.5 `.13134` | "With the 12 training trials of one session LFADS does not improve on GPFA. On the phase it is below GPFA by 4.2 points in S1…" | già con i bin di FALCON (Tabella 5.3, 5 semi): non cambia, ma vedi "stesso confronto in più punti" | **regge** (già bin di FALCON) | nessuna |
| C17 | Abstract `.1170` | "With 12 training trials LFADS does not improve on GPFA." | già FALCON (Tabelle 5.3-5.4) | **regge** (già bin di FALCON) | nessuna |

Ricerche da rifare nel Passo 4 in tutti i tab dei due doc: "first binning", "28 trials", "18 Hz", "controller", "3.5 Hz".
Al 16/11 16:45 nel doc L: "first binning" in cap.5 `.188`, cap.6 `.7540`, Tabella C.3 `.6639`; "28 trials" in cap.6
`.1172` (e "with 28" in cap.5 `.17952`); "18 Hz" in cap.5 `.15358`, cap.6 `.11191`; "controller" in cap.5 `.15358`,
cap.6 `.8022` (6.4 "Analyses added after the results": "The LFADS controller") e `.11000`; "3.5 Hz" in cap.5 `.15358`.

## D · Stesso confronto in più punti (non si unificano)

Verificato il 16/11 alle 23:50 su rep/tabelle/confronto.csv: i valori delle Tabelle 5.2-5.4 sono le stesse misure del §12 dei † del 2 × 2 (§14.5), con i bin di FALCON (replica del 29/10, colonna "rif. S1"); i † hanno quelle del primo binning (colonna "originale"). LFADS: Tabella 5.3 = 5 semi (45.7), 2 × 2 = semi 0-2 (47.0 †).

| grandezza | dove | valore | protocollo |
|---|---|---|---|
| LFADS sotto GPFA sulla fase, S1, 12 trial | cap.5 `.13134` (5.4), Tabelle 5.3 | 4.2 punti (49.9 − 45.7) | bin di FALCON, LFADS 5 semi, tetto del §12.2 (replica del 29/10) |
| idem | cap.6 `.682` (6.1) | 4.4 punti (51.4 − 47.0) † | 2 × 2 del §14.5, LFADS 3 semi, GPFA sugli stessi pezzi (nuovo stanotte) |
| idem | cap.5 `.17952` (5.5) | 4.5 punti † | curva del §13.6 a 12 trial, 3 semi |
| GPFA, fase, S1 | Tabella 5.2-5.3 | 49.9 | GPFA alla pari, tetto con i 25 fattori (§12.2), bin di FALCON: rep/tabelle/confronto.csv riga 55 (originale 51.4, rif. S1 49.9). È la stessa misura del 51.4 †: cambia solo il binning |
| idem | cap.5 `.13960`, `.17952`, C.3 | 51.4 † | GPFA alla pari sui pezzi del §12 |
| GPFA, nascosti, S1 | Tabella 5.4 | 0.0426 (FALCON) | §12.4 |
| idem | C.3 e `.13960` | 0.0422 † | §12.4 legacy |
| GPFA + Poisson, nascosti | Tabella 5.4 / C.3 | 0.0479 / 0.0474 † | |
| FA, nascosti | Tabella 5.4 / `.13960` / `.17952` | 0.0357 / 0.0358 † / 0.0358 † | |
| FA, fase | Tabella 5.2-5.3 / `.13960` | 21.2 / 25.8 † | stessa misura (FA, tetto con i 25 fattori, §12.2; il 2 × 2 del §14.5 riprende lo stesso numero): confronto.csv riga 53, originale 25.8, rif. S1 21.2. Cambia solo il binning |

## E · Figure (Passo 4a, da fare)

Per ognuna delle 9 figure del doc X: immagine (`_en`), didascalia e testo che la cita.

| fig. | file | didascalia (L) | testo che la cita | esito del confronto |
|---|---|---|---|---|
| 5.1 | 02new_pca_phase_averages.png | `.2114` | `.1458` | Coincide: da 50.1 a 20.6 con le finestre allineate, finestre casuali tra 49.5 e 52.1 ("near 51" regge). `_en` dal 02_rep di S1 rieseguito (numeri identici al 29/10) in docs/figures_en/tesi/ |
| 5.2 | step10_isomap_singolo.png | `.9777` | `.9276` | Numeri e oggetti coincidono (S1, S2, S5; 5 gemelli gaussiani; titoli S1 +5.3 contro −9.2, S2 +6.2 contro −9.7, S5 +0.9 contro −9.0). Differenza: la didascalia dice "at d = 3", la figura mostra d da 1 a 10 (d = 3 solo nei titoli). Proposta: "…Isomap over PCA for d from 1 to 10 (values at d = 3 in the panel titles) on the single-trial points…". Bin di FALCON già nella figura (titolo). |
| 5.3 | 04_lfads_nodynamics.png | `.14577` | `.13960` ("Look at the left panel", "right panel") | Vedi C14: regge. `_en` dal 04 esteso (bin di FALCON) in docs/figures_en/tesi/ |
| 5.4 | r2_vs_components.png | `.20060` | `.19605` ("Look first at the curve of the largest PCs") | Coincide: scala logaritmica, PC più grandi, più piccoli, fattori FA, 175 PC = 0.448 (linea "ridge on all channels"). In figura c'è anche la linea del decoder di esempio di FALCON (0.195), non nominata in didascalia. Già in inglese e con i bin di FALCON: nessuna `_en`, nessun cambiamento. |
| 5.5 | fig_A_conditions_by_days.png | `.22717` | `.23421` | Coincide (14 sessioni held-out, giorni dall'ultima held-in, media dei due file del giorno, R² sui tre fold concatenati). La figura dice anche "dots = sessions; seed-averaged" e ha la linea tratteggiata ridge_rates (2 trial), non in didascalia; la legenda usa i nomi del codice (zero_shot, fewshot_gain, fa_native, "05 decoder"). Già in inglese, bin di FALCON: nessun cambiamento dai bin. |
| 5.6 | fig_E_stability_by_days_k15.png | `.29557` | `.28741` ("Look at the medians") | La didascalia descrive solo il pannello di sinistra (indice di allineamento); la figura ha anche quello di destra (angolo principale medio, Mantel secondario ρ = +0.60). Il resto coincide (K = 15, blocchi di 3 trial, banda IQR delle coppie nella stessa sessione con la mediana, livelli del caso come percentili di sottospazi casuali: 95° a sinistra, 5° a destra). Proposta: aggiungere "Right: mean principal angle, same layout." Già in inglese, bin di FALCON. |
| C.1 | step1_saturazione.png | `.5224` | `.4952` | Numeri e oggetti coincidono (10 estrazioni, mediana e intervallo, tre adattamenti di R6, da 20 a 160 canali). Due differenze: l'ordine delle misure nella didascalia (FA, 80%, primi 12 PC) non è quello dei pannelli (80%, primi 12 PC, FA); la figura ha anche i riferimenti di letteratura (Silvernagel 2026, Gallego 2018, Degenhart 2020, Oby 2019) che la didascalia non nomina (Degenhart 2020 è "non verificata" in letteratura.md). Proposta: elencare le misure nell'ordine dei pannelli e aggiungere "Grey marks: values reported in the literature for the channel counts shown." |
| C.2 | step10_tme.png | `.6390` | `.10073` | Coincide: 16 × 50 bin, 100 surrogati TME, S1/S2/S5, p = 0.495, 0.614, 0.950 nei titoli. La linea tratteggiata (95° percentile del nullo) non è in didascalia: si può aggiungere "Dotted line: 95th percentile of the null." |
| C.3 | r2_vs_channels.png | `.7634` | `.20359` | Coincide: sottoinsiemi casuali, 10 estrazioni, media ± DS, 0.073 con 20 canali, 0.448 con 176. In legenda resta il nome del codice "ridge_h50" (= 1000 ms di storia). Già in inglese, bin di FALCON, non committata (results/curva_componenti non tracciata). |

## F · `\includegraphics` e file `_en`

**Doc X (9 figure).** Le 5 figure con testo italiano hanno la `_en` in docs/figures_en/tesi/ (e accanto all'originale):
02new_pca_phase_averages_en (dal 02_rep di S1), step10_isomap_singolo_en, 04_lfads_nodynamics_en (dal 04 esteso),
step1_saturazione_en, step10_tme_en. Suggerimenti posati: `\includegraphics{…}` → `{…_en}` nel doc X (5 schede), il
nome del file nelle didascalie del doc L (5 schede) e la tabella delle figure di Sources (5 righe: file, dove si trova,
"inglese"). Le altre 4 (r2_vs_components, fig_A, fig_E k15, r2_vs_channels) sono già in inglese: nessuna `_en`.

**Capitoli 2-4 del .tex** (TESI 2/tesi_magistrale.tex, sola lettura: niente suggerimenti, solo la corrispondenza).

| r. del .tex | figura | `_en` | da |
|---|---|---|---|
| 663 | 02new_threshold_sketch | figures/02new_threshold_sketch_en.png | copia del 02_new (run_02new), dopo la coda |
| 723 | 01_task_phases | figures/01_task_phases_en.png | copia del 01 (run_01), dopo la coda |
| 758 | 01_kinematics_trial0 | figures/01_kinematics_trial0_en.png | run_01 |
| 767 | 01_task_modulation | figures/01_task_modulation_en.png | run_01 |
| 879 | 02new_smoothing | figures/02new_smoothing_en.png | run_02new (per S1 anche rep/19250108T110520/figures/02new_smoothing_en.png, già fatta) |
| 900 | 02new_normalization | figures/02new_normalization_en.png | run_02new (S1: rep/…/02new_normalization_en.png, già fatta) |
| 1010 | 02new_gpfa_cv | figures/02new_gpfa_cv_en.png | run_02new |
| 1059 | 03_swiss_roll | figures/03_swiss_roll_en.png | run_03 (fatta) |
| 1098 | 04_contrastive_pairs | figures/04_contrastive_pairs_en.png | copia del 04 originale (run_04_legacy, §2: dati sintetici) |
| 1462 | 02new_active_channels | figures/02new_active_channels_en.png | run_02new (S1: rep/…/02new_active_channels_en.png, già fatta) |

Lo stato di ogni `_en` è in docs/figures_en/ELENCO.md.

## G · Suggerimenti posati nei due doc (Passo 4c)

Solo suggerimenti (`"suggest": true`), nessuna modifica diretta, nessun commento, nessun suggerimento accettato. Una
scheda per paragrafo (L) o per sezione-paragrafo (X, dove ogni sezione è un blocco di codice: il suggerimento sta
dentro il blocco e il doc lo accetta). Riletti dopo la scrittura (L: `sinceRev`; X: ricerca nel blocco) con `<ins>` /
`<del>` al posto giusto.

| # | doc | blocco | suggerimento | contenuto |
|---|---|---|---|---|
| A1 | L | cap.5 `.1458` | `sg_wae7gz6rg2` | "51.6†" → "52.1 (50.4 to 51.1 in S2 and 47.6 to 49.0 in S5)" |
| A1 | X | cap.5 `.1083` | `sg_uvjh77j5z2` | "51.6$^\dagger$" → stesso testo |
| A2-A3 | L | cap.5 `.7955` | `sg_bwinhie1hc` | "6.9 and 7.09†" → "6.95 and 7.09 (6.72 and 6.73 in S2, 5.78 and 5.74 in S5)"; "0.012†" → "0.012 (0.012 and 0.010 in S2 and S5)" |
| A2-A3 | X | cap.5 `.8219` | `sg_aclcrnryrk` | stessi due cambi |
| A4-A8 | L | cap.5 `.10554` | `sg_hetx1oqd1c` | 30.9, 36.8, 40.9 (40.3 to 41.5); "exceeds on average the 41.4%" + "; the best UMAP seed reaches it (41.5%)"; 38.1 contro 38.5 |
| A9-A10 | L | cap.5 `.10995` | `sg_uyopyvl2kg` | 38.9 / 11.8 / 14.9; 32.8 / 9.8 |
| A11-A15 | L | cap.5 `.13960` | `sg_mfvynr8irl` | 21.2, 17.1, 49.9, 45.3; 0.0357 / 0.0345 / 0.0426 / 0.0388 |
| A16-A18 | L | cap.5 `.14945` | `sg_zqj4o8ke0q` | "We tried two changes…"; "LFADS then reaches GPFA without passing it: 50.6% … against 51.2%, and 0.0448 against 0.0451 …, with 1 and 2 seeds of 3 above GPFA."; "GPFA gains little from the extra trials, 1.3 points on the phase." |
| A19-A23 | L | cap.5 `.15358` | `sg_crr4wx27fs` | 0.0649, 39.6, −0.0197, 32.4, 0.1 |
| nuovo (400 ms) | L | dopo cap.5 `.15358` (blocco nuovo `.35341`) | `sg_mqpbypswor` | paragrafo sui pezzi da 400 ms (3 semi su 3, 0.0435 contro 0.0422; fase 45.4 contro 47.3) |
| A24-A27 | L | cap.5 `.17952` | `sg_opav13skhq` | 7.3, 5.3, 4.5, 4.6; 0.0106 → 0.0037; "near its level … 49.9% with 12 and 51.2% with 28"; 0.0357 / 0.0359 |
| A28 | L | cap.6 `.682` | `sg_f6e2q53nug` | 4.1 e 4.6 punti |
| C10 | L | cap.6 `.1172` | `sg_26scky063u` | "it reaches GPFA on both measures without passing it" |
| C11 | L | cap.6 `.7540` | `sg_ectse5ee2b` | "…only for S1. They use the FALCON bins, but the hyperparameters of CEBRA and of LFADS were chosen with our first binning and were not chosen again." |
| B1 | L | cap.5 `.188` | `sg_fcw997z09s` | togliere "A dagger (†) marks a value computed on S1 with our first binning (Appendix A)." |
| C15 | L | App. `.6638` (didascalia Tab. C.3) | `sg_lsm54nvyjb` | togliere ", with our first binning" |
| B13 | L | App. Tabella C.3 `.6906`, una scheda per riga (11) | `sg_imm8075fio`, `sg_pp3dqfq5es`, `sg_fw9obd6e5z`, `sg_f6icjdejfq`, `sg_1aj9kf0w2u`, `sg_bgplbrz448`, `sg_qjti7jo384`, `sg_k4qo5362x3`, `sg_gqfvwltvnt`, `sg_oxxvc4r80c`, `sg_k325mcsdqr` | valori della "Tabella C.3, valori nuovi" sopra (LFADS + Poisson con 3 semi: 0.0408, 0.0401 to 0.0413, come dice la didascalia; con 5 semi 0.0407) |
| A4-A8 | X | cap.5 `.11434` (5.3) | `sg_hum8kxduuf` | come L (LaTeX: `\%`, `$^\dagger$` tolto) |
| A9-A10 | X | cap.5 `.11434` | `sg_j2b9c9j3lx` | come L |
| A11-A15 | X | cap.5 `.14125` (5.4) | `sg_cymzqfn68q` | come L |
| A16-A18 | X | cap.5 `.14125` | `sg_v5crue4t2i` | come L |
| A19-A23 | X | cap.5 `.14125` | `sg_iaqtiudwb9` | come L (`$-0.0181^\dagger$` → `$-0.0197$`) |
| nuovo (400 ms) | X | cap.5 `.14125`, dopo "We do not know the origin of this rhythm." | `sg_a6lv8b8758` | paragrafo nuovo, con `Table~\ref{tab:supp-lfads}` |
| A24-A27 | X | cap.5 `.19880` (5.5) | `sg_61h9axlcvm` | come L (riletto: `<ins>`/`<del>` al posto giusto) |
| B1 | X | cap.5 `.230` | `sg_hal9i3fgwy` | togliere la frase del † |
| A28 | X | cap.6 `.900` | `sg_tbw1xghorb` | come L |
| C10 | X | cap.6 `.900` | `sg_0w4zfhuth8` | come L |
| C11 | X | cap.6 `.7360` | `sg_2b53mbf54p` | come L |
| C15 + B13 | X | App. `.4466` (Tabella C.3: didascalia + 11 righe del `tabular`, una scheda per riga) | `sg_buf996inmt` (didascalia), `sg_g1382odcdf`, `sg_zpgmomoa09`, `sg_rfsyo3banl`, `sg_qit4tcixs8`, `sg_75yzejj3g9`, `sg_rzojggdy2j`, `sg_nyn0ftt7c6`, `sg_0rq3rhvy1f`, `sg_slk8q45hvr`, `sg_t4yo80lb2q`, `sg_w36kbgp6go` | come L |
| B3 | X | Sources `.18` | `sg_vs66da1vu8` | frase iniziale: i valori con † rifatti con i bin di FALCON il 16-17/11; iperparametri del primo binning |
| B4 | X | Sources riga `.559` | `sg_3044ptkr3s` | 49.5-52.1; fonte 02_rep.out.ipynb cella 39 |
| B5 | X | Sources riga `.1778` | `sg_p2lgccwxuq` | 6.95, 7.09, 0.012; fonte 02_rep.out.ipynb cella 66 |
| B6 | X | Sources riga `.2175` | `sg_ua5m05u8tg` | valori nuovi; fonte 04_rep.out.ipynb cella 10 e 03 rieseguito (registro replica_03) |
| B7 | X | Sources riga `.2613` | `sg_dnk1h41sl4` | 2 × 2 nuovo; fonte 04_rep_estesa.out.ipynb cella 184 |
| B8 | X | Sources riga `.2733` | `sg_zbqj075zbp` | 28 trial nuovi; fonte cella 193 |
| B9 | X | Sources riga `.2841` | `sg_brsxgvxs05` | controller e Poisson nuovi; fonte celle 172-180, 184, 186 |
| B10 | X | Sources riga `.3588` | `sg_rsajkc8u1t` (valori), `sg_j3t6oik3li` (fonte: celle 159, 161, 193) | curva dei trial nuova |
| B12 | X | Sources `.11487` (nota "LFADS in S1") | `sg_ai7aj11ser` | 45.3% con 3 semi; figura 5.3 e Tabella C.3 usano 45.3 |
| B2 | L | Checks `.2288` | `sg_pnvhgl8b89` | "Valori con †": rifatti tutti con i bin di FALCON il 16-17/11 |

Verifica del doc X: ogni scheda è stata accettata con il numero di parti atteso (2 per sostituzione, 1 per inserimento o
cancellazione: una frase non trovata avrebbe fatto rifiutare la scheda); riletti i blocchi 5.1 (A1), 5.5 (A24-A27) e il
paragrafo iniziale di Sources. Restano da posare: B11 (tabella delle figure di Sources, dopo il Passo 3), C14 (didascalia
della fig. 5.3, dopo il controllo della `_en`), F (`\includegraphics` → `_en`), B14 (conteggio del registro, per ultimo).
| fig. 5.1, 5.2, 5.3, C.1, C.2 | X | `\includegraphics` in cap.5 `.1083`, `.11434`, `.14125`, App. `.4466` (2) | `sg_phfuuxaq2w`, `sg_o691i5evkn`, `sg_7xsmepnh8l`, `sg_hyyzvs0ey4`, `sg_dmwunbwrri` | "_en" dopo il nome del file |
| B11 | X | Sources, tabella delle figure `.9778`, righe 5.1, 5.2, 5.3, C.1, C.2 | `sg_cngxyyqoah`, `sg_95zl9p0p2l`, `sg_dr3r7hxel7`, `sg_dhtmw9la7m`, `sg_auxprmzrmd` | file `_en`, "docs/figures_en/tesi/ e … accanto all'italiana", "inglese" |
| fig. 5.1, 5.2, 5.3, C.1, C.2 | L | didascalie `.2114`, `.9777`, `.14577`, App. `.5224`, `.6390` | `sg_u4ipxcjikt`, `sg_pqc4nxsjud`, `sg_ky2scqcwod`, `sg_u5cp5uezkn`, `sg_y1tvgbdh0o` | "_en" nel nome del file |
| B14 | L | App. A `.2657` | `sg_5v6b4zc8cb` | 177,340 → 177,375; "…, 22 for the rerun of the geometric analyses and 13 for the extended replication of the deep models with the FALCON bins" |
| B14 | X | App. `.2217` | `sg_cx0rqebgfz` | stesso testo |

Conteggio B14 (fatto per ultimo, 17/11 01:12, dopo replica_04_estesa e replica_03): la copia del registro su questo
branch ha 177.375 righe (177.340 + 13 + 22), con le stesse categorie della frase. Il registro vivo
(~/tesi_h1_work/results/h1_runs.csv) ne ha 177.708: in più 76 righe canali_sottospazio (branch canali_sottospazio) e 257 soglia
del 5/11 alle 22:48-22:49, condizioni 9c_* (i controlli R9 a posteriori, che la stesura cita: "A control added after the
results…"), che non sono nella copia del registro di questo branch. Se la frase deve contarle, il totale diventa
177.632 (e "22,236 for the comparison with the literature" 22,493): da decidere.

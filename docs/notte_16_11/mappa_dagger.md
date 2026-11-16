# Mappa dei † e del testo che dipende dagli stessi calcoli (notte del 16/11)

Stato: **scheletro** (Passo 1.3, 16/11 sera). Valori nuovi solo dove erano già con i bin di FALCON nelle repliche del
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
| A8 | cap.5 `.10554` | "From d = 10 Isomap falls below PCA, 38.9% against 41.7%†." | 38.9 / 41.7 → dal 03 rieseguito | 03_geometric (cella 33 dell'originale) | da fare (Passo 3d) | |
| A9 | cap.5 `.10995` | "UMAP also preserves more neighbours … 38.6% against 12.0% and 14.6%†" | 38.6 / 12.0 / 14.6 → dal 03 | 03_geometric cella 57 | da fare | |
| A10 | cap.5 `.10995` | "…on the surrogates, 32.6% against 9.8%† for PCA" | 32.6 / 9.8 → dal 03 | 03_geometric cella 57 | da fare | |
| A11 | cap.5 `.13960` (5.4) | "Without time FA reaches 25.8%†" | 25.8 → 04 esteso §14.5 | 04_rep_estesa | da fare | |
| A12 | cap.5 `.13960` | "and the per-bin autoencoder 17.1%†" | 17.1 → §14.5 | | | |
| A13 | cap.5 `.13960` | "With time GPFA reaches 51.4%†" | 51.4 → §14.5 | | | |
| A14 | cap.5 `.13960` | "and LFADS 47.0%†" | 47.0 → §14.5 (3 semi) | | | |
| A15 | cap.5 `.13960` | "0.0358 and 0.0348 without time, 0.0422 and 0.0387 with time†" (un † per 4 numeri) | → §14.5 | | | |
| A16 | cap.5 `.14945` | "LFADS then reaches 51.7%† on the phase" | 51.7 → §14.8 | | | |
| A17 | cap.5 `.14945` | "against 51.1%† for GPFA" | 51.1 → §14.8 | | | |
| A18 | cap.5 `.14945` | "it passes GPFA with 3 seeds of 3, 0.0460 against 0.0449†" | → §14.8 (conteggio dei semi!) | | | |
| A19 | cap.5 `.15358` | "It raises the held-out score to 0.0631†, above every other model" | 0.0631 → §14b | | | |
| A20 | cap.5 `.15358` | "and lowers the phase to 41.8%†" | 41.8 → §14b | | | |
| A21 | cap.5 `.15358` | "the score falls below zero (−0.0181†)" | −0.0181 → §14b controllo 1 | | | |
| A22 | cap.5 `.15358` | "The predicted rates have 32.0%† of their variance between 16 and 20 Hz" | 32.0 → §14b controllo 2 | | | |
| A23 | cap.5 `.15358` | "against 0.1%† without the controller" | 0.1 → §14b | | | |
| A24 | cap.5 `.17952` (5.5) | "below GPFA on the phase by 6.0, 7.2, 5.2 and 4.5 points†" | → §13.6 | | | |
| A25 | cap.5 `.17952` | "the gap narrows from 0.0114 with 4 trials to 0.0035 with 12†" | → §13.7 | | | |
| A26 | cap.5 `.17952` | "51.4% with 12 and 51.1% with 28†" | → §13.6 / §14.8 | | | |
| A27 | cap.5 `.17952` | "FA gains nothing from the extra trials, 0.0358 against 0.0360†" | → §14.8 | | | |
| A28 | cap.6 `.682` (6.1) | "the per-bin autoencoder is 8.7 points below FA and LFADS is 4.4 points below GPFA†" (il † copre i due numeri) | 8.7 = 25.8 − 17.1; 4.4 = 51.4 − 47.0 → §14.5 | | | |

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

Nota: nella Tabella C.3 "GPFA on the same pieces, 12" ha 0.0422, mentre la Tabella 5.4 (bin di FALCON, stessi pezzi
del §12) ha 0.0426: sono la stessa misura con i due binning. "GPFA and Poisson regression" 0.0474 (C.3, legacy) e 0.0479
(Tabella 5.4, FALCON). Da riportare nell'elenco delle grandezze con due valori (Passo 4a).

## C · Testo senza † che dipende dagli stessi calcoli

| # | blocco (L) | frase com'è | dipende da | esito | proposta |
|---|---|---|---|---|---|
| C1 | cap.5 `.13960` | "Modelling time is worth 25 to 30 points." | §14.5: GPFA − FA e LFADS − VAE | | |
| C2 | cap.5 `.13960` | "The nonlinear map adds nothing, with or without time." | §14.5: VAE < FA e LFADS < GPFA (anche per seme) | | |
| C3 | cap.5 `.13960` | "The held-out channels in the right panel give the same order" | §14.5 nascosti | | |
| C4 | cap.5 `.15358` | "above every other model" | §14b controller contro GPFA + Poisson, smoothing + GLM | | |
| C5 | cap.5 `.15358` | "The gain sits in the channels above 3.5 Hz." | §14b controllo 2 (fasce) | | |
| C6 | cap.5 `.15358` | "The model follows a rhythm at 18 Hz that is common to the population…" | §14b controllo 2-3 | | |
| C7 | cap.5 `.14945` | "GPFA does not gain from the extra trials." | §14.8 GPFA 12 → 28 | | |
| C8 | cap.5 `.17952` | "On the held-out channels the gap narrows … and closes with 28 (Section 5.4)." | §13.7 e §14.8 | | |
| C9 | cap.5 `.17952` | "LFADS needs more trials than GPFA." | §13.6-13.7, §14.8 | | |
| C10 | cap.6 `.1172` (6.1) | "With 28 trials it reaches GPFA on the phase and passes it on the held-out channels. With inferred inputs it becomes the best model of the held-out channels and a worse description of the phase." | §14.8, §14b | | |
| C11 | cap.6 `.7540` (6.4) | "The LFADS variants, the phase decoding from Isomap and UMAP and the data-efficiency curves exist only for S1 and with our first binning." | resta "only for S1"; al posto del primo binning: gli iperparametri fissati (scelte del §3 e griglia del §11b) sono stati scelti con il primo binning | | |
| C12 | cap.6 `.11000` (6.6) | "For LFADS a next step would be to train one model with the controller on the 13 held-in sessions and to measure whether its gain on the held-out channels becomes a gain in velocity decoding." | §14b (il controller resta sopra?) | | |
| C13 | cap.6 `.11191` (6.6) | "The rhythm at 18 Hz remains unexplained. …" | §14b controllo 2 e §11 (ritmo a 18 Hz) | | |
| C14 | L `.14577` didascalia fig. 5.3 | "Figure 5.3 (file 04_lfads_nodynamics.png). Time against nonlinearity in S1. Left: … Right: bits per spike on the 40 held-out channels…" | §14.5 e figura nuova | | |
| C15 | L `.6639` didascalia Tab. C.3 | "LFADS variants in S1, with our first binning. …" | vedi B13 | | |
| C16 | cap.5 `.13134` | "With the 12 training trials of one session LFADS does not improve on GPFA. On the phase it is below GPFA by 4.2 points in S1…" | già con i bin di FALCON (Tabella 5.3, 5 semi): non cambia, ma vedi "stesso confronto in più punti" | | |
| C17 | Abstract `.1170` | "With 12 training trials LFADS does not improve on GPFA." | già FALCON (Tabelle 5.3-5.4) | | |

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
| 5.1 | 02new_pca_phase_averages.png | `.2114` | `.1458` | |
| 5.2 | step10_isomap_singolo.png | `.9777` | `.9276` | Numeri e oggetti coincidono (S1, S2, S5; 5 gemelli gaussiani; titoli S1 +5.3 contro −9.2, S2 +6.2 contro −9.7, S5 +0.9 contro −9.0). Differenza: la didascalia dice "at d = 3", la figura mostra d da 1 a 10 (d = 3 solo nei titoli). Proposta: "…Isomap over PCA for d from 1 to 10 (values at d = 3 in the panel titles) on the single-trial points…". Bin di FALCON già nella figura (titolo). |
| 5.3 | 04_lfads_nodynamics.png | `.14577` | `.13960` ("Look at the left panel", "right panel") | |
| 5.4 | r2_vs_components.png | `.20060` | `.19605` ("Look first at the curve of the largest PCs") | Coincide: scala logaritmica, PC più grandi, più piccoli, fattori FA, 175 PC = 0.448 (linea "ridge on all channels"). In figura c'è anche la linea del decoder di esempio di FALCON (0.195), non nominata in didascalia. Già in inglese e con i bin di FALCON: nessuna `_en`, nessun cambiamento. |
| 5.5 | fig_A_conditions_by_days.png | `.22717` | `.23421` | Coincide (14 sessioni held-out, giorni dall'ultima held-in, media dei due file del giorno, R² sui tre fold concatenati). La figura dice anche "dots = sessions; seed-averaged" e ha la linea tratteggiata ridge_rates (2 trial), non in didascalia; la legenda usa i nomi del codice (zero_shot, fewshot_gain, fa_native, "05 decoder"). Già in inglese, bin di FALCON: nessun cambiamento dai bin. |
| 5.6 | fig_E_stability_by_days_k15.png | `.29557` | `.28741` ("Look at the medians") | La didascalia descrive solo il pannello di sinistra (indice di allineamento); la figura ha anche quello di destra (angolo principale medio, Mantel secondario ρ = +0.60). Il resto coincide (K = 15, blocchi di 3 trial, banda IQR delle coppie nella stessa sessione con la mediana, livelli del caso come percentili di sottospazi casuali: 95° a sinistra, 5° a destra). Proposta: aggiungere "Right: mean principal angle, same layout." Già in inglese, bin di FALCON. |
| C.1 | step1_saturazione.png | `.5224` | `.4952` | Numeri e oggetti coincidono (10 estrazioni, mediana e intervallo, tre adattamenti di R6, da 20 a 160 canali). Due differenze: l'ordine delle misure nella didascalia (FA, 80%, primi 12 PC) non è quello dei pannelli (80%, primi 12 PC, FA); la figura ha anche i riferimenti di letteratura (Silvernagel 2026, Gallego 2018, Degenhart 2020, Oby 2019) che la didascalia non nomina (Degenhart 2020 è "non verificata" in letteratura.md). Proposta: elencare le misure nell'ordine dei pannelli e aggiungere "Grey marks: values reported in the literature for the channel counts shown." |
| C.2 | step10_tme.png | `.6390` | `.10073` | Coincide: 16 × 50 bin, 100 surrogati TME, S1/S2/S5, p = 0.495, 0.614, 0.950 nei titoli. La linea tratteggiata (95° percentile del nullo) non è in didascalia: si può aggiungere "Dotted line: 95th percentile of the null." |
| C.3 | r2_vs_channels.png | `.7634` | `.20359` | Coincide: sottoinsiemi casuali, 10 estrazioni, media ± DS, 0.073 con 20 canali, 0.448 con 176. In legenda resta il nome del codice "ridge_h50" (= 1000 ms di storia). Già in inglese, bin di FALCON, non committata (results/curva_componenti non tracciata). |

## F · `\includegraphics` e file `_en` (da completare dall'ELENCO del Passo 3f)

Doc X (9): vedi E. Capitoli 2-4 del .tex (TESI 2/tesi_magistrale.tex, sola lettura), figure che vengono dal repo:
02new_threshold_sketch (r. 663), 01_task_phases (r. 723), 01_kinematics_trial0 (r. 758), 01_task_modulation (r. 767),
02new_smoothing (r. 879), 02new_normalization (r. 900), 02new_gpfa_cv (r. 1010), 03_swiss_roll (r. 1059),
04_contrastive_pairs (r. 1098); in appendice (r. 1462) 02new_active_channels. Le altre (papers/…, logo) non vengono
dal repo.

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
| A4-A8 | L, X | cap.5 `.10554` / `.11434` | (in attesa del 03: A8 sta nello stesso paragrafo) | |

# Proposta per slide, tracciabilità e dossier (notte del 16/11) · NON applicata

Niente di quanto segue è stato cambiato nei file: slide, presentazione, dossier (Claude Doc), results/soglia/
tracciabilita.md, results/soglia/slide/slide_dati.json e docs/soglia/prompt.md sono intatti. Qui c'è solo cosa
cambiare, con i valori e le fonti.

## In cima: il messaggio della slide 10

**Cambia.** La slide dice: "Con 28 trial (bin legacy) LFADS pareggia la GPFA sulla fase (51,7% contro 51,1%) e la
supera sui nascosti (0,0460 contro 0,0449); lo smoothing + GLM arriva a 0,0495." Con i bin di FALCON (04 esteso,
§14.8) con 28 trial LFADS **pareggia la GPFA su entrambe le misure e non la supera**: fase 50,6% (49,7-52,0 tra i semi)
contro 51,2%, 1 seme su 3 sopra; nascosti 0,0448 (0,0441-0,0452) contro 0,0451, 2 semi su 3 sopra (prima 3 su 3). Lo
smoothing + GLM resta sopra entrambi (0,0496). Il controller resta il migliore sui nascosti (0,0649 con 12 trial, 3
semi su 3) e scende sulla fase (39,6%).

Testo proposto per la slide 10 (stesso titolo, "La GPFA è alla pari dello smoothing, come in NLB; LFADS ha bisogno di
più trial", che regge):
- "Con 28 trial" (senza "bin legacy"): "LFADS raggiunge la GPFA ma non la supera: 50,6% contro 51,2% sulla fase,
  0,0448 contro 0,0451 sui nascosti (alla pari, entro la variazione tra semi); lo smoothing + GLM arriva a 0,0496."
- "Il controller": "vince sui nascosti (0,0649) seguendo un ritmo a ~18 Hz, ma sulla fase scende al 39,6%."

## Slide 10 · numeri "bin legacy" → bin di FALCON

Valori nuovi nel registro (esperimento replica_04_estesa, S1_set_1, bin falcon; rep/notte_16_11/registro_04_estesa.py,
commit d4f15c5) e nelle uscite rep/19250108T110520/04_rep_estesa.out.ipynb (copiate nel repo stanotte).

| chiave (slide_dati.json) | slide | valore vecchio (bin legacy) | valore nuovo (bin di FALCON) | fonte nuova |
|---|---|---|---|---|
| `l28_fase_gpfa` | 10 | 51,1 | **51,2** | 04_rep_estesa.out.ipynb, §14.8; registro 14d_12+16_trial / gpfa_alla_pari / fase_tetto_pct |
| `l28_fase_lfads` | 10 | 51,7 | **50,6** (49,7-52,0) | §14.8; registro 14d_12+16_trial / lfads / fase_tetto_pct |
| `l28_bps_lfads` | 10 | 0,0460 | **0,0448** (0,0441-0,0452) | §14.8; registro … / lfads / bps_nascosti |
| `l28_bps_gpfa` | 10 | 0,0449 | **0,0451** | §14.8; registro … / gpfa_alla_pari / bps_nascosti |
| `l28_bps_smooth` | 10 | 0,0495 | **0,0496** | §14.8; registro … / smoothing_glm / bps_nascosti |
| `ctrl_bps` | 10 | 0,0631 | **0,0649** (0,0646-0,0654) | §14b; registro 14b_controller / lfads_controller / bps_nascosti |
| `ctrl_fase` | 10 | 41,8 | **39,6** (38,8-40,8) | §14b; registro 14b_controller / lfads_controller / fase_tetto_pct |
| `ctrl_hz` | 10 | 18 | **18** (18,08, uguale con entrambi i bin) | registro 11_picco_spettro / spettro_popolazione / picco_hz (picco_18hz.py) |

## tracciabilita.md, slide_dati.json, scripts/soglia_slide_dati.py

- **scripts/soglia_slide_dati.py** r. 266-280: `nb4 = GIT / "notebooks/04_deep.ipynb"` →
  `GIT / "rep/19250108T110520/04_rep_estesa.out.ipynb"`; le espressioni regolari restano le stesse (le ho provate
  stanotte su entrambi i notebook: rep/notte_16_11/registro_04_estesa.py le usa identiche); fonti "(par. 14.8)" e
  "(par. 14b)" con il nuovo file; `nota="bin legacy"` → `nota=""`. Meglio ancora leggere dal registro (`registro`
  = sì): le righe ci sono. `ctrl_hz`: dal registro (picco_hz 18,078).
- **slide_dati.json**: per le 8 chiavi `v` e `t` come nella tabella sopra, `fonte` nuova, `nota` vuota (si rigenera
  con lo script, non a mano).
- **tracciabilita.md** r. 97-104: valori, fonti, "registro: sì", nota vuota (si rigenera con lo script).

## docs/soglia/prompt.md (non toccato)

- r. 39 (tabella "Un metodo è meglio di un altro"): "con 28 trial pareggia la GPFA sulla fase e la supera sui canali
  nascosti" → "con 28 trial raggiunge la GPFA su entrambe le misure, senza superarla".
- r. 218: "Con 28 trial pareggia la GPFA sulla fase (51,7% contro 51,1%, bin legacy) e la supera sui canali nascosti
  (0,0460 contro 0,0449, 3 semi su 3)" → "Con 28 trial la raggiunge: 50,6% contro 51,2% sulla fase e 0,0448 contro
  0,0451 sui canali nascosti, alla pari entro la variazione tra semi (1 e 2 semi su 3 sopra la GPFA)"; "(0,063)" →
  "(0,065)"; "(41,8%)" → "(39,6%)".
- r. 220: "Le varianti di LFADS del §14 (controller, 28 trial, VAE per bin) esistono solo con i bin legacy" → "sono
  state rifatte con i bin di FALCON il 16/11 (rep/19250108T110520/04_rep_estesa.out.ipynb)".
- r. 226: "Con controller 0,063 … 41,8% sulla fase (bin legacy)" → "0,065 … 39,6% sulla fase".
- r. 227: "fase 51,7% contro 51,1%, nascosti 0,0460 contro 0,0449. La curva di LFADS sale ancora, quella della GPFA è
  piatta (… bin legacy, non replicato)" → "fase 50,6% contro 51,2%, nascosti 0,0448 contro 0,0451. La curva di LFADS
  sale ancora (+5,3 punti e +0,0060 da 12 a 28 trial), la GPFA guadagna poco (+1,3 punti e +0,0025)"; ultima colonna
  "Sì: LFADS guadagna con i dati, la GPFA no" → "Sì: LFADS guadagna con i dati più della GPFA".
- r. 253: "con 28 trial pareggia o supera la GPFA" → "con 28 trial la raggiunge"; "(17,1% contro 25,8% sulla fase,
  bin legacy)" → "(17,1% contro 21,2% sulla fase)".
- r. 533 (scaletta, slide 10): "LFADS con 12 e con 28 trial (bin legacy)" → "(bin di FALCON)".

## Dossier (Claude Doc "Tesi H1 — dossier completo per la presentazione del 10/11", rev 84; non toccato)

| blocco | testo com'è | proposta |
|---|---|---|
| `m8gvykm1bca.45766` (tabella della slide 10) | "Con 28 trial (legacy) LFADS 51,7% contro 51,1% sulla fase, 0,0460 contro 0,0449; controller 0,0631 ma 41,8% sulla fase" | "Con 28 trial LFADS 50,6% contro 51,2% sulla fase, 0,0448 contro 0,0451 (alla pari: 1 e 2 semi su 3 sopra la GPFA); controller 0,0649 ma 39,6% sulla fase" |
| `.65603` (tabella delle obiezioni) | "Con 28 trial LFADS pareggia la GPFA sulla fase (bin legacy)" | "Con 28 trial LFADS pareggia la GPFA sulla fase e sui nascosti" |
| `.10566` (tabella bin legacy) | "Notebook 02_new, 03, 04 (il 04 carica con bins="legacy"); … riserva 15 (28 trial)" | aggiungere "il 04 è stato rifatto con i bin di FALCON il 16/11 (§7, §13.5-§15 compresi)"; togliere "riserva 15 (28 trial)" dall'elenco dei numeri legacy |
| `.58823` ("Quali numeri sono ancora legacy?") | "Notebook 02, 03, 04; …" | "Notebook 02 e 03 (il 04 rifatto il 16/11 con i bin di FALCON; il 03 rieseguito il 17/11, vedi resoconto)" |

## Slide 7 e 9 · due incongruenze già note tra slide e file (non dipendono dal run)

Fonte delle due segnalazioni: doc LaTeX, tab "Sources and notes", §4, e doc di lettura, tab Checks. **Nel file
results/soglia/slide/presentazione_H1.pptx del repo non le ritrovo**: la slide 7 del .pptx è la tabella della
letteratura (R1-R4, senza angoli principali) e la slide 9 la tabella della fase e dell'orologio (senza la MLE); la
slide 6 e la 14 dicono "42 su 42" angoli, come i file. Le due frasi stanno quindi in un'altra versione del deck
(probabilmente quella su Canva, che ha la numerazione dell'utente): vanno controllate lì.

| slide | sulla slide (secondo la segnalazione) | nei file | proposta |
|---|---|---|---|
| 7 | 24 angoli principali tra sessioni e 18 tra metà | 21 e 21: 7 righe (PCA K = 10, 25; FA K = 10, 15, 25; GPFA K = 10, 25) × 3 confronti, rep/tabelle/confronto.md r. 257-298; tutti sotto il 5° percentile dei tre nulli (42 su 42, come slide_dati.json `angoli_sotto` / `angoli_tot`) | "21 tra sessioni e 21 tra metà della stessa sessione (42 su 42 sotto il caso)" |
| 9 | MLE "21,9 → 1,7" | 1,7 con tutti i punti e 41,3 con un punto su 10 (results/soglia/r9_controlli.md r. 54: MLE10, h1_S1, 1,7 [1,7, 1,7] … 41,3 [40,6, 42,2]) | "MLE (k = 10) in S1: 1,7 con tutti i punti, 41,3 con un punto su 10" |

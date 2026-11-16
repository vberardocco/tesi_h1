# Proposta per slide, tracciabilità e dossier (notte del 16/11) · NON applicata

Niente di quanto segue è stato cambiato nei file: slide, presentazione, dossier (Claude Doc), results/soglia/
tracciabilita.md, results/soglia/slide/slide_dati.json e docs/soglia/prompt.md sono intatti. Qui c'è solo cosa
cambiare, con i valori e le fonti.

## In cima: il messaggio della slide 10

(Passo 2e, da scrivere quando il 04 esteso è finito.)

## Slide 10 · numeri "bin legacy" → bin di FALCON

(Passo 2d-2e, da fare.)

| chiave (slide_dati.json) | slide | valore vecchio (bin legacy) | valore nuovo (bin di FALCON) | fonte nuova |
|---|---|---|---|---|
| `l28_fase_gpfa` | 10 | 51,1 | | 04_rep_estesa, §14.8 |
| `l28_fase_lfads` | 10 | 51,7 | | §14.8 |
| `l28_bps_lfads` | 10 | 0,0460 | | §14.8 |
| `l28_bps_gpfa` | 10 | 0,0449 | | §14.8 |
| `l28_bps_smooth` | 10 | 0,0495 | | §14.8 |
| `ctrl_bps` | 10 | 0,0631 | | §14b |
| `ctrl_fase` | 10 | 41,8 | | §14b |
| `ctrl_hz` | 10 | 18 | | §14b (picco dello spettro) |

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

## tracciabilita.md, slide_dati.json, docs/soglia/prompt.md, dossier

(Passo 2e, da fare.)

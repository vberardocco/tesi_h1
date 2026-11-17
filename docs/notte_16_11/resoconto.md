# Notte del 16/11 · resoconto

Scritto a pezzi durante la notte (regola 10). Sezioni in fondo: scelte fatte da solo, cosa è fallito, cosa resta
all'utente.

## In cima: frasi della stesura che non reggono

Esiti secondo docs/notte_16_11/regole.md; dettagli in mappa_dagger.md e verdetti_04_estesa.md.

1. **Cap. 5.4, "More data and inferred inputs" (L `.14945`) e cap. 6.1 (L `.1172`): non reggono.** Con i bin di
   FALCON i 16 trial in più **non portano LFADS sopra la GPFA**: fase 50.6% (49.7-52.0 tra i semi) contro 51.2%
   (1 seme su 3 sopra; la media ora è sotto), nascosti 0.0448 (0.0441-0.0452) contro 0.0451 (2 semi su 3 sopra). Per
   la regola del §14 è un **pareggio**, non più "passes GPFA with 3 seeds of 3". Restano: il controller sopra la GPFA
   sui nascosti con 3 semi su 3 (12 trial 0.0649, 28 trial 0.0748). Frasi proposte nella mappa (A16-A18, C10).
2. **Novità della stessa regola**: con i **pezzi da 400 ms** (§14b, 12 trial, senza controller) LFADS supera la GPFA
   sugli stessi pezzi sui nascosti con **3 semi su 3** (0.0435, 0.0431-0.0438, contro 0.0422); prima 2 su 3. La tesi
   non ne parla (Tabella C.3 ha la riga, 46.2 e 0.0423 †): proposta nella mappa.
3. **Cap. 5.3 "None of them exceeds the 42.2%† of the 25 PCs"**: era falsa con i numeri vecchi (UMAP 42.6 > 42.2);
   con i bin di FALCON UMAP 40.9 (40.3-41.5) contro 41.4: regge sulla media, ma il seme migliore tocca il tetto
   (terzo esito, A7).
4. **Notebook 04, conclusioni su CEBRA che non reggono** (non sono nella stesura, sì nelle Letture del 04): "allenare
   di più peggiora" (5000 passi ora +2.7 con 3 semi su 3), "CEBRA vale UMAP" a 15 coordinate (ora +3.8 sopra),
   "distanza euclidea pari a CEBRA a 4 dimensioni" (ora 2.6 sotto); §13.6 "LFADS sopra la GPFA in 1 caso su 15 a
   12 trial" (ora 3 su 15).

## Macchina

- 16:30: Mac **a batteria** (64%, in scarica) e **lowpowermode 1**; dalle 16:50 all'alimentatore e lowpowermode 0
  (non ho cambiato l'impostazione: l'ha fatto il collegamento all'alimentatore).
- Disco: 8,7 GB liberi alle 16:30, 4,5 GB alle 16:50: lo **swap** (stesso disco) è passato da 7,8 a 11-12 GB.
- Sei processi `joblib loky` orfani del 27/10 (PID 20474, 20475, 20968, 20969, 21173, 21174; lavoratori di CEBRA di un
  vecchio kernel del 04, padre launchd) tengono circa 4 GB di memoria nello swap. Ho provato a chiuderli: il sistema
  di permessi l'ha negato e non ho insistito. Si chiudono con `kill 20474 20475 20968 20969 21173 21174`.

## Passo 0 · Preparazione (16:30 → )

- **0a** (16:30-16:34). prompt.md e regole.md, commit d6ec7ea prima di ogni calcolo. Branch nuovo `notte_16_11`
  (da `slide10_online`, a95869f), pushato su origin.
- **0b**. Situazione della macchina: sopra e in STATO.md.
- **0c** (16:34-16:41). rep/make_04_estesa.py (commit aa5bbb3). Sorgente ~/tesi_h1_git/notebooks/.src_04_deep.py:
  235 celle come la sorgente del 29/10, stessi tipi; differiscono solo le celle 0, 4, 55, 56, 58, 98, 162, 165 (testo)
  e 224 (bins="legacy" nelle sessioni EXTRA); i titoli delle celle tolte e di quelle in cui si inserisce codice
  coincidono. `bins="falcon"` nella cella 4 e nella 224; intestazione senza falcon_patch.py; skip =
  S2 | S3 | S10 | S11 | S6_ITER; tolti GP_7B e la riga HI_ACC di FIX_11B; uscite 04_rep_estesa.* e figures_estesa/;
  aggancio fig_en nella prima cella aggiunta. `deps.missing`: 0 nomi mancanti. Il §7-§8 non ridefinisce variabili
  usate dopo, tranne quelle volute (HI_ACC, X_GP, Y_SQRT, Zc, final_dec) e variabili temporanee di ciclo.
- **0e** (16:41-16:46), prima della prova. Notebook di verifica (stesse celle della replica del 29/10, con guardie che
  fermano il notebook se un modello non è su disco): **0 allenamenti**; 209 CEBRA, 89 LFADS e 16 GPFA riletti dalla
  cache. Le uscite stampate sono **identiche** a quelle di rep/19250108T110520/04_rep.out.ipynb in tutte le 108 celle di
  codice in comune, tranne i conteggi "eseguiti ora / riletti" (prima 0/N, ora N/0): l'io.py nuovo, senza
  falcon_patch, dà gli stessi dati della replica.
- **0d** prova breve. **Prova 1** (16:46-16:56): arrivata senza errori al §12.2 (celle 1-122 di 200, con tutto il §7);
  l'ho fermata io perché il disco era sceso a 2,2 GB liberi. Causa: i due processi di CEBRA (gruppo `POOL` del §2.3)
  restano vivi per tutto il notebook e crescono di circa 12 MB per allenamento (3 GB ciascuno dopo ~500 allenamenti),
  e lo swap che li contiene sta sullo stesso disco. Il comando di attesa è scattato da solo sul file di fine
  (fallito1): il meccanismo della regola 9 funziona. **Correzione** (commit 3771e62): nel 04 esteso i processi di
  CEBRA si rinnovano ogni 30 allenamenti e quelli di LFADS ogni 60; stessi allenamenti, stesso ordine dei risultati,
  stesse impronte (run_cebra e run_lfads_cached non entrano in job_key / lf_key); provato a parte con un gruppo loky
  (ordine dei risultati invariato, processi nuovi a ogni blocco). Chiusi i processi della prova 1 (avviati da me):
  swap da 12,6 a 9,1 GB, disco da 2,2 a 6,1 GB. **Prova 2** con cache nuova (16:57-17:38): ha eseguito tutte le celle
  fino al §15 senza errori di codice, ma si è fermata due volte per **disco pieno**: alle 17:25 nel §14d (il file del
  conteggio dei tentativi non si è potuto scrivere, e la coda ha ripreso dal "tentativo 1") e alle 17:36 nel pkl finale
  (il notebook eseguito non si è salvato). Causa vera: la cache della prova occupava **2,6 GB** (ogni modello LFADS salva
  fattori e frequenze di tutti i trial; il prompt stimava 1,5 GB per i modelli nuovi del run vero), più il pkl da 0,8 GB.
  Il terzo tentativo (dalla cache) l'ho fermato io: non serviva e avrebbe riempito di nuovo il disco. Correzione
  (commit 0e7badc): nel 04 esteso il salvataggio finale scrive prima un pkl piccolo (04_rep_estesa_numeri.pkl: numeri,
  tabelle, dizionari sotto 50 MB) e poi il pkl completo solo se dopo restano almeno 2 GB, cancellando il file parziale
  se la scrittura fallisce, così il notebook eseguito si salva comunque. Cancellati cache, pkl e figure della prova
  (tutti di stanotte): disco a 8,5 GB liberi. Il meccanismo di attesa ha funzionato tutte e tre le volte (la sessione
  è ripartita da sola sul file di fine).

## Passo 1 · Il run lungo

- **Finito alle 00:49:57** (7 h 09). Nessun errore. Due allarmi del disco: 22:11 (2,10 GB) e 00:01 (1,19 GB, swap
  salito da 12 a 13 GB); la seconda volta ho scelto di **non fermarlo** (mancavano ~40 minuti; fermarlo voleva dire
  rifare tutto il notebook con la stessa memoria) e ho abbassato la soglia d'emergenza a 0,6 GB. Il controllo dopo
  (rep/notte_16_11/controlla_cache.py: CRC di ogni archivio .npz e .pt scritto stanotte) non trova **nessun file
  troncato** su 2.055. Il pkl completo non è stato scritto (2,8 GB liberi, ne servivano 3); c'è il pkl dei numeri
  (04_rep_estesa_numeri.pkl, 698 MB, 86 numeri, 17 tabelle, 114 dizionari; esclusi 10 dizionari sopra 50 MB:
  traiettorie e previsioni, non numeri citati).
- Tempi: §7-§8 e celle fino al §13.4 entro le 18:55; §13.5 45 min; §14a 1 h 29; §14b 1 h 07; controlli 14 min; §14c
  22 min; §14d 1 h 54 (60 allenamenti LFADS e 5 GPFA).
- Alle 00:50 la coda è passata al 03 (nb03).

## Passo 2 · Confronti, tabelle, verdetti, registro (00:50 → )

- **2a**. Celle fino al §13.4 uguali alla replica del 29/10 (80 su 80 con lo stesso codice; le 13 con codice diverso
  danno le stesse uscite, a parte una frase scritta a mano nel sorgente). Basi a 12 trial = Tabelle 5.2-5.4 della tesi
  (colonna "rif. S1" di confronto.csv): nessuna differenza da spiegare. **Da sapere**: con i bin di FALCON cambiano
  anche i trial di test dei 5 blocchi (GroupKFold sui punti di valutazione, 1106 → 1099), quindi ogni confronto
  originale → nuovo somma binning e divisione dei trial (era già così il 29/10).
- **2b**. rep/tabelle/19250108T110520_estesa.md (`python rep/tabelle.py --estesa`): §7, §8, §13.5-§15, originale →
  rif. S1. Limite: la tabella del §13.6 (indice a due livelli) esce con le sole righe della FA; i valori di GPFA e
  LFADS sono nel testo stampato e in verdetti_04_estesa.md.
- **2c**. Verdetti in docs/notte_16_11/verdetti_04_estesa.md. §7: 12 regge, 3 non reggono (7a.2 "vale UMAP" a 15
  coordinate, 7a.3 "pari a CEBRA 4 dim", 7a.6 "allenare di più peggiora"). §8: punti 6 e 8 reggono, 1 e 7 terzo esito,
  3 non regge (per il §7a). §13: tutto regge tranne 13.6b (i conteggi dei casi sopra la GPFA: 3 su 15 a 12 trial).
  §14: stesse categorie tranne due: pezzi da 400 ms pareggio → **cambia**, 28 trial nascosti **cambia → pareggio**.
- **2d**. Registro (rep/notte_16_11/registro_04_estesa.py, dalla copia di lavoro, commit d4f15c5 senza "-dirty"): 11
  righe, esperimento replica_04_estesa, S1_set_1, bin falcon (righe del registro vivo 177.676 → 177.687; copia nel
  repo +11 con sync_registro.py). `ctrl_hz` era già scritto (picco_18hz.py, 18,08 Hz con entrambi i bin).

| chiave | vecchio (bin legacy) | nuovo (bin di FALCON) |
|---|---|---|
| `l28_fase_gpfa` | 51,1 | 51,2 |
| `l28_fase_lfads` | 51,7 | 50,6 |
| `l28_bps_lfads` | 0,0460 | 0,0448 |
| `l28_bps_gpfa` | 0,0449 | 0,0451 |
| `l28_bps_smooth` | 0,0495 | 0,0496 |
| `ctrl_bps` | 0,0631 | 0,0649 |
| `ctrl_fase` | 41,8 | 39,6 |
| `ctrl_hz` | 18 | 18 (18,08) |
| VAE §14.5: fase tetto / primi 3 / bit per spike / nuovi su visti | 17,1 / 12,8 / 0,0348 / 0,54 | 17,1 / 12,1 / 0,0345 / 0,53 |


- Lanciato verso le 17:41 nella coda di stanotte, dopo la prova (in anticipo sull'orario del prompt, 18:30). Dopo il
  04 la coda esegue: nb03, rep02_S1, rep02_S2, rep02_S5, rep04_S2, rep04_S5, nb01, nb02, nb04leg (Passi 3c-3d, in
  quest'ordine: prima il 03 e il 02_rep di S1, la copia del 04 originale per ultima).

## Passo 3 · Figure in inglese (parti fatte mentre giravano le prove)

- **Meccanismo** (src/tesi_h1/fig_en.py, come proposto nel prompt, con due aggiunte). `install(run)` sostituisce
  `Figure.savefig`: salva come prima e in più il pickle della figura e i parametri del salvataggio in
  ~/tesi_h1_work/fig_en/<run>/, e le stringhe visibili in `stringhe.jsonl`; un errore lì non ferma mai il salvataggio
  vero. `render(run, dizionario)` ricarica i pickle, traduce testi, tabelle, legende, tick fissi (anche quelli che
  matplotlib 3.10 mette in un `FuncFormatter` con un dizionario, non solo `FixedFormatter.seq`) e categorie (le unità
  si cambiano sul posto, perché formatter e locator condividono lo stesso dizionario), e salva `<nome>_en.png` con lo
  stesso dpi e bbox. Aggiunte: (1) i **parametri di stile** (rcParams) attivi al salvataggio si salvano e si rimettono
  al render: senza, una figura fatta con `font.size` 15 aveva i tick dell'asse y diversi (0-160 a passi di 20 invece di
  0/50/100/150); (2) le etichette dei tick in mathtext (`$\mathdefault{10^{2}}$`) contano come numeri.
- **Figure degli script di results/soglia**: tutte e 9 le figure in italiano rifatte dai CSV salvati, senza calcoli
  (scripts/fig_en_step10.py, scripts/fig_en_soglia.py, scripts/fig_en_run.py con lo stadio `--solo-figura` di
  soglia_step1d.py), con TESI_RESULTS su una cartella temporanea: registro con le stesse 177.674 righe prima e dopo,
  nessun file di risultati toccato. Le figure italiane rifatte sono identiche al pixel alle originali, tranne
  step9_iddim (0,26% dei pixel: il titolo; lo script è stato corretto dopo il PNG, "previsione P2 non confermata"
  al posto di "non replica"; la `_en` segue lo script). Le `_en` hanno le stesse dimensioni in pixel delle originali.
  Le tre figure della tesi (step1_saturazione, step10_tme, step10_isomap_singolo) sono anche in docs/figures_en/tesi/.
- **Già in inglese** (nessuna `_en`): results/crosssession fig_A-fig_D, stability fig_E (k5, k15) e fig_F,
  curva_componenti r2_vs_channels e r2_vs_components, replica/fig_latent_structure (controllate sui provini).
- **rep/angles (7), rep/fasi, rep/kin** (rep/notte_16_11/fig_en_rep.py, commit 8c75f2e): angles dal pickle
  rep/angles/angles.pkl (l'intestazione di angles.py esegue falcon_patch.py, superato, che con io.py nuovo si ferma:
  nel wrapper quella riga si salta, i dati vengono dal pickle); fasi dal pickle fasi_04.pkl, con lo stile del notebook
  (figure.dpi 110); kin_check.py non salva le curve della figura, quindi l'ho rieseguito tutto (correlazioni sulla
  cinematica, pochi secondi, nessun registro) con `bins="legacy"` come il 29/10: la tabella kin_check.csv rifatta è
  identica all'originale. Le 9 figure italiane rifatte sono identiche al pixel alle originali.
- Avanzamento (dal log per cella): fino al §13.4 e §7-§8 entro le 18:55 (§7 con i 285 allenamenti CEBRA compreso);
  §13.5 dalle 18:55 alle 19:40 (45 min, come la prima volta); §14a dalle 19:42 alle 21:11 (1 h 29); §14b dalle 21:11.
- Dalle 19:10 alle 21:32 la sessione è rimasta ferma per il limite d'uso dell'account; il run è andato avanti da solo.
- Disco: 3,7 GB liberi alle 21:32. I modelli nuovi scritti finora in cache_04 pesano 1,5 GB; lo swap è a 11 GB e il
  kernel del notebook ne tiene circa 5. Rischio di disco pieno prima della fine: il comando di attesa ora mi sveglia
  anche sotto i 2,2 GB liberi.
- **Figure del 04 esteso già salvate (§1-§14a, 16 figure)**: `_en` rese durante il run (figures/ e
  rep/19250108T110520/figures/). Le 12 gemelle italiane delle figure che c'erano anche nella replica del 29/10 sono
  **identiche al pixel** a rep/19250108T110520/figures: altra conferma che il 04 esteso rifà gli stessi numeri. Nel
  controllo visivo: **04_summary** (§8) ha nella legenda tre numeri scritti a mano nel codice del notebook, del primo
  binning ("42.2%", "44.9%", "48.5%"), mentre le linee sono calcolate (con i bin di FALCON 41.4, 43.6 e 50.1, da
  04_rep.out.ipynb celle 10, 39 e 63): nella `_en` le etichette dicono i valori delle linee; l'italiana (in
  figures_estesa) ha ancora i numeri vecchi. Da correggere nel sorgente del 04 (cella 97, righe 2761-2763 di
  .src_04_deep.py), se si vuole.

## Passo 3 · Figure in inglese, dopo il run (01:05 → )

- **03 rieseguito** (copia del .ipynb con l'aggancio fig_en, bin di FALCON per default di io.py): 8 minuti, nessun
  errore. Numeri nel registro (replica_03, 22 righe, rep/notte_16_11/registro_03.py, commit dc45d19): fase d = 3 PCA
  30.9 e Isomap 36.8 (uguali al 04_rep del 29/10), d = 10 Isomap 38.1 contro PCA 38.5 (prima 38.9 e 41.7), d = 25 39.4
  e 41.4; vicini conservati a d = 3 PCA 11.8, Isomap 14.9, UMAP 38.9 (gemelli 9.8, 10.4, 32.8).
- **02_rep di S1, S2, S5 e 04_rep di S2 rieseguiti per le figure**: uscite identiche a quelle del 29/10 (02_rep: 30
  celle su 30 in ogni sessione; 04_rep S2: 109 su 109), quindi le `_en` hanno gli stessi numeri delle figure italiane.
- **Traduzioni**: 154 stringhe nuove (03, 02_rep, 04_rep), tradotte a mano con i termini già nel dizionario (unseen
  trials, smoothed, raw counts, twins, phase recognised, ceiling, held-out/hidden channels); dizionario 491 voci,
  nessuna stringa mancante.
- **Render** (elenco_figure.py --render): 98 `_en` pronte all'01:08; mancano quelle delle esecuzioni ancora in coda
  (04_rep S5, copie di 01, 02_new e 04 originale). Le gemelle italiane rifatte sono identiche al pixel agli originali
  in 66 casi; differiscono, come atteso, le figure di figures/03_* e figures/04_* (originali con i bin vecchi, `_en`
  con quelli di FALCON): l'ELENCO lo dice riga per riga.
- **Controllo visivo** sui provini (fogli da 9) di tutte le `_en` del 03, del 04 esteso e dei 02_rep/04_rep di S1 e S2;
  a grandezza piena le figure della tesi 5.1 (02new_pca_phase_averages_en, dal 02_rep di S1) e 5.3
  (04_lfads_nodynamics_en, dal 04 esteso), copiate in docs/figures_en/tesi/ con le altre tre (step1_saturazione,
  step10_tme, step10_isomap_singolo). Trovato un secondo numero scritto a mano nel sorgente del 04 (r. 1632):
  il titolo di 04_twin_maps dice "1106 punti di valutazione" anche con i bin di FALCON (1099) e per S2 e S5; nella
  traduzione il numero è tolto ("the evaluation points"), le `_en` si rifanno al render finale.

## Passo 4 · Mappa dei † e suggerimenti nei due doc (01:00 → 01:13)

- **Mappa** (docs/notte_16_11/mappa_dagger.md): A1-A28 tutte con valore vecchio → nuovo, fonte, esito e frase proposta;
  B (note sul †), C (17 frasi senza † che dipendono dagli stessi calcoli), D (stesse grandezze in più punti, fonti delle
  Tabelle 5.2-5.3 verificate: sono le stesse misure del §12), E (9 figure contro didascalie), F (`\includegraphics` →
  `_en`, compresi i capitoli 2-4 del .tex), G (ogni suggerimento con il suo id).
- **Esiti**: non reggono A16-A18 (28 trial) e C10 (cap. 6.1, stessa frase), C11 (cap. 6.4, "with our first binning");
  terzo esito A7 (il seme migliore di UMAP tocca il tetto); tutte le altre reggono con i numeri nuovi. Novità: i pezzi
  da 400 ms (frase nuova proposta).
- **Suggerimenti** (sempre `"suggest": true`; nessuna modifica diretta, nessun commento, nessuno accettato), una scheda
  per paragrafo o per riga di tabella. Doc di lettura: 32 schede (cap. 5, cap. 6, App., Checks). Doc LaTeX: il primo
  suggerimento dentro un blocco di codice (A1, 5.1) è stato accettato dal doc, quindi ho proseguito con i suggerimenti
  anche lì: 46 schede (cap. 5, cap. 6, App., Sources). Riletti con `sinceRev` (L) o con una ricerca nel blocco (X):
  `<ins>`/`<del>` al posto giusto; nel doc X ogni scheda è stata accettata con il numero di parti atteso (una frase non
  trovata l'avrebbe fatta rifiutare).
- **Conteggio del registro** (Appendice A, per ultimo): 177.340 → 177.375 righe (+13 replica_04_estesa, +22
  replica_03). Il registro vivo ha 333 righe in più che non sono su questo branch (76 canali_sottospazio, 257 soglia
  dei controlli R9 a posteriori del 5/11): se la frase deve contarle, il totale è 177.632 (da decidere).

## Scelte fatte da solo

- Prove brevi fermate da me per il disco (prova 1 e terzo tentativo della prova 2); rinnovo dei processi di CEBRA e
  LFADS a blocchi e salvataggio finale a due pkl (commit 3771e62, 0e7badc). Stessi allenamenti, stesse impronte.
- Allarme del disco alle 00:01 (1,19 GB): run lasciato andare invece di fermarlo (mancavano ~40 minuti); controllo dopo:
  nessun archivio troncato.
- Lanciato il run lungo alle 17:41, prima delle 18:30 del prompt, appena finita la prova.
- Regola del rumore per le frasi "conta poco" (regole.md §3) e lettura dei tre esiti fissate prima dei numeri.
- Valori della Tabella C.3 per LFADS + Poisson con 3 semi (0.0408), come dice la didascalia ("range over 3 seeds"); con
  5 semi è 0.0407 (prima le due versioni coincidevano: 0.0404).
- Frase nuova proposta sui pezzi da 400 ms (non c'era nella stesura): la regola del §14 ora la fa scattare.
- Nella traduzione di 04_twin_maps tolto il numero di punti scritto a mano ("1106"); nella `_en` di 04_summary le
  etichette dicono i valori delle linee (41.4, 43.6, 50.1) invece dei numeri vecchi scritti a mano.
- Suggerimenti anche per `\includegraphics` → `_en` (doc X) e per i nomi dei file nelle didascalie (doc L).

## Cosa è fallito o non è stato fatto

- Prova 1 e prova 2 fermate dal disco (vedi Passo 0); nessun fallimento nel run vero.
- Il pkl completo del 04 esteso non è stato scritto (spazio); c'è quello dei numeri. Per rifarlo serve rieseguire il
  notebook dalla cache (i modelli ci sono tutti).
- Uccidere i 12 processi orfani del 27/10 (PID 20457 20458 20631-20634 20936 20937 21065-21068) è stato negato dal
  sistema di permessi; non ho insistito. Tengono swap, cioè disco.
- Degenhart 2020 "non verificata" (letteratura.md: PMC con captcha, Europe PMC in errore).
- Le slide 7 e 9 segnalate non corrispondono al .pptx del repo: probabilmente la versione su Canva (proposta).

## Cosa resta all'utente

1. Leggere "In cima" e decidere sui suggerimenti nei due doc (id nella mappa, §G). Il paragrafo 5.4 "More data and
   inferred inputs" e la frase del 6.1 sono le modifiche di sostanza.
2. Slide 10 e dossier: proposta in proposta_slide_dossier.md (il messaggio "LFADS supera la GPFA sui nascosti con 28
   trial" non regge più).
3. Conteggio del registro nell'Appendice A: includere o no le 333 righe che non sono su questo branch.
4. Se correggere nel sorgente del 04 i numeri scritti a mano (04_summary r. 2761-2763, titolo di 04_twin_maps r. 1632)
   e la riga stampata del §4 (consistenza "per versione") già corretta nel sorgente di lavoro.
5. Unire il branch notte_16_11 (nessun file originale toccato; tag esperimenti-2026-11-02 non spostato).

## Aggiornamento delle 07:15 (fine della coda)

- **Coda finita.** rep04_S5 01:08-01:14, nb01 01:14, nb04leg (04 originale, bin vecchi, dalla cache) 02:12-02:28, tutti senza errori. Il 04_rep di S5 coincide con quello del 29/10 in **109 celle su 109** (`confronta_uscite.py`).
- **02_new: fallito 3 volte, poi corretto e rieseguito.** Tre tentativi (01:14-02:12) fermi tutti nell'ultima cella di codice (MIN_PHASE_S, esclusione delle fasi corte) con `KeyError: 70`. La cella indicizza la durata delle fasi con `round(start_time / BIN_S)`, che coincide con l'inizio delle finestre di `io.phase_windows` solo con i bin vecchi; con quelli di FALCON le finestre cominciano un bin più avanti. Nella **sola copia** ho usato `io.time_to_bin(s, e.start_time)`, la funzione di `io.phase_windows` (commit ba3b9f9, `make_copie.py`). Verifica su S1: 119 finestre su 119 trovate (con l'indice vecchio 5 su 119), escluse le stesse 12 fasi corte. Rieseguita come `nb02b` 05:20-05:47, finita. **Il notebook originale notebooks/02_new.ipynb ha lo stesso problema** se lo si riesegue con il default di FALCON: non l'ho toccato; la correzione è una riga (decidi tu).
- **Disco alle 02:25: 0,45 GB liberi.** Causa: lo swap di sistema a 13 GB (i processi loky orfani delle esecuzioni precedenti, ~3,9 GB, che non ho potuto chiudere, più la macchina virtuale di Claude). Non ho cancellato niente; lo spazio è tornato da solo (6,6 GB alle 05:19, 4,9 GB alle 06:10). Il 04 originale non ne ha risentito.
- **Tempo perso.** Tra le 02:40 e le 05:19 gli strumenti sono rimasti fermi in attesa (timeout di un hook): circa tre ore senza lavoro.
- **Figure inglesi, ultime.** 242 stringhe nuove tradotte (dizionario: 733 voci, nessuna stringa senza traduzione). Nuove `_en`: 7 del 01, 16 del 02_new (bin di FALCON), 12 del 04 per le sezioni con i bin vecchi (§2, §3, §10, §11, dalla copia nb04leg), e le `_en` delle repliche di S2 e S5. `04_twin_maps_en` è stata rifatta senza il "1106" scritto a mano nel titolo. ELENCO rigenerato (160 righe).
- **Non fatto.**
  - Manca la `_en` di `02new_threshold_sketch`: l'esecuzione non l'ha prodotta e non ho avuto il tempo di capire perché.
  - Il **controllo visivo** di queste ultime 36 figure non è stato fatto (rese alle 07:11). Le 98 controllate prima restano controllate.
  - Da verificare nel dizionario: la voce `"l'orologio da solo (48.5%)"` è tradotta con "(50.1%)", cioè con un numero diverso. Può essere una correzione voluta di un numero scritto a mano, come il 1106, ma va ricontrollata.

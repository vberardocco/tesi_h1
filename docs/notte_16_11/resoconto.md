# Notte del 16/11 · resoconto

Scritto a pezzi durante la notte (regola 10). Sezioni in fondo: scelte fatte da solo, cosa è fallito, cosa resta
all'utente.

## In cima: frasi della stesura che non reggono

(Passo 4, da fare.) Già noto prima dei calcoli: nel cap. 5.3 "None of them exceeds the 42.2%† of the 25 PCs" era
falsa con i numeri vecchi (UMAP 42.6 > 42.2); con i bin di FALCON UMAP 40.9 (40.3-41.5) < 41.4 sulla media, ma il
seme migliore tocca il tetto.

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

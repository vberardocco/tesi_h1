# Notte del 16/11/2026 · 04 esteso con i bin di FALCON, valori † della stesura e figure in inglese

Stasera dalle 17 lavori **in autonomia fino alla fine**. Per questo compito l'utente fa un'eccezione esplicita alla regola "chiedere ok prima di procedere" (memoria tesi-chiedere-ok-prima-di-procedere): niente ok intermedi. Ti fermi solo quando tutto è fatto, oppure quando quello che resta è fallito due volte per una causa che non sai risolvere. Domattina l'utente legge il resoconto: alle 07:30 deve essere completo per quello che c'è (regola 10).

## Contesto (già verificato, non ricavarlo di nuovo)

- **Progetto.** Tesi su FALCON H1. Il repo è ~/tesi_h1_git (GitHub privata vberardocco/tesi_h1): commit e push a ogni passo chiuso; il tag `esperimenti-2026-11-02` non si sposta. Le esecuzioni girano in ~/tesi_h1_work, fuori da iCloud. Non lavorare in ~/Desktop/tesi_h1. Python: `/opt/miniconda3/envs/tesi-manifolds/bin/python`. Orientamento: ~/tesi_h1_work/README.md.
- **Bin.** Dal 30/10 `io.load_session` usa i bin di FALCON (`bins="falcon"`, il default). `bins="legacy"` è la vecchia convenzione, con gli spike dei 20 ms *dopo* il campione. Il notebook 04_deep carica i dati con `bins="legacy"`, anche le sessioni EXTRA del §14d. I numeri della tesi vengono dalla replica con i bin di FALCON: rep/<sid>/04_rep.out.ipynb del 29-30/10, con tabella in rep/tabelle/19250108T110520.md.
- **Cosa manca.** La replica ha tolto alcune celle (rep/cfg04.py): §2, §3.2-3.3, §7-§8, §10, §11.1-11.4 con il §11b, e §13.5-§15. Esistono quindi **solo con i bin vecchi**, e sono da rifare stanotte sulla sessione di riferimento 19250108T110520 (S1_set_1):
  - §7: sensibilità di CEBRA nella parte A; usa la cinematica, quindi è la sezione toccata davvero dai bin;
  - §8: riepilogo della parte A;
  - §13.5-13.7: prove con meno trial;
  - §14: tutte le varianti di LFADS (14a, 14b, i controlli del controller, 14c con VAE e Poisson, 14d con più dati);
  - §15: riepilogo finale.
- **Numeri citati in slide.** Le slide usano il §14.8 (chiavi `l28_*`) e il §14b (`ctrl_*`). In results/soglia/tracciabilita.md sono segnati "bin legacy". Il VAE del §14.5 (17,1% contro 25,8%) è citato nel testo di docs/soglia/prompt.md.
- **Tempi.** Durate misurate la prima volta, con i bin vecchi: §7 circa 45-50 min (~285 allenamenti CEBRA), §13.5 47 min (120 LFADS e 15 GPFA), §14a 1 h 35, §14b 1 h 20, controlli del controller 12 min, §14c 35 min, §14d 2 h. In tutto circa 7 h 20 di calcolo. Se `pmset -g` dice lowpowermode 1, i tempi raddoppiano: non cambiare l'impostazione, scrivilo nel resoconto.

## Regole fisse

1. **Scelte.** Ogni scelta non ovvia la prendi da solo e la scrivi nel resoconto, nella sezione "Scelte fatte da solo".
2. **Cosa non toccare.** I notebook originali (01-04, sia .ipynb sia .src_*). Le uscite della replica del 29-30/10 (rep/<sid>/04_rep.*, 02_rep.* e le figure esistenti). Slide, presentazione, dossier (Claude Doc), testo della tesi, results/soglia/tracciabilita.md, slide_dati.json, il tag. Le modifiche a slide e dossier le **proponi** in un file. Unica eccezione: nei due doc della stesura (Passo 4) puoi inserire **suggerimenti**, mai modifiche dirette.
   - Il .tex della tesi (capitoli 2-4 già scritti) sta nella cartella "TESI 2", quella che contiene build/tesi_magistrale.log. Si legge soltanto. Se non la trovi in pochi minuti, salta le parti che la usano e scrivilo.
3. **Mai sovrascrivere** un file esistente che non hai creato stanotte: ogni uscita nuova ha un nome nuovo.
4. **Esecuzioni lunghe.** Sempre con `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue`, `nohup caffeinate -i -s` e una coda con ripartenza: rep/run_queue.sh, o una sua copia in una cartella nuova con la propria queue.txt. LFADS gira su CPU (6 processi da un thread, come la replica). CEBRA gira su MPS, 2 alla volta, con il patch del seme che è già nel notebook. In ogni processo numpy si importa prima di torch.
5. **Disco.** Oggi sono liberi 8,2 GB. Servono circa 1,5 GB per i modelli LFADS nuovi, 0,1 GB per CEBRA, circa 1 GB per il pkl del 04 esteso, più i pickle delle figure. Prima di ogni passo lungo controlla `df -h`. Sotto i 2 GB liberi puoi cancellare **solo** file creati stanotte (cache di prova, pickle di figure già convertite). Se non basta, salta i passi che scrivono molto, scrivilo e vai avanti con gli altri.
6. **Errori.**
   - Un passo fallito si riprova: la coda fa 3 tentativi, e i modelli già allenati si rileggono dalla cache.
   - Se il kernel muore, trova la cella dal log per cella (rep/run_nb.py) prima di toccare il codice.
   - Se un passo fallisce 2 volte per la stessa causa e non la risolvi, saltalo, scrivilo e prosegui. Non fermarti.
7. **Registro.**
   - Dove: i numeri nuovi vanno in ~/tesi_h1_work/results/h1_runs.csv, scritti solo con `tesi_h1/results.py`. Copia il registro in ~/tesi_h1_git/results/ a ogni commit.
   - Chiavi: tutte e 12, con session "S1_set_1", bins "falcon" e l'esperimento nuovo "replica_04_estesa". Per le altre chiavi segui le righe esistenti dell'esperimento "replica".
   - Codice: va committato e copiato in ~/tesi_h1_work **prima** di lanciare, altrimenti il commit risulta "-dirty".
   - Figure: quando rigeneri le figure non scrivi mai nel registro. Usa `TESI_RESULTS` puntata a una cartella temporanea e conta le righe del registro prima e dopo.
8. **Stato.** Tieni aggiornato ~/tesi_h1_git/docs/notte_16_11/STATO.md: checklist, ora di inizio e fine di ogni passo, PID, dove sono i log. Se la conversazione viene riassunta, riparti da lì.
9. **Attese.** Non interrogare i job in background a intervalli brevi.
   - Il job lungo va staccato dalla sessione (nohup, in background). Così da solo non ti manda nessuna notifica quando finisce.
   - La notifica si aggancia a un comando di attesa separato, lanciato in background con un timeout esplicito: termina quando la coda scrive un file di fine (ok o fallito), oppure dopo 90 minuti. Se alla scadenza il file non c'è, rilancialo. In alternativa, un Monitor sul log della coda.
   - Il meccanismo si prova nel Passo 0d, prima del run vero.
   - Mentre aspetti, lavora alle parti leggere.
10. **Resoconto a pezzi e chiusura.** Scrivi docs/notte_16_11/resoconto.md a pezzi, alla fine di ogni passo, con commit e push: non solo alla fine. Alle 07:30 deve essere completo per quello che c'è. Se a quell'ora stai ancora lavorando, aggiornalo, fai commit e push, poi continua.

## Passo 0 · Preparazione (17:00 → 18:30 circa)

a. **Regole prima dei calcoli.**
   - Copia questo prompt in docs/notte_16_11/prompt.md.
   - Scrivi docs/notte_16_11/regole.md **prima di ogni calcolo**. Deve dire:
     - cosa si confronta: bin vecchi contro bin di FALCON, con stessi semi e stessi iperparametri;
     - la regola del §14 come è scritta nel notebook: il verdetto del §12 cambia se una variante porta LFADS sopra la GPFA alla pari, con lo stesso numero di fattori e con tutti e 3 i semi, su una delle due misure;
     - quando una conclusione del §7 o del §13.5-13.7 "cambia": definiscilo ora, partendo dalle frasi conclusive delle Letture del notebook;
     - gli esiti possibili sono tre, non due: la conclusione regge, cambia, oppure regge ma la differenza è dentro l'intervallo dei semi. Scrivi ora come si riconosce il terzo caso. La stessa distinzione vale per le frasi della stesura (Passo 4a).
   - Commit e push.
b. **Situazione della macchina.** Annota l'uscita di `pmset -g` (lowpowermode), di `pmset -g batt` e di `df -h`. `caffeinate -s` vale solo con l'alimentatore: se il Mac è a batteria, scrivilo in cima a STATO.md e nel resoconto, e prosegui.
c. **Notebook esteso.** Costruiscilo con uno script nuovo, rep/make_04_estesa.py; make_04.py non si modifica.
   - **Sorgente.** Usa ~/tesi_h1_git/notebooks/.src_04_deep.py. Quella in ~/tesi_h1_work/notebooks è più vecchia. Controlla che `parse()` dia lo stesso numero e tipo di celle della sorgente del 29/10, così gli indici di cfg04 restano validi: confronta i titoli delle celle tolte e di quelle in cui make_04 inserisce codice.
   - **Bin.** Sostituisci `bins="legacy"` con `bins="falcon"` sia nella cella del caricamento sia nella cella EXTRA del §14d.
   - **Intestazione.** Come `build_nb.header`, ma **senza** falcon_patch.py. Quel file è superato: con io.py nuovo sposterebbe i bin una seconda volta.
   - **Celle tolte.** `skip = S2 | S3 | S10 | S11 | S6_ITER`: rimetti S7_8 e S13B_15.
   - **Valori fissati.** Come nella replica: N_ITER 1000, N_ITER_BEH 1000, BEST_CFG (0.05, 0.3, 0.0), N_EP_LF 200, POOL_LF 6 processi. Il §3 e la griglia del §11b **non** si rifanno: sono stati scelti sui bin vecchi, e va scritto, nel resoconto e nella stesura (Passo 4, frase del capitolo 6.4).
   - **Due inserimenti di make_04.py da correggere**, perché con il §7 dentro diventano sbagliati:
     - GP_7B (cella 99) non serve più, perché il §7b c'è;
     - la riga `HI_ACC = {("PCA", 7): ...}` di FIX_11B sovrascriverebbe la tabella completa del §7a: va tolta.
   - **Uscite con nomi nuovi**, così il 04_rep del 29/10 resta intatto:
     - rep/19250108T110520/04_rep_estesa.ipynb, .out.ipynb e .pkl;
     - figure in rep/19250108T110520/figures_estesa/ (FIGS).
   - **Nomi mancanti.** Controlla le celle tenute con `rep/deps.py` (`missing`) e risolvi ogni nome.
   - **Figure.** L'aggancio delle figure (Passo 3a) va già nella prima cella.
d. **Prova breve.** Esegui `--prova` (cache a parte, 20 passi di CEBRA, 3 epoche di LFADS, 3 iterazioni della GPFA) fino in fondo, compreso il §15. Deve finire senza errori.
   - Lanciala con la stessa coda e lo stesso comando di attesa del run vero (regola 9): a fine prova la sessione deve ripartire da sola. Se non riparte, cambia meccanismo prima del Passo 1.
   - A prova finita cancella la sua cache.
e. **Cache prima del run vero.** Le impronte (`job_key`, `lf_key`, `gp_key`) dipendono dal codice e dai dati. Per tutte le celle che la replica del 29/10 aveva già eseguito (quelle fino al §13.4, tranne il §7 e il §8) i modelli devono essere già in ~/tesi_h1_work/cache_04.
   - Verificalo senza allenare: per esempio con un aggancio che conta gli allenamenti "da fare" invece di farli, o controllando che i file delle impronte esistano.
   - Atteso: 0 allenamenti nelle celle già presenti nella replica. Allenamenti nuovi solo nel §7 (circa 285 CEBRA), nel §13.5 (120 LFADS e 15 GPFA) e nel §14 (circa 375 LFADS).
   - Se c'è qualcosa da riallenare in una cella già presente nella replica, capisci perché prima di lanciare. Se è inevitabile, scrivilo e lancia lo stesso.
f. **Commit.** Commit e push del codice prima dei calcoli, poi copia in ~/tesi_h1_work.

## Passo 1 · Il run lungo (18:30 → 02:00-02:30 circa)

Lancia il notebook esteso con la coda. Se il run si interrompe, rilancialo: riparte dalla cache.

Mentre gira, fai le parti leggere, in quest'ordine:

1. **Passi 3a e 3b.** Comincia dalle tre figure della tesi fatte dagli script di results/soglia: step10_isomap_singolo, step1_saturazione, step10_tme.
2. **Copie pronte per dopo.** Prepara la copia del 03 (Passo 3d) e il 02_rep di S1 (Passo 3c, con la verifica "nulla da allenare"). Appena il 04 esteso finisce, lanciali in coda (prima il 03) e solo dopo comincia il Passo 2.
3. **Scheletro della mappa** (Passo 4a): tutte le righe, con frase, valore vecchio e fonte. I valori nuovi per ora solo dove sono "già con i bin di FALCON".
4. **Elenco degli `\includegraphics`**: quelli del doc LaTeX e quelli dei capitoli 2-4 nel .tex (sola lettura).
5. **Letteratura.** Il tab "Sources and notes" del doc LaTeX, §5, elenca 5 frasi scritte a memoria: 96 canali (Hochberg 2006); 90 caratteri al minuto (Willett 2021); stabilità fino a due anni (Gallego 2020); Degenhart ha usato più trial di due (6.3); i dataset di scimmia di FALCON hanno più trial di H1 (6.6). Controllale sugli articoli e scrivi docs/notte_16_11/letteratura.md: frase, fonte aperta (link), esito. Se non riesci ad aprire la fonte scrivi "non verificata": non confermare a memoria.
6. **Slide 7 e 9** nella proposta del Passo 2e (non dipendono dal run).

## Passo 2 · Risultati del 04 esteso

a. **Coerenza con il 29/10.** Le celle fino al §13.4 devono dare gli stessi numeri di rep/19250108T110520/04_rep.out.ipynb, perché i modelli sono gli stessi. Ogni differenza va spiegata.
   - Confronta anche le basi con 12 trial del §13.5 e del §14 con le tabelle 5.2-5.4 della stesura. In S1: fase GPFA 49.9, LFADS 45.7 (5 semi), FA 21.2; bit per spike FA 0.0357, GPFA 0.0426, LFADS 0.0389, GPFA con regressione di Poisson 0.0479. Dove lo stesso modello dà un numero diverso, scrivi perché (pezzi, numero di semi, K).
b. **Tabelle.** Fai la tabella "originale (bin vecchi) / rif. S1 (bin di FALCON)" per il §7, §8, §13.5-13.7, tutte le tabelle del §14 e il §15. Estendi rep/tabelle.py con una funzione nuova, nello stesso stile; uscita in rep/tabelle/19250108T110520_estesa.md.
c. **Verdetti.** Applica docs/notte_16_11/regole.md: la regola del §14 e le conclusioni del §7 e del §13.5-13.7, con i tre esiti.
d. **Numeri citati.** Valore vecchio → nuovo per ogni chiave del 04 segnata "bin legacy" in tracciabilita.md: l28_fase_gpfa, l28_fase_lfads, l28_bps_lfads, l28_bps_gpfa, l28_bps_smooth, ctrl_bps, ctrl_fase, ctrl_hz. Lo stesso per il VAE del §14.5. Scrivili nel registro con `results.log_run`.
e. **Proposta, non applicata.** Scrivi docs/notte_16_11/proposta_slide_dossier.md con cosa cambiare nella slide 10, in tracciabilita.md, slide_dati.json, docs/soglia/prompt.md e nel dossier. Se cambia il messaggio della slide 10 ("LFADS ha bisogno di più trial"; il controller segue un ritmo a ~18 Hz), dillo in cima.
   - Aggiungi le due incongruenze già note tra slide e file:
     - slide 7: 24 e 18 angoli principali; nei file 21 e 21 (rep/tabelle/confronto.md r. 257-298);
     - slide 9: MLE "21.9 → 1.7"; nei file 1.7 con tutti i punti e 41.3 con un punto su 10 (results/soglia/r9_controlli.md r. 54).
f. **Commit** e push.

## Passo 3 · Figure in inglese

**Scelte dell'utente:**
1. Le versioni inglesi sono file **nuovi** con suffisso `_en`, accanto all'originale (es. figures/04_folds.png → figures/04_folds_en.png). Le italiane restano intatte, perché le usano le slide.
2. Le figure dei notebook si rifanno **con i bin di FALCON**. Le sezioni del 04 sintetiche o non replicate (§2, §3, §10, §11) restano con i bin vecchi e si segnano così.

Conseguenza delle due scelte per il 04: la `_en` in figures/ ha i numeri dei bin di FALCON, quindi può differire dall'italiana che le sta accanto. L'ELENCO lo segna, e la gemella italiana con gli stessi numeri è in rep/19250108T110520/figures_estesa/.

**Da coprire** (verifica tu l'inventario esatto):
- ~/tesi_h1_git/figures: 68 figure (01_*, 02new_*, 03_*, 04_*);
- rep/<sid>/figures, per le tre sessioni;
- rep/angles/figures, rep/fasi/figures, rep/kin;
- results/**: 19 PNG fatti da scripts/*.py e rep/*.py con `savefig`;
- le figure del 04 esteso di stanotte;
- eventuali figure in ~/tesi_h1_work/slide10_online, evalai_clock_gpfa e curva_componenti. curva_componenti non è committata: lì metti solo le `_en` accanto alle originali e non committare.

**Prima le figure della tesi.** Vengono prima di tutte le altre.
- Sono gli `\includegraphics` del doc LaTeX e quelli dei capitoli 2-4 nel .tex che vengono dal repo.
- Nel doc LaTeX sono 9, e 5 hanno testo in italiano:
  - 02new_pca_phase_averages (rep/19250108T110520/figures, dal 02_rep di S1);
  - step10_isomap_singolo, step1_saturazione, step10_tme (results/soglia);
  - 04_lfads_nodynamics (dal 04 esteso).
- Le altre 4 sono già in inglese: r2_vs_components, fig_A_conditions_by_days, fig_E_stability_by_days_k15, r2_vs_channels.
- Copia le `_en` di queste figure in docs/figures_en/tesi/, con il nome che avranno in TESI 2/figures.
- Se per una di queste il pickle dà problemi, rifalla subito dal suo codice: non aspettare il resto.

a. **Meccanismo consigliato.** Puoi migliorarlo, ma scrivi cosa hai fatto. Un modulo src/tesi_h1/fig_en.py con due funzioni:
   - **`install(...)`** sostituisce `Figure.savefig`: salva come prima, e in più salva il pickle della figura e aggiunge tutte le stringhe visibili a un file di raccolta. I pickle vanno in ~/tesi_h1_work/fig_en/, fuori dal repo. Si installa nella prima cella dei notebook o all'inizio degli script.
   - **`render(...)`** ricarica i pickle, sostituisce i testi con il dizionario e salva `<nome>_en.png` con lo stesso dpi e bbox dell'originale.
   - **Testi da coprire:** titoli, suptitle, etichette degli assi, legende, annotazioni, testi liberi, etichette delle colorbar, celle delle tabelle ed etichette dei tick. Per i tick `findobj(Text)` non basta: le etichette fisse stanno nei formatter (`FixedFormatter.seq`) e quelle degli assi categoriali nelle unità.
   - **Numeri.** La virgola decimale italiana dentro le stringhe diventa punto, solo nella forma cifre,cifre isolata. Gli elenchi ("4,7,10,12") non si toccano: vanno nel dizionario come stringhe intere. Salva l'elenco delle conversioni fatte.
   - **Figure che non si serializzano:** rifalle rieseguendo il loro codice con il dizionario applicato prima di `savefig`, e segnale.
   - **Dizionario:** docs/figures_en/dizionario_it_en.json, con una voce per ogni stringa raccolta. Alla fine l'elenco delle stringhe senza traduzione deve essere vuoto.
   - **Terminologia:** coerente con results/conclusions_crosssession.md e results/table_timing.md, che sono già in inglese (held-in/held-out, zero-shot, recenter, hidden channels, bits per spike, phase decoding…). Nomi dei metodi e simboli restano invariati.
b. **Figure degli script** (results/ e rep/*.py). Rigenerale **senza rifare i calcoli**: usa lo stadio "solo analisi/figure" se c'è, altrimenti un piccolo wrapper che legge i CSV/NPZ salvati e chiama le funzioni di disegno. Non devono cambiare i dati: `git diff` sui file di risultati vuoto e registro con le stesse righe di prima.
c. **Repliche.**
   - Il 04 esteso su S1 ha già l'aggancio.
   - Per S2 e S5 (04_rep) e per i tre 02_rep: rieseguili dalla cache con l'aggancio, con uscite a nomi nuovi e senza il FOOTER (niente pkl da 0,9 GB). Prima verifica che non ci sia nulla da allenare.
   - Vale anche qui la correzione dell'intestazione del Passo 0c: senza falcon_patch.py, altrimenti con io.py nuovo i bin si spostano due volte.
   - A esecuzione finita confronta i numeri con i .out.ipynb del 29/10: devono coincidere. Ogni differenza va spiegata.
   - Mettili in coda dopo il run lungo, non in parallelo. Il 02_rep di S1 per primo, perché dà la figura 5.1 della tesi.
d. **Notebook originali.** Esegui copie, mai gli originali. Redirigi FIGS in una cartella nuova, ~/tesi_h1_work/fig_en/run_<nb>/, così figures/ non si tocca. Esegui una copia del **.ipynb** con l'aggancio in testa, non del .src, perché l'utente modifica i .ipynb a mano.
   - 01_dataset_exploration e 03_geometric: `io.load_session` usa già i bin di FALCON per default.
   - 02_new: idem. La cella che confronta i conteggi fatti a mano con `io.load_session` ora può stampare False; non deve fermare l'esecuzione.
   - 04_deep: le figure dal §1 al §15 vengono dalla replica estesa, con i bin di FALCON. Solo per il §2, §3, §10 e §11 esegui una copia del 04_deep.ipynb dalla cache_04: bin vecchi, RETRAIN False, nulla da allenare (verificalo prima). Ci vogliono circa 30 min.
   - Ordine: dopo il run lungo. Prima il 03, perché serve al Passo 4; la copia del 04 per ultima.
e. **Controllo visivo** di **ogni** figura `_en`: testi tagliati o sovrapposti, italiano rimasto, legende fuori posto. Fai fogli di provini con 6-9 miniature per immagine e apri a grandezza piena le figure dubbie. Correggi quello che trovi. Le figure della tesi aprile tutte a grandezza piena.
f. **Elenco.** docs/figures_en/ELENCO.md, con una riga per figura:
   - originale → `_en`;
   - da quale esecuzione viene;
   - bin: FALCON, legacy o sintetica;
   - se i numeri visibili differiscono da quelli della versione italiana.
g. **Commit** e push dei PNG `_en` e del dizionario; i pickle non si committano.

## Passo 4 · I valori con † nella stesura

Si fa dopo il Passo 2 e dopo l'esecuzione del 03 del Passo 3d. Lo scheletro della mappa è già pronto dal Passo 1.

**Dove.** La stesura sta in due doc di Claude Docs con lo stesso testo:
- "Tesi H1 - lettura": https://claude.ai/artifact/1vMKqpWtE2aDnWJS5G5feZ (id 0772f208-e4de-40ec-8300-4107dd89e4aa);
- "Tesi H1 - LaTeX": https://claude.ai/artifact/R9DGAa25PuD49a6QZiyNEg (id c380d59a-fd92-4fe7-8ee9-7cdbced3dc9d). Il testo LaTeX sta in blocchi di codice e il † è scritto `$^\dagger$`.

**Cosa.** Un † segna un valore calcolato su S1 con i bin vecchi. Il 16/11 c'erano:
- 27 † nel tab "Chapter 5 - Results";
- 1 † nel tab "Chapter 6 - Discussion" ("the per-bin autoencoder is 8.7 points below FA and LFADS is 4.4 points below GPFA": il † copre tutti e due i numeri);
- la frase che definisce il †, nel primo paragrafo del capitolo 5;
- la nota "Valori con †" nel tab Checks del doc di lettura;
- nel doc LaTeX, tab "Sources and notes": 8 † scritti con il carattere "†" e non con `\dagger` (la frase iniziale e 7 righe della tabella "Numero → file"), più la tabella delle figure e la nota "LFADS in S1";
- la Tabella C.3 ("with our first binning", tab "Abstract, App. A and C");
- la figura 5.3 (`04_lfads_nodynamics`).

Trovali con la ricerca del connettore: cerca sia "†" sia "dagger" in **tutti** i tab di entrambi i doc. Non affidarti solo a questo elenco: i doc possono essere cambiati.

**Testo senza † che dipende dagli stessi calcoli.** La ricerca del † non lo trova. Entra nella mappa con le stesse colonne:
- capitolo 5: "Modelling time is worth 25 to 30 points", "The nonlinear map adds nothing", "give the same order", "above every other model", "The gain sits in the channels above 3.5 Hz", "a rhythm at 18 Hz", "GPFA does not gain from the extra trials", "closes with 28", "LFADS needs more trials than GPFA";
- capitolo 6.1: il paragrafo "With 28 trials it reaches GPFA on the phase … a worse description of the phase";
- capitolo 6.4, "Scope of the within-session results": "exist only for S1 and with our first binning". Resta "only for S1". Al posto del primo binning va detto che gli iperparametri fissati nel Passo 0c (scelte del §3 e griglia del §11b) sono stati scelti con il primo binning;
- capitolo 6.6: i paragrafi sul controller e sul ritmo a 18 Hz;
- le didascalie della figura 5.3 e della tabella C.3.

Cerca anche "first binning", "28 trials", "18 Hz", "controller" e "3.5 Hz" in tutti i tab. In ogni paragrafo che tocchi ricontrolla tutti i numeri e tutti i confronti, anche quelli derivati (differenze, intervalli).

**Fonti già trovate** (verificale):
- **Già con i bin di FALCON** nelle repliche del 29/10, senza nuovi calcoli (verificato il 16/11):
  - PR con finestre casuali "between 49.5 and 51.6": rep/<sid>/02_rep.out.ipynb, cella 39 (§10.7 del 02). In S1 è identica: 49.5 / 50.4 / 52.1 / 51.6 con 1, 2, 4 e 7 ripetizioni. S2: 51.1 / 51.1 / 50.4 / 50.6. S5: 47.6 / 47.7 / 49.0 / 48.7.
  - seghettatura "6.9 and 7.09" e "0.012": tutte dalla tabella del §10.5 del 02 (02_rep.out.ipynb, cella 66). In S1 è identica:
    - PCA sui conteggi grezzi 6.9453;
    - FA sulla radice dei conteggi (K = 25) 7.0871;
    - PCA smussata 0.0122;
    - GPFA 0.0108.

    S2: 6.7156, 6.7277, 0.0117, 0.0044. S5: 5.7806, 5.7409, 0.0100, 0.0049. Attenzione: il 7.090 della cella 51 (FA sui conteggi, K = 15) e lo 0.012 della cella 42 del 04_rep sono misure diverse; la frase usa quelle del §10.5.
  - fase con d = 3 da PCA, Isomap, UMAP e 25 PC: 04_rep.out.ipynb, cella 10, colonna "qui": 30.9, 36.8, 40.9 (40.3-41.5) e 41.4, contro 32.4, 36.0, 42.6 e 42.2.

  Per questi † il valore c'è già: si toglie il segno e, per la fase, si cambiano i numeri. Il controllo "regge" del punto a vale anche per loro. Tre casi già noti, da proporre corretti:
  - "it stays between 49.5 and 51.6": i valori sono 49.5 / 50.4 / 52.1 / 51.6, quindi l'intervallo è 49.5-52.1;
  - "None of them exceeds the 42.2% of the 25 PCs": con i numeri vecchi era falsa (UMAP 42.6). Con i nuovi UMAP è 40.9 (40.3-41.5) contro 41.4: regge sulla media, ma il seme migliore tocca il tetto. Proponi una frase che lo dica;
  - "6.9 and 7.09": 6.9453 va scritto 6.95, con la stessa precisione di 7.09.

  Dove la frase dà già S2 e S5 per misure vicine (es. "GPFA to 0.0108 (0.0044 and 0.0049 in S2 and S5)"), proponi di aggiungere anche i valori di S2 e S5.
- **Dal 04 esteso di stanotte:**
  - i quattro modelli FA, VAE per bin, GPFA e LFADS (§14.5, fase e nascosti);
  - 28 trial (§14.7-14.8);
  - il controller e i suoi tre controlli (§14b, §14.4: −0.0181; 32.0% e 0.1% della varianza tra 16 e 20 Hz; la soglia a 3.5 Hz);
  - la curva dei trial (§13.5-13.7: 6.0/7.2/5.2/4.5 punti; 0.0114 → 0.0035; GPFA 51.4/51.1; FA 0.0358/0.0360);
  - le frasi della Discussione, la Tabella C.3 e la figura 5.3.
- **Dal 03 rieseguito con i bin di FALCON** (Passo 3d):
  - Isomap contro PCA a d = 10: 38.9 contro 41.7 (cella 33 del 03_geometric.ipynb originale);
  - i vicini conservati a d = 3: 38.6 / 12.0 / 14.6, e sui gemelli 32.6 / 9.8 (cella 57).

  Estrai questi numeri dall'esecuzione del 03 e scrivili nel registro: esperimento "replica_03", session S1_set_1, bins "falcon".

a. **La mappa**, in docs/notte_16_11/mappa_dagger.md. Una riga per ogni † di entrambi i doc, per ogni testo senza † dell'elenco sopra, più la Tabella C.3 e la figura 5.3. Per ogni riga:
   - la frase com'è;
   - valore vecchio → nuovo;
   - la fonte (file e cella, o riga del registro);
   - l'esito: "regge", "non regge", oppure "regge, ma dentro l'intervallo dei semi";
   - la frase proposta.

   Una frase non regge se il numero nuovo cambia un confronto o un ordine che la frase afferma. Esempi: "LFADS 51.7 contro 51.1 della GPFA", "supera la GPFA con 3 semi su 3", "nessuna supera i 25 PC", "da d = 10 Isomap scende sotto PCA". In quel caso proponi la frase riscritta, con il motivo, e mettila in cima al resoconto. Non scegliere tra versioni diverse: fai una sola proposta motivata. Nel terzo esito la frase proposta attenua il confronto.

   **Stesso confronto in più punti.** "LFADS sotto GPFA in S1 con 12 trial" compare tre volte con protocolli diversi: 4.2 punti nel 5.4 (tabelle 5.2 e 5.3, LFADS con 5 semi), 4.4 nel 6.1 (2 × 2 del §14.5, 3 semi, stessi pezzi), 4.5 nel 5.5 (curva del §13.5). Non unificarli: ogni frase proposta deve dire a quale tabella o figura si riferisce e con quanti semi. Elenca nella mappa ogni grandezza che nella stesura compare con due valori.

   **Figure.** Per ognuna delle 9 figure del doc LaTeX apri l'immagine (la `_en` dove c'è) e confronta la didascalia e il testo che la cita (pannelli, sinistra e destra, barre e linee, "Look at the left panel"). Le didascalie sono state scritte senza guardare le immagini. Le differenze entrano nella mappa.
b. **I suggerimenti.** Solo quando la mappa è completa e i numeri sono controllati, inserisci le modifiche nei due doc come **suggerimenti**.
   - Prima della prima modifica leggi `guide( items = ["topic.index", "topic.suggestions"] )`.
   - Mai modifiche dirette, mai accettare un suggerimento, mai commenti al posto dei suggerimenti.
   - Ogni chiamata ha `"suggest": true` nel payload, accanto a `ops`. Senza, la modifica entra diretta. La guida del connettore dice che in un run non presidiato si modifica direttamente: qui non vale, sono sempre suggerimenti.
   - Dopo ogni gruppo di chiamate rileggi con `sinceRev` e controlla che le modifiche compaiano come `<ins>`/`<del>`. Se una è entrata diretta, ripristina subito il testo di prima e scrivilo nel resoconto.
   - Cita solo le parole che cambiano. Una scheda per paragrafo: un solo `update` con tutte le sostituzioni di quel paragrafo. La riscrittura di una frase che non regge è una scheda a parte, se il connettore la accetta nello stesso paragrafo; altrimenti una scheda sola, e lo scrivi nella mappa.
   - Nel doc LaTeX il testo sta in blocchi di codice: prova prima con un solo suggerimento. Se viene rifiutato non forzare e non passare ai commenti: scrivi le sostituzioni LaTeX (stringa vecchia → stringa nuova, pronte da incollare) in mappa_dagger.md e dillo in cima al resoconto.
   - Prima di scrivere rileggi i blocchi che tocchi, perché l'utente può averli cambiati. Se un blocco è cambiato, parti dalla versione nuova.
   - Alla fine ogni suggerimento del doc di lettura deve avere il gemello nel doc LaTeX, con gli stessi numeri. Fanno eccezione i tab che esistono in un doc solo (Checks, Sources and notes).

   Cosa suggerire:
   - ogni † → il valore nuovo senza †; dove la frase non regge, la frase proposta;
   - il testo senza † dell'elenco sopra → i numeri nuovi o la frase proposta;
   - la frase che definisce il †, nel primo paragrafo del capitolo 5 → da togliere;
   - la nota "Valori con †" del tab Checks → riscritta (ora tutti i valori sono con i bin di FALCON);
   - il tab "Sources and notes" del doc LaTeX → frase iniziale senza il †; nelle 7 righe i numeri nuovi e la colonna "File e riga" con file e cella nuovi, o la riga del registro; la tabella delle figure con i file `_en`; la nota "LFADS in S1" con i valori di stanotte;
   - la Tabella C.3 → valori nuovi, didascalia senza "with our first binning";
   - le didascalie che non corrispondono all'immagine → corrette;
   - le frasi di letteratura che dal controllo del Passo 1 risultano sbagliate → corrette, con la fonte nella mappa;
   - Appendice A: il numero di righe del registro e la loro ripartizione → i numeri nuovi. Il conteggio si fa per ultimo, dopo tutti i `log_run` (anche "replica_03"). Il paragrafo "Binning" sta nel .tex, che non si tocca: resta, perché racconta il cambio, ma senza riferimenti al †. Se lo cita, metti il testo proposto nel resoconto;
   - figure: non cambiare i nomi in `\includegraphics`. Nella mappa elenca, per ogni `\includegraphics` del doc LaTeX e dei capitoli 2-4 del .tex, il file `_en` da usare (dall'ELENCO del Passo 3f).
c. **Nel resoconto:** quanti suggerimenti hai inserito in ogni doc e quali frasi non reggono.

## Priorità, se il tempo non basta

1. Passo 2: 04 esteso e numeri della slide 10.
2. Esecuzione del 03 con i bin di FALCON (Passo 3d) e Passo 4: mappa dei † e suggerimenti.
3. Le figure che la tesi include, in docs/figures_en/tesi/, e il controllo delle loro didascalie.
4. Figure degli script e delle repliche.
5. Figure dei notebook 01 e 02.
6. Figure del §2, §3, §10 e §11 del 04.

Non lasciare nulla a metà senza scriverlo.

## Fine

- **Resoconto** in italiano, in docs/notte_16_11/resoconto.md (scritto a pezzi, regola 10):
  - cosa è stato fatto;
  - durate reali di ogni passo, con gli orari;
  - cosa è fallito e perché;
  - le scelte fatte da solo;
  - i verdetti;
  - la tabella vecchio → nuovo dei numeri citati;
  - per la stesura: le frasi che non reggono più, in cima, e quanti suggerimenti ci sono in ogni doc;
  - l'esito del controllo sulle 5 frasi di letteratura;
  - cosa resta da fare all'utente:
    - accettare o rifiutare i suggerimenti nei due doc;
    - approvare la proposta per slide e dossier;
    - copiare le figure di docs/figures_en/tesi/ in TESI 2/figures e passare le figure del LaTeX alle versioni `_en`;
    - correggere l'eq. 4.1 della tesi, che descrive ancora i bin come [t_k, t_k+20 ms);
    - sostituire la sezione 1.3 nel .tex e copiare le 7 chiavi BibTeX nuove in references.bib;
    - compilare e controllare il numero di pagine (limite 120).
- **Commit e push** finali.
- **Memoria del progetto:** un file nuovo per la notte del 16/11, collegato da MEMORY.md; aggiorna anche tesi-binning-sfasato-falcon.
- Poi fermati.

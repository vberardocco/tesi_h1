# Prompt · Aggiornare il dossier con la verifica degli stimatori e i controlli di R9 (5/11 sera)

Aggiorna il documento **"Tesi H1 — dossier completo per la presentazione del 10/11"** con i lavori fatti la sera del
5/11 dopo la fase 2: la verifica degli stimatori di dimensione intrinseca (passo 1), la correzione del testo di R9
(passo 0) e i controlli a posteriori di R9 (passi 2 e 3). Il dossier oggi si ferma al commit a3ec5c3 (5/11, 19:11).

## Regole per chi modifica

- Mantieni lo stile del dossier: frasi brevi, numeri S1 / S2 / S5, virgola decimale, fonti come `file r. N`, percorsi
  relativi a `~/tesi_h1_git` (branch `soglia`). Usa solo i numeri di questo prompt o dei file citati. Non inventare.
- Tutto quello che viene dai passi 2-3 è **a posteriori**: scrivilo così in ogni punto in cui compare. Non cambia R9.
- Il deck (pptx e Canva) **non si tocca**. Le modifiche alle slide vanno solo come proposte nella sezione 12.
- Niente push. I commit sono locali sul branch `soglia`. Al 5/11 sera `origin/soglia` è fermo a `2634253`.
- Alla fine elenca le modifiche fatte, sezione per sezione, e le frasi del dossier che hai tolto.

## I fatti da aggiungere

### Passo 1 · Verifica degli stimatori (commit `ed8494b`, `2634253`)

- Script `scripts/verifica_stimatori_id.py`, collaudo dei riferimenti in `docs/soglia/collaudo_riferimenti.md`.
- Funzioni del repo collegate, senza modificarle: `soglia2.stima_id` (TwoNN, MLE10) e `soglia2.stime_theiler`.
- Test 1: 7 casi con dimensione nota, immersi in 160 dimensioni, n = 4000. Test 2: finestra di Theiler su traiettorie
  lente, w da 0 a 40 bin.
- Risultato: il repo coincide con almeno un riferimento (Facco 2017, scikit-dimension, Levina-Bickel,
  MacKay-Ghahramani) in **21 righe su 21**, tolleranza 5%.
  Fonte: `~/tesi_h1_work/results/soglia/verifica_id/verifica_id.md r. 29`. Registro: condition `9_verifica_stimatori_id`.
- La MLE del repo è la variante di **Levina-Bickel** (media delle stime locali, `comb="mean"`). Su dati puliti sta
  circa il 10% sopra MacKay-Ghahramani: per esempio 6,64 contro 5,90 sulla sfera S^6.

### Passo 0 · Correzione del testo di R9 (commit `9821d43`, `4214fc2`)

- La frase corretta, da usare ovunque al posto di "R9 non replica Altan 2021 (0 celle su 15)":
  > "La previsione P2, che abbiamo derivato da Altan 2021, non è confermata in nessuna delle 15 celle
  > (5 stimatori × 3 sessioni)."
- Altan 2021 non ha una tabella con queste celle: la griglia stimatore × sessione è nostra (regole R9, precisazione P2,
  `docs/soglia/regole_decisione.md`). Da Altan vengono gli stimatori e la previsione qualitativa sui dati rumorosi.
- Fonte: `results/soglia/fase2_sintesi.md r. 9, 16, 62`.

### Passi 2-3 · Controlli a posteriori di R9 (commit `067e8f5` → `292730d`)

**Domanda.** Le stime di R9 "seguono il campionamento". È un limite degli stimatori su dati come H1, o H1 non ha una
dimensione intrinseca netta?

**Regole.** Scritte prima dei calcoli: `docs/soglia/regole_r9_controlli.md` (commit `067e8f5`). Dopo i test, e prima
delle curve sui dati veri, sono state modificate a posteriori ("opzione 1", commit `c2bb544`, stesso file r. 80-96).

**Generatore** (`src/tesi_h1/soglia2.py`, test in `tests/test_soglia2.py`, 10 test verdi):
- latenti su S^6 (dimensione 6), lenti nel tempo (σ_lat 5 o 10 bin);
- mappa non lineare tanh con 64 unità, poi 160 canali;
- tassi = frequenze dei canali di S1 · exp(g S), conteggi di Poisson;
- stesso preprocessing dell'ingresso (a) di H1 (gaussiana 50 ms, z-score), 5507 bin come (a) di S1, 3 semi.

**Guadagno g.** Scelto perché la quota condivisa FA, misurata come nella slide 5, sia quella di H1 (0,167). Si ottiene
con g = 0,36 e 0,35. Gli altri livelli sono 0,45 (g ≈ 0,9) e 0,58.

**Modifica a posteriori (opzione 1)**, da dichiarare:
- Il livello 0,65 del piano non si raggiunge: la quota FA sale fino a circa 0,59 (g ≈ 1,4) e poi scende. Al suo posto
  c'è il massimo raggiungibile, 0,58.
- Decide solo il livello di H1 (0,167).
- Il controllo senza rumore (T2) si legge sulle mediane dei 3 semi. Un seme dà 7,51 contro la soglia di 7,5.
- La quota "vera" del generatore è 0,17 / 0,58-0,59 / 0,77-0,80 ai tre livelli (`r9_controlli.md r. 7`).

**Risultati** (`results/soglia/r9_controlli.md`, figura `results/soglia/r9_curve.png`). Curva di diradamento, un bin ogni
10 e ogni 20, mediane:

| dataset | TwoNN | MLE10 | intorno a 6 |
|---|---|---|---|
| generatore senza rumore (d = 6) | 5,7-6,7 | 6,5-7,3 | sì |
| generatore con la quota di H1 (d = 6) | 42-46 | 39-43 | no |
| generatore, quota 0,45 / 0,58 | 23-26 / 14-16 | 21-24 / 15-17 | no |
| H1 S1 / S2 / S5 | 40-43 | 38-41 | no |
| gemelli di R9 | 46-52 | 46-50 | — |

Fonti: `r9_controlli.md r. 9` (sensibilità), `r. 11` (frase), `r. 17-46` (tabella delle letture).

**Lettura.** Sensibilità ok: senza rumore gli stimatori vedono il 6. Con il rapporto segnale/rumore di H1 lo stesso
generatore dà circa 40, come H1. Quindi vale la **frase B**:
> "Con il rapporto segnale/rumore e il campionamento di H1, TwoNN e MLE non stimano la dimensione intrinseca nemmeno
> quando esiste per costruzione."

**Lo stesso vale per le altre due curve:**
- Campionamento casuale (MLE10 su S1, da 500 punti a tutti): H1 21,9 → 1,7, controllo 23,5 → 1,7
  (`r9_controlli.md r. 89, 93`). L'1,7 di R9 esce anche da un dataset che ha 6 dimensioni.
- Finestra di Theiler: H1 e controllo salgono insieme, MLE10 a circa 68 e TwoNN a circa 160 con w ≥ 10 bin
  (`r. 124, 128, 139, 143`). I valori della R9b sono quindi quelli che dà anche il controllo.

**H1 contro gemelli.** H1 è fuori dall'intervallo dei gemelli in 99 punti su 102 (`r. 157`), ma di poco: a m = 10-20
H1 sta circa il 15% sotto i gemelli. Non va letto come una dimensione intrinseca bassa.

**Limiti da dire:**
- un solo generatore (mappa tanh, Poisson, frequenze di S1);
- 5507 bin contigui contro i bin delle fasi di movimento di H1;
- quota FA misurata sui 5507 bin, mentre per H1 è su tutta la sessione;
- solo l'ingresso (a);
- la modifica a posteriori delle regole;
- le stime della MLE sono quelle di Levina-Bickel.

**Tempi:** curve circa 13 minuti su 6 processi, calibrazione circa 15 minuti, test 4 minuti.
**Registro:** condition `9c_*`. Le righe compaiono due volte con gli stessi valori; valgono quelle del commit `6246958`.

## Dove intervenire nel dossier

1. **Intestazione e convenzioni (p. 1).** HEAD da `a3ec5c3` a `292730d` (5/11 sera). Aggiungi che gli ultimi 8 commit
   non sono pushati.
2. **Sezione 1, "cosa non ho dimostrato" (p. 1-2).**
   - Sostituisci "R9 non replica Altan 2021 (0 celle su 15)" con la frase corretta del passo 0.
   - Sostituisci "nessuno stimatore dà una dimensione intrinseca stabile" con: "con il rapporto segnale/rumore di H1
     gli stimatori di dimensione intrinseca non sono informativi: non vedono nemmeno una dimensione 6 costruita
     apposta (controllo a posteriori)".
   - Attenzione: non scrivere "H1 non ha una dimensione intrinseca bassa". La frase B dice che non si può misurare.
3. **Sezione 4, metodi (p. 11, TwoNN).** Aggiungi la verifica del passo 1 (21/21) e la nota su Levina-Bickel.
4. **Sezione 6, Canva 9 (p. 15).**
   - Punto 3: frase corretta.
   - Risposta a "Perché TwoNN esplode?": aggiungi la frase sul controllo. Un dataset con d = 6 e lo stesso rumore dà
     gli stessi valori di H1, mentre senza rumore dà circa 6.
   - Nuova domanda probabile: "Allora H1 non ha una dimensione intrinseca?" Risposta: non si può dire né sì né no con
     questi stimatori a questo rapporto segnale/rumore. Serve più segnale: con la quota 0,58 le stime scendono a 15,
     ancora lontane da 6.
5. **Sezione 7, regole (p. 19-21).**
   - Nella riga R9 cambia "replica Altan" in "previsione P2 confermata", e lo stesso per il verdetto.
   - Aggiungi tra le analisi a posteriori il passo 1, le regole `067e8f5` e la modifica "opzione 1" (`c2bb544`) con
     il motivo.
6. **Sezione 8, letteratura (p. 22-23).**
   - Riga Altan: "R9 ha provato a replicare la loro previsione: non replica" → "la previsione P2, che abbiamo
     derivato da Altan, non è confermata; un controllo a posteriori mostra che con il rumore di H1 gli stimatori non
     vedono nemmeno d = 6".
   - Riga Facco / Levina-Bickel: verificati contro riferimenti indipendenti.
7. **Sezione 9, domande.**
   - Domanda 3 e domanda 6: allinea alla frase B.
   - Domanda 33 ("Perché TwoNN dà da 7,5 a 68?"): aggiungi il controllo positivo.
   - Nuova domanda: "Come sai che gli stimatori funzionano?" Risposta: passo 1 (21/21) e controllo senza rumore
     (circa 6).
8. **Sezione 10, punti deboli.**
   - Aggiungi tra le analisi a posteriori (riga 17) i controlli di R9 e la modifica delle regole.
   - Nuovo limite: un solo generatore, livello 0,65 non raggiungibile.
9. **Sezione 11, discrepanze.** Ovunque compare "R9 non replica Altan" (righe 1, 17 e sezione 12), metti la frase
   corretta. La nota "TwoNN coerente con Altan" degli appunti di studio va rivista alla luce della frase B.
10. **Sezione 12, proposte per le slide (solo proposte, deck non toccato).**
    - Slide di riserva. Titolo: "Con il segnale/rumore di H1, TwoNN e MLE non vedono nemmeno una dimensione 6 costruita
      apposta". Figura: versione ridotta di `r9_curve.png` con la sola curva di diradamento, TwoNN e MLE10, H1 nelle
      tre sessioni, la fascia dei gemelli, il controllo senza rumore, il controllo alla quota di H1 e la linea a 6.
      In basso: "Analisi a posteriori; non cambia R9".
    - Nota della slide 8 (pptx), al posto di "TwoNN va da 7,5 a 67,7 secondo il campionamento, quasi uguale sul
      gemello":
      > "TwoNN e MLE su H1 dipendono dal campionamento (MLE da 1,7 a circa 40). Un generatore con dimensione 6 e lo
      > stesso rapporto segnale/rumore di H1 dà gli stessi valori, mentre senza rumore dà circa 6: con questi dati gli
      > stimatori non misurano la dimensione intrinseca (controllo a posteriori, r9_controlli.md)."
11. **Sezione 13, glossario.** Aggiungi tre voci:
    - "Controllo positivo": dati sintetici con la risposta nota, trattati come i dati veri.
    - "Diradamento": un bin ogni m, per togliere la catena del tempo.
    - "Levina-Bickel / MacKay-Ghahramani": due modi di mediare le stime locali della MLE.
12. **Sezione 14, discorso (slide 9, versione completa e corta).** Dopo "the estimators measure that chain in time",
    proponi una frase. Non sostituire il testo senza OK.
    > "A synthetic control with six dimensions and the same noise as H1 gives the same values, while without noise it
    > gives six: at this signal-to-noise ratio these estimators cannot measure intrinsic dimension."

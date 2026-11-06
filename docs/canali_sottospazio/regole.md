# Canali contro sottospazio: quale dei due è più stabile tra i giorni — regole

Scritte il 6/11/2026, **prima** di qualsiasi calcolo su questo confronto. Branch `canali_sottospazio`.
Domanda: le risposte nel sottospazio FA si conservano tra i giorni meglio di quelle dei singoli canali?

Le due affermazioni restano separate e hanno ciascuna la propria frase:
- **A (geometria)**: la struttura condivisa è più stabile dei singoli canali?
- **B (decodifica)**: un decoder che passa per il sottospazio peggiora coi giorni più lentamente di uno sui canali?

Un esito positivo in A non dice niente su B, e viceversa.

## Parte A — stabilità delle risposte

### Dati

- 170 canali attivi (gli stessi del protocollo cross-sessione), bin FALCON da 20 ms.
- **Modello (il "passato")**: FA con K = 15 (ricetta `FAm` del decoder: z-score con media e sd dei dati del modello,
  `svd_method="lapack"`, `random_state=0`) stimata su **tutti i trial delle sessioni dei giorni S0, S1, S2**
  (7 file, 82 trial).
- **Blocchi da valutare (il "futuro")**: blocchi da 3 trial consecutivi dei giorni S3, S4, S5, non sovrapposti
  dall'inizio del file (29 blocchi), più le 14 held-out intere (3 trial ciascuna). In tutto 43 blocchi, giorni
  S3-S12 (10 giorni, distanze da 0 a 25 giorni).
- **Perché non la FA congelata del decoder**: quella è stimata su tutte le held-in, quindi anche sui blocchi di S3-S5,
  che servono come riferimento dentro la sessione. Il sottospazio non deve aver visto i blocchi su cui lo si valuta.
  Differenza dichiarata: la parte B usa invece i run del decoder, con la FA congelata su tutte le held-in.

### Profili di risposta

Per ogni blocco e ogni segnale:
1. conteggi z-scorati con media e sd del modello, smussati con una gaussiana σ = 50 ms (2,5 bin) su tutto il trial;
2. finestre da 1 s all'inizio di ogni fase di movimento (`Trial.windows`); media sui trial del blocco, fase per fase;
3. si concatenano le fasi in ordine fisso. Si usano solo le fasi che hanno almeno una finestra in **tutti** i
   blocchi (attese 7 su 8: la finestra di Release esce spesso dal trial). Le due versioni del task (trial pari e
   dispari) si mettono insieme.

Il profilo ha quindi 50 × (numero di fasi) punti.

**Segnali.** Ognuno è una direzione dello spazio dei 170 canali z-scorati, di norma 1:
- **canali**: le 170 direzioni degli assi;
- **FA**: le 15 direzioni della base ortonormale di S = L Lᵀ del modello, ordinate per varianza condivisa (come in
  `stability.Sub`); sensibilità: le prime 5;
- **caso uniforme**: 1000 basi ortonormali casuali di 15 direzioni (QR di una matrice gaussiana, seme 20261106),
  le stesse per tutti i blocchi;
- **caso con la forma della covarianza** (secondario): 1000 basi estratte come in Elsayed 2016 dalla covarianza dei
  dati z-scorati del modello (`stability.sampler`).

### Misura

- Per una coppia di blocchi (a, b) e un segnale: r di Pearson tra il profilo in a e quello in b. Pearson toglie media
  e scala del profilo, quindi la misura riguarda la **forma** della risposta: uno spostamento della media o un
  guadagno diverso non contano (sono la parte che la ricentratura corregge già).
- Per una famiglia di segnali: r̄ = media degli r. Un canale con profilo costante in uno dei due blocchi si esclude
  dalla coppia (si conta quante volte succede).
- **Tetto di rumore**: C = media di r̄ sulle coppie di blocchi **della stessa sessione** (56 coppie, giorni S3-S5).
  Ha lo stesso numero di trial per blocco delle coppie tra giorni, quindi lo stesso rumore.
- **Somiglianza normalizzata** di una coppia: Ŝ = r̄ / C, calcolata per ogni famiglia con il proprio C (per il caso,
  ogni base con il proprio C).
- **Indice di stabilità** D = media di Ŝ sulle coppie di **giorni diversi**. D = 1: tra giorni diversi la forma delle
  risposte si conserva come dentro la stessa sessione.

### Test e regole

- **A1 (principale)**: D_FA − D_canali. IC 95% con bootstrap sui 10 giorni (2000 ricampionamenti, seme 0): coppie di
  giorni diversi pesate m_a · m_b, coppie della stessa sessione pesate m_a; C e D ricalcolati a ogni ricampionamento
  (i ricampionamenti senza coppie della stessa sessione si scartano e si contano). **Passa** se l'IC sta tutto sopra 0.
- **A2 (principale)**: D_FA contro le 1000 basi uniformi; p = (1 + #{D_caso ≥ D_FA}) / 1001. **Passa** se p < 0,05.
- **A3 (secondario)**: Mantel (Spearman tra Ŝ e |Δ giorni|, permutando le date dei giorni, 10 000 permutazioni) per
  canali e FA; differenza delle pendenze FA − canali con lo stesso bootstrap sui giorni.
- **Sensibilità (non decidono)**: K = 5; caso con la forma della covarianza; r̄ e C non normalizzati.

### Frasi

- A1 e A2 passano: **"La forma delle risposte nel sottospazio FA si conserva tra i giorni più di quella dei singoli
  canali, e più di quella di direzioni casuali della stessa dimensione."**
- A1 passa, A2 no: **"Le direzioni di popolazione sono più stabili dei singoli canali, ma non più di direzioni casuali:
  il vantaggio viene dal mediare su molti canali, non da quel sottospazio."**
- A1 non passa: **"Con questa misura il sottospazio FA non risulta più stabile dei singoli canali."**

## Parte B — stabilità della decodifica (run già nel registro, nessun calcolo nuovo)

- Registro `results/h1_runs.csv`, esperimento `crosssession`, le 14 held-out, R² su tutta la sessione (fold `concat`),
  condizioni `zero_shot` e `recenter`.
- Metodi: PCA (d 25), FA (d 15), LFADS (d 25, media dei 3 semi) contro `ridge_channels`.
- Per sessione: Δ = R²(metodo) − R²(ridge_channels). Pendenza di Δ contro i giorni dalle held-in (6-20) con IC 95%
  bootstrap sui 7 giorni (2000 ricampionamenti, seme 0) e Spearman con p per permutazione (10 000).
- Holm sulle 6 prove (3 metodi × 2 condizioni).
- **Frase** solo se per un metodo la pendenza in `recenter` è positiva con p di Holm < 0,05: **"Dopo la ricentratura il
  decoder su <metodo> peggiora coi giorni più lentamente di quello sui canali."** Altrimenti: **"Non c'è differenza
  rilevabile nella velocità con cui i due decoder peggiorano."** Con n = 14 la potenza è bassa: lo si dichiara.

## Parte C — latenti allineate con CCA (descrittiva, non decide)

- Profili FA (15 direzioni) dei due blocchi; CCA stimata sulla metà delle fasi (posizioni pari dell'elenco) e
  valutata sull'altra metà, poi a parti scambiate; media delle 15 correlazioni canoniche sulle fasi di test.
- Stessa normalizzazione (tetto sulle coppie della stessa sessione). Serve solo a vedere quanto si guadagna lasciando
  ruotare il sottospazio tra i giorni.

## Registro e uscite

- Esperimento `canali_sottospazio` in `h1_runs.csv` (via `tesi_h1/results.py`): D, C e r̄ per famiglia; i risultati di B
  come metriche riassuntive.
- Codice in `src/tesi_h1/canali_sottospazio.py`, script `scripts/cs_stability.py`, test
  `tests/test_canali_sottospazio.py` (da far passare prima dei calcoli). Uscite in
  `~/tesi_h1_work/results/canali_sottospazio/` (report.md, tabelle, figura), copiate nel repo.
- Nessuna modifica delle regole dopo i calcoli; se servisse, va scritta qui come modifica **a posteriori** e dichiarata
  in ogni uscita.

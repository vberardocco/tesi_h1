# Manifold in FALCON H1 — confronto con la letteratura

Nov 3, 2026 · @Gianluca

## Istruzioni per l'agente (leggere per primo)

Questo documento è il prompt per l'agente Claude Code che lavora nel repo della tesi di Valerio. Le scadenze sono due: chiudere entro giovedì 5/11 le analisi che rispondono al relatore, e preparare entro lunedì 9/11 la presentazione di 12-15 minuti di martedì 10/11.

**Come usare il documento**

- **"Piano di lavoro a step"** è la parte operativa: cosa fare e in che ordine.
- **"Presentazione"** descrive le slide da costruire alla fine.
- Le sezioni da "Risposta breve" a "Punti deboli" sono il materiale di riferimento: numeri della letteratura e citazioni testuali già verificate sui PDF. Non rifare la ricerca bibliografica e non citare a memoria: usa solo le citazioni scritte qui, con la pagina indicata.

**Regole**

1. **Autonomia e punti di controllo.** Dentro ogni step lavora da solo. Fermati solo dove c'è scritto **STOP: attendi OK**. Lì scrivi un riepilogo breve: cosa hai fatto, i numeri, il verdetto secondo le regole di decisione, i file prodotti. Poi aspetta.
2. **Repo e branch.** Il codice nuovo si scrive e si committa in `~/tesi_h1_git` sul branch `soglia`, creato allo Step 0. Mai commit su `main`, mai spostare il tag `esperimenti-2026-11-02`, niente push. Il motivo: `results.py` confronta ogni file in esecuzione con l'HEAD di `~/tesi_h1_git`, quindi da un clone separato ogni run risulterebbe "-dirty". I run si lanciano come script `.py` committati, con `PYTHONPATH=~/tesi_h1_git/src`: i notebook risultano sempre "-dirty". I risultati vanno in `~/tesi_h1_work/results/soglia/`. I pickle delle repliche si leggono da `~/tesi_h1_work/rep/` con il percorso assoluto.
3. **Regole di decisione fisse.** Sono state scritte allo Step 0 e committate in `~/tesi_h1_git/docs/soglia/regole_decisione.md` (commit 7cde125, 3/11). È l'unica versione valida e non si cambia dopo aver visto i risultati. Se una regola si rivela inapplicabile, fermati e chiedi.
4. **Tracciabilità.** Ogni numero che finisce in una tabella o in una slide deve venire da un file in `results/` ed essere registrato in `results/h1_runs.csv`, come gli altri run. Semi fissi (0, 1, 2, …). `results/` vuol dire sempre `~/tesi_h1_work/results/` (è `results.RESULTS`); il registro è `~/tesi_h1_work/results/h1_runs.csv`.
5. **Test prima dei dati veri.** Ogni funzione nuova ha un test su dati sintetici con il risultato atteso indicato nello step. Lancia `pytest tests/test_soglia.py` prima di toccare i dati veri. Se un test fallisce, non andare avanti.
6. **Quali numeri.** In tesi e nelle slide vanno i valori con i bin di FALCON (replica in `rep/19250108T110520`), non la colonna "originale". I risultati che esistono solo con i bin legacy (varianti di LFADS del §14 del notebook 04) si etichettano "bin legacy".
7. **Sessioni e canali.** S1 = 19250108T110520 (riferimento), S2 = 19250113T120811, S5 = 19250120T115044. Canali attivi ≥ 0,5 Hz, come nel notebook 02.
8. **Tempi di calcolo.** Il Mac ha 8 GB. Se un'analisi supera \~30 minuti, riduci le estrazioni casuali (mai sotto 10) e annotalo. Eccezione: per 1c e 1d insieme il limite è di circa 2 ore.
9. **Parole.** Distingui sempre la "struttura condivisa a bassa dimensionalità" (senso debole) dal "manifold in senso forte" (non lineare, dimensione intrinseca piccola). Non scrivere che il manifold "è piccolo" senza un confronto alla pari con la letteratura.

10) **Ambiente.** Prima di ogni comando: `source /opt/miniconda3/etc/profile.d/conda.sh && conda activate tesi-manifolds`. Git è quello installato via conda in questo ambiente (3/11). Gli strumenti da riga di comando di Apple non sono installati, per scelta. Un piccolo script in \~/bin/git, che è nel PATH di bash e zsh, rimanda a quel git, quindi git funziona anche fuori dall'ambiente; Python e le librerie invece richiedono l'ambiente attivo.

## Risposta breve

**I confronti con le soglie si decidono allo Step 1. I numeri su questi confronti scritti prima del 3/11 in questo documento sono provvisori e superati: non usarli in tabelle o slide.**

Su H1 il manifold c'è nel senso debole: struttura condivisa sopra il caso e riproducibile tra giorni. Sui metodi, sei risultati su sette hanno un precedente che li conferma, e uno di questi viene dallo stesso H1 (FALCON).

| Domanda del relatore | Risposta oggi | Cosa la rende certa per martedì |
| --- | --- | --- |
| Il manifold esiste? | Sì nel senso debole: 42 angoli su 42 sotto il nullo di Elsayed 2016; FA K\* = 15 per cross-validation; PR delle medie \~20 su 160 canali. Nel senso forte solo in parte: rispetto a un gemello lineare-gaussiano c'è struttura in più (Isomap +3,6 punti contro −9,6 sui gemelli), ma nessuna dimensione intrinseca netta. TwoNN dà da 7,5 a 68, e lo stesso sul gemello | Parallel Analysis con circular shift (Altan 2021) |
| Supera un valore di letteratura? | Da decidere allo Step 1, con le regole R1-R3 e accanto al nullo: [Oby 2019](https://homes.cs.washington.edu/~mgolub/publications/ObyPNAS2019_supp.pdf) e Degenhart 2020, 95% condivisa; [Silvernagel 2026](https://www.biorxiv.org/content/10.64898/2026.01.26.701668.full.pdf), 80% totale; [Gallego 2018](https://www.biorxiv.org/content/10.1101/176081.full.pdf), 12 PC e 60% | Gli stessi tre confronti con il numero di canali e il preprocessing della fonte, più la curva di saturazione |
| Un metodo è meglio di un altro, come in letteratura? | Confermati: GPFA > metodi statici (Yu 2009); GPFA ≈ smoothing (NLB'21); ricentratura come passo principale (Jarosiewicz 2015); latenti più stabili dei canali (Gallego 2020); FA allineata debole (Karpowicz 2025); allineamento non supervisionato sotto il decoder statico proprio su H1 (FALCON 2024). In tendenza: LFADS migliora con i dati e con 28 trial pareggia la GPFA sulla fase e la supera sui canali nascosti (Pandarinath 2018, NLB'21) | Niente di nuovo. Il test orologio + neuroni chiude l'obiezione sulle fasi |

Gallego 2018 è l'unico articolo trovato con una frase del tipo che vuole il relatore: "We chose m = 12, to account for at least 60% of the total neural variance across all tasks and monkeys" (Methods, p. 9). È su un dataset simile (area della mano di M1, reach-to-grasp). Conviene usarlo come riferimento principale, rifacendo il calcolo su 66 canali. Accanto va la frase di Cunningham & Yu 2014: la soglia è "often arbitrary" ed è "safer to make relative, rather than absolute, statements about dimensionality".

## Come tradurre la richiesta del relatore

Nessun articolo verificato usa "k dimensioni spiegano almeno l'X%" come prova che il manifold esiste. Le soglie di varianza servono a contare le dimensioni di un manifold che si assume già. La richiesta va quindi divisa in tre domande, ognuna con un criterio diverso.

| Domanda | Criterio | Fonte | Tipo |
| --- | --- | --- | --- |
| 1. C'è struttura condivisa a bassa dimensionalità, oltre il caso? (senso debole) | Parallel Analysis: autovalori sopra il 95° percentile di un nullo a canali indipendenti. Angoli principali e indice di allineamento contro il nullo di Elsayed | [Altan et al. 2021](https://www.biorxiv.org/content/10.1101/2020.12.17.423196.full.pdf); [Elsayed et al. 2016](https://churchland.zuckermaninstitute.columbia.edu/sites/churchland.zuckermaninstitute.columbia.edu/files/content/2016%20OrthogPlanMove.pdf) | Test con modello nullo |
| 2. Quante dimensioni, rispetto ad altri dataset motori? | 95% della varianza condivisa (FA); 80% della varianza totale (PCA) | [Oby et al. 2019](https://homes.cs.washington.edu/~mgolub/publications/ObyPNAS2019_supp.pdf); [Silvernagel et al. 2026](https://www.biorxiv.org/content/10.64898/2026.01.26.701668.full.pdf); [Jazayeri & Ostojic 2021](https://arxiv.org/pdf/2107.04084) | Convenzione |
| 3. È un manifold in senso forte (non lineare, dimensione intrinseca piccola e netta)? | TwoNN o MLE sui dati ripuliti dal rumore, confrontati con la dimensione lineare | [Altan et al. 2021](https://www.biorxiv.org/content/10.1101/2020.12.17.423196.full.pdf) | Stimatore, nessuna soglia |

La domanda 2 ha senso solo a parità di preprocessing e di numero di canali. Due lavori mostrano che la dimensionalità cresce con il numero di neuroni registrati ([Williamson et al. 2016](https://users.ece.cmu.edu/~byronyu/papers/WilliamsonPLCB2016.pdf); [Silvernagel et al. 2026](https://www.biorxiv.org/content/10.64898/2026.01.26.701668.full.pdf)).

### Cosa dicono le review: la frase da mostrare al relatore

Due review dicono esplicitamente che la soglia sulla varianza è arbitraria e che "basso" va definito in modo relativo. È la risposta più solida alla richiesta del relatore.

- **Cunningham & Yu 2014**, Nat Neurosci, p. 1506: "The most basic approach to estimating dimensionality is to choose a cutoff value for the variance explained by the low-dimensional projection and to choose K such that the cutoff is exceeded. Given that the cutoff value is often arbitrary, cross-validation may be preferred to ask how many dimensions generalize to explaining held-out data."
- **Cunningham & Yu 2014**, p. 1506-1507: "the estimated dimensionality can be influenced by the choice of estimation method, by the number of neurons included, by the richness of the experimental setting and by the number of data points in a given data set. These considerations suggest it is safer to make relative, rather than absolute, statements about dimensionality."
- **Perich, Narain & Gallego 2025**, Nat Neurosci, Box 1: "merely applying these methods does not necessarily imply the existence of a neural manifold as a meaningful constraint on the neural population activity."
- **Perich et al. 2025**, Box 1: "this taxonomy makes no explicit assumption about the definitions of 'low' and 'high' dimensional. These notions \[…\] must be defined relative to features such as the number of recorded neurons or the dimensionality of behavior."
- **Vyas et al. 2020**, Annu Rev Neurosci, p. 252: è possibile ridurre "a hundred dimensions if measuring N = 100 neurons simultaneously" a "ten to twenty dimensions" "without much loss in neural data variance captured (e.g., 5% variance lost)". È un esempio ("e.g."), senza dataset né preprocessing: non è una soglia. Su H1 vale per la parte condivisa (14 dimensioni per il 95% su 160 canali), non per la varianza totale.

La formulazione da proporre, coerente con queste fonti: la dimensionalità è scelta per cross-validation (FA K\* = 15, GPFA d = 25) come raccomanda Cunningham & Yu. È bassa in senso relativo: 14 dimensioni condivise su 160 canali, per un comportamento a 7 gradi di libertà. Si confronta con la letteratura solo a parità di canali e preprocessing.

Le citazioni nelle sezioni seguenti vengono dai PDF aperti oggi. Prima di metterle nella tesi vanno ricontrollate parola per parola sull'originale, con il numero di pagina.

## Dimensionalità: soglie di letteratura contro H1

Con tutte le convenzioni confrontabili H1 risulta più ad alta dimensionalità della letteratura: 14 contro 5-11 e 4-8 (FA, 95%), 100 contro 31-38 (PCA, 80%), e circa 22-25% contro almeno 60% con 12 PC (Gallego 2018). Nessun confronto però è ancora a parità di canali e di preprocessing. Le analisi dello Step 1 del piano servono a dire se la differenza è reale o dipende dal metodo.

| Fonte | Dati | Preprocessing | Criterio e valore | H1, stesso criterio | Verdetto |
| --- | --- | --- | --- | --- | --- |
| [Sadtler et al. 2014](https://users.ece.cmu.edu/~byronyu/papers/SadtlerNature2014.pdf) | 2 macachi, M1, 85-91 unità threshold crossing | conteggi z-scorati, bin 45 ms, FA | dimensionalità scelta per cross-validation (likelihood): circa 10; manifold fissato a 10 | FA K\* = 15 per CV, 160-166 canali, bin 20 ms | Più alto; canali e bin diversi |
| [Oby et al. 2019](https://homes.cs.washington.edu/~mgolub/publications/ObyPNAS2019_supp.pdf) | 2 macachi, M1, \~90 unità threshold crossing | bin 45 ms, FA | 95% della varianza condivisa: media 8,4 (5-11) | 14 dimensioni per il 95% | Sopra il range; serve FA su 90 canali e bin 45 ms |
| [Silvernagel et al. 2026](https://www.biorxiv.org/content/10.64898/2026.01.26.701668.full.pdf) | 2 macachi, Utah 96 canali (+2 con 1024 canali) | smoothing gaussiano 30 ms, PCA | 80% della varianza totale: 31-37 e 36-38 componenti a 96 canali | 100-103 componenti, 160-166 canali, σ = 50 ms, z-score | Circa 3 volte più alto; z-score e numero di canali diversi |
| [Elsayed et al. 2016](https://churchland.zuckermaninstitute.columbia.edu/sites/churchland.zuckermaninstitute.columbia.edu/files/content/2016%20OrthogPlanMove.pdf) | 2 macachi, M1+PMd, 98-127 neuroni, 8 target | medie per condizione, smoothing 20 ms, epoche di 300 ms | \~70% della varianza: 2 dimensioni (preparazione), 4 (movimento) | medie per condizione: \~25 PC per il 71-73% | Non confrontabile: 8 contro 16 condizioni, 300 ms contro 16 s |
| [Churchland et al. 2012](https://web.stanford.edu/~shenoy/GroupPublications/ChurchlandEtAlNature2012.pdf) | 4 macachi, M1+PMd, 55-218 neuroni, 27-108 condizioni | medie per condizione, smoothing 20-24 ms, finestra di 200 ms | 6 PC; 2-3 piani jPCA catturano il 50-70% della varianza | primi 10 PC delle medie: 51-56%; valore a 6 PC da calcolare | Da confrontare con il valore a 6 PC |
| [Pandarinath et al. 2015](https://elifesciences.org/articles/7436) | 2 umani (SLA), Utah, 39 e 78 elettrodi, 8 target | medie per condizione, smoothing 25-30 ms | 6 PC; il primo piano jPCA cattura il 61% (T6) e il 27% (T7) | da calcolare: varianza dei primi 2 e 6 PC delle medie | È l'unico confronto umano trovato |
| [Gallego et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7007364) | 6 macachi, M1/PMd/S1, Utah 96 canali | radice quadrata, bin 30 ms, smoothing 50 ms, PCA | dimensioni fissate: M1 = 10, PMd = 15, S1 = 8 | — | Convenzione, non stima |

### Il caso più vicino alla richiesta del relatore: Gallego et al. 2018

Tra gli articoli verificati è l'unico che fissa "k dimensioni per almeno l'X% della varianza" su un dataset come H1: area della mano di M1, reach-to-grasp, threshold crossings su Utah a 96 canali. Le citazioni sono dalla versione pubblicata (Nat Commun 9: 4233) allegata da Valerio. Il preprocessing è quasi identico a quello di H1, quindi qui il confronto si può fare davvero alla pari.

- Methods, p. 9: "We chose m = 12, to account for at least 60% of the total neural variance across all tasks and monkeys (Supplementary Fig. 3)."
- Subito dopo: "the results reported here were not sensitive to the somewhat arbitrary choice of manifold dimensionality (see Supplementary Fig. 5a for results for m = 8, 15)." Gli autori stessi la chiamano una scelta convenzionale.
- Results, p. 3: "Activity confined to these 12-D manifolds accounted for 73.4 ± 6.5% of the variance for all tasks, across all datasets".
- Methods, p. 9, preprocessing: "we applied a Gaussian kernel (s.d.: 50 ms) to the binned square-root-transformed firings (bin size: 20 ms) of each unit". La matrice è "n by T, where n is the number of recorded units and T is time duration of all concatenated trials"; "We used single-trial data for all the analyses except for dPCA".
- Unità, p. 3: "65.9 ± 16.9 (mean ± s.d.; range, 45–91) units". La PCA è sui rate smussati; il testo non menziona uno z-score.
- Trial, p. 9: "from target presentation (or go signal for the ball task) until the monkey received a reward".

|  | Gallego 2018 | H1 oggi (notebook 02) | Da allineare |
| --- | --- | --- | --- |
| Bin e smoothing | 20 ms, gaussiano 50 ms | 20 ms, gaussiano 50 ms | niente |
| Trasformazione | radice quadrata, nessuno z-score | nessuna radice, z-score | radice quadrata, togliere lo z-score |
| Dati | trial singoli concatenati | tutti i bin della sessione | togliere Intertrial (opzionale) |
| Unità | 45-91 (media 66) | 160 canali attivi | 66 canali estratti a caso, 20 volte |
| Varianza dei primi 12 PC | ≥ 60% (media 73,4%) | \~22-25% (interpolato) | da ricalcolare |

Per il confronto alla pari bastano due modifiche alla pipeline del §6 del notebook 02: radice quadrata dei conteggi prima dello smoothing, e niente z-score. Poi 66 canali a caso, 20 estrazioni, varianza dei primi 12 PC. Senza z-score i canali più attivi pesano di più: nel notebook 02 i 10 più attivi fanno il 64% della PC1 senza z-score e il 21% con. La quota dei primi 12 PC salirà quindi rispetto al 22-25% di oggi; di quanto, lo dice solo il calcolo. Il verdetto "passa o non passa" va scritto su questo numero.

### Citazioni testuali

**Oby et al. 2019**, materiale supplementare, "Identifying the intrinsic manifold":

- "Here, we computed the dimensionality as the number of dimensions needed to explain 95% of the shared variance (38)."
- "the multi-day experiments had a mean dimensionality of 8.4 (range: 5-11) across both monkeys"
- "monkey N: mean = 9.6, range: 8 – 11; monkey L: mean = 7.4, range: 5 - 9"
- "it tends to underestimate the "true" dimensionality."
- "We set the dimensionality of the intrinsic manifold to be 10 for all experiments."
- Sezione "Electrophysiology and behavioral monitoring": "The number of threshold crossings were counted in non-overlapping 45-ms bins."

**Sadtler et al. 2014**, Methods:

- "During all experiments, we identified a ten-dimensional intrinsic manifold (that is, ten factors)."
- "For each candidate dimensionality, we used fourfold cross-validation."
- "We used 85–91 neural units each day."

**Williamson et al. 2016**, macaco V1:

- Didascalia della Fig. 1: d\_shared è "defined as the number of eigenvectors (modes) required to explain 95% of shared variance".
- Results: "We found that dshared increased with neuron count"; "additional trials resulted in increasing dshared and stable percent shared variance."
- Results: "This implies that we have not sampled enough neurons or trials to identify all of the modes of shared variability."

**Silvernagel et al. 2026**, bioRxiv, 10.64898/2026.01.26.701668:

- Methods: "PCA dimensionality was calculated as the fewest PCs needed to capture ≥ 80% of the total variance".
- Results: "Monkey O(U), dimensionality ranged from 31 to 37 (36 to 38); for Monkey H(P), dimensionality ranged from 186 to 218 (163 to 173)."
- Introduction: la letteratura stima "the dimensionality of primary motor cortex (M1) to be between 5 and 12 dimensions".
- La crescita è descritta come "non-saturating growth up to 1000 simultaneously recorded electrodes". Con una soglia al 60% le dimensioni per il reaching scendono a 16 e 13.

**Elsayed et al. 2016**, Methods: "We chose the dimensionality of Qprep to match the number of prep-PCs that capture ≈70% of variance". Nel PDF estratto il simbolo appare come "B70%": va controllato sull'originale.

**Churchland et al. 2012**:

- Methods: "k = 6 for all analyses in the main text, which is conservative given the true dimensionality of the data."
- Results: "Together these captured 50–70% of the total data variance." "These" sono i due o tre piani jPCA.

**Pandarinath et al. 2015**: "We restricted the data to the top 6 PCs"; "The top jPCA plane captured 61% (T6) and 27% (T7) of the variance of the high-dimensional neural data"; "(for comparison, the macaque study reported 28% for the top plane on average)".

**Jazayeri & Ostojic 2021**: "The specific criterion for the amount of explained variance differs across studies", con "a common threshold being 80% of the total variance".

**Altan et al. 2021** (versione bioRxiv):

- "The selection of a variance threshold can be rather arbitrary".
- Parallel Analysis: "The eigenvalues that exceed the 95th percentile of the null distribution are identified as significant", con il nullo ottenuto "shuffling each dimension of the data separately".
- "Multiple studies using linear methods have reported an estimated dimensionality of M1 of around 10 for simple, well-practiced behaviors."
- "It may be impractical or impossible to estimate the dimensionality of neural data when it is above \~20."
- I 96 canali e i risultati per stimatore riguardano le simulazioni. Sui dati reali c'è solo: "We focused on d = 6 as this was the dimensionality estimate of actual multi-electrode array recordings found when using the methods investigated here."

### Cosa ne segue

- Le soglie esplicite sono tre e sono tutte convenzioni: 95% della varianza condivisa, 80% di quella totale, \~70% sulle medie per condizione. Altan e Silvernagel dicono che la scelta della soglia è arbitraria o non stabile.
- Il dato più confrontabile è Silvernagel: stessa soglia dell'80%, array Utah, smoothing simile. Con H1 a 100 componenti contro 31-38, il divario va spiegato o eliminato rifacendo il calcolo come loro.
- Se si estrapola la loro legge di potenza (esponente 0,8) da 96 a 160 canali, il valore atteso sale a circa 1,5 volte, cioè 47-57. Questo calcolo è mio, non loro. Anche così, H1 resterebbe circa al doppio.
- La frase della sintesi di Valerio "Il manifold esiste ed è piccolo" va ammorbidita: con i criteri della letteratura H1 è più alto della media in M1, non più piccolo.

**Dai notebook 02 e 03**, che cambiano due cose:

- Lo smoothing non spiega il divario con Silvernagel. Con σ = 20 ms servono 112 componenti per l'80%, con 50 ms 100, sui conteggi grezzi 120 (notebook 02, §6.1). Con i loro 30 ms il valore atteso è intorno a 105-110. Le cause da verificare restano lo z-score e il numero di canali.
- Il confronto con Oby dipende da K e dallo smoothing. La cross-validation della FA è piatta tra 10 e 20 fattori (§9.1). Le 14 dimensioni per il 95% sono calcolate con K = 15 sui conteggi grezzi, quindi sono vicine al tetto di 15; con σ = 20 o 50 ms diventano 18 (§9.5). Per Oby vanno usati i conteggi grezzi (bin 45 ms, come loro), riportando anche K = 10 e K = 20.
- TwoNN è già stato provato (notebook 03, §5.3) e dà da 7,5 a 68, quasi uguale sul gemello senza struttura. È quello che Altan descrive per dati rumorosi, e va citato così.

**Yu et al. 2009**, J Neurophysiol 102: 614-635, letto nella versione pubblicata allegata da Valerio. È il riferimento per la GPFA, con bin e array molto simili a H1:

- Dati, p. 623: Utah a 96 canali in PMd e M1. Per cross-talk "We thus removed 10 of the 96 channels before any of the analyses"; poi "784 (910) trials" e "18 (18) single units and 43 (44) multiunits". Le unità sono scelte per l'attività nel periodo di ritardo.
- Preprocessing, p. 624: "Spike counts were taken in nonoverlapping 20-ms bins, then square-rooted."
- Dimensionalità per cross-validation, p. 626: "we consider the effective dimensionality of the recorded population activity to be p\* = 10"; "Across the 14 reach targets, each considered separately, the effective dimensionality ranged from 8 to 12, with a mode of 10."
- Scale temporali della GPFA, p. 631: "one learned timescale around 525 ms, one or two around 300 ms, and the others in the range 40–180 ms". H1 ha scale da 48 a 1268 ms: stesso ordine, con una coda più lunga.
- Confronto con H1: GPFA d = 25 su 160 canali. Yu stima un target alla volta; H1 tutte le fasi insieme. Per un confronto alla pari andrebbe stimata la GPFA su una sola fase, oppure su 61 canali (opzionale).
- Degenhart 2020 (supplementare, p. 3) dà un secondo riferimento per la forma dello spettro condiviso. Nel loro modello FA a 10 dimensioni "Latent dimensions 1, 2, 3, and 4 capture 56.4%, 14.1%, 8.1% and 5.3% of the shared variance", quindi 78,6% nelle prime tre. In H1 le prime tre direzioni FA ne spiegano il 46-48%: lo spettro condiviso di H1 è più piatto.

**Altri tre riferimenti sulla dimensionalità, aggiunti dai PDF del 3/11:**

- **Degenhart et al. 2020**, Methods, p. 10. Usano 75 elettrodi in M1 e bin da 45 ms: "the number of latent dimensions needed to capture 95% of the shared variance of the neural activity during calibration trials was between four and eight for our single-day experiments". Aggiungono che questa stima è più consistente "at the expense of slightly underestimating the true dimensionality". Il manifold è comunque fissato a 10. Con Oby (5-11) è il secondo riferimento per il 95% della varianza condivisa: H1 con 14 sta sopra entrambi.
- **Abdulla et al. 2026**, bioRxiv 10.64898/2026.01.30.702162, Supplementary Table 1 (p. 33), "Summary of past estimates and models of dimensionality of motor regions": Yu 2009 "identified 10"; Churchland 2012 "modeled as 6"; Sadtler 2014 "modeled as 10"; Gallego 2018 "modeled as 8–15"; Gallego 2020 "modeled as 6–12"; Sabatini 2024 "identified 5–9 or 6–20". Nel testo (p. 9) aggiungono che "the identification of the underlying neural manifold as 6 − 12 dimensional might arise from the choice of dimensionality reduction method, rather than the intrinsic neural circuitry". È la tabella riassuntiva da citare per "\~10 in M1", con la loro distinzione tra stimato ("identified") e fissato ("modeled as").
- **Silvernagel et al. 2026**, Methods e Fig. S4 (pp. 21 e 30). La FA è su canali z-scorati e K è scelto per BIC, quindi con un criterio diverso dalla cross-validation di Valerio. Fig. S4: "Across all animals, a linear fit best models the data", cioè anche la dimensionalità della FA cresce con i canali. I valori sono solo nel grafico, non nel testo, quindi non si possono riportare numeri a 96 canali.
- **La review di Valerio** ("Neural Manifolds", maggio 2026) non fissa nessuna soglia di varianza. In §3.5 dice che i metodi lineari sovrastimano la dimensione intrinseca quando il manifold è curvo. Nel documento dei risultati però quel paragrafo è usato per spiegare il PR 106 contro \~20, che è un effetto del rumore e non della curvatura (lo dice il notebook 02, §6). Va corretto: per il rumore la fonte giusta è Cunningham & Yu 2014 o Yu 2009 ("PCA has the worst performance because it has no explicit noise model").

## Stabilità tra sessioni: letteratura contro H1

Come in letteratura, i sottospazi di H1 sono molto più vicini tra loro di quanto preveda il caso. Gli angoli assoluti però sono più grandi di quelli di Gallego 2018. Per il confronto con Gallego 2020 manca a H1 la loro metrica, cioè la correlazione CCA dei latenti.

| Fonte | Confronto | Metrica e nullo | Valore in letteratura | H1 | Verdetto |
| --- | --- | --- | --- | --- | --- |
| [Gallego et al. 2018](https://www.biorxiv.org/content/10.1101/176081.full.pdf) | tra compiti diversi, stessa sessione, manifold PCA 12D | angoli principali contro un nullo TME (Tensor Maximum Entropy), 10.000 coppie di surrogati, soglia allo 0,1° percentile (P < 0,001) | primi tre angoli 8,4 ± 2,3°, 11,3 ± 2,9°, 15,1 ± 4,6°, contro soglie del nullo di 31,0°, 38,9° e 44,6° | tra giorni (12 giorni), FA K = 15: primi tre angoli 13-15°, 16-18°, 22-27° | Stesso schema (sotto il nullo), angoli più grandi. Il confronto è tra compiti, non tra giorni |
| [Elsayed et al. 2016](https://churchland.zuckermaninstitute.columbia.edu/sites/churchland.zuckermaninstitute.columbia.edu/files/content/2016%20OrthogPlanMove.pdf) | preparazione contro movimento | nullo: sottospazi campionati dalla covarianza dei dati, 10.000 campioni | indice di allineamento "close to zero" (sottospazi quasi ortogonali) | stesso nullo: 42 angoli su 42 sotto il 5° percentile | Il nullo è lo stesso, la domanda è opposta (lui cerca ortogonalità, H1 sovrapposizione) |
| [Gallego et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7007364) | tra giorni, fino a \~750 giorni, M1 = 10 dimensioni | correlazione CCA dei latenti, allineati contro non allineati | 0,93 ± 0,03 allineati contro 0,38 ± 0,14 non allineati (scimmia CL) | non calcolata | Da calcolare (opzionale) |
| [Karpowicz et al. 2025](https://www.biorxiv.org/content/10.1101/2022.04.06.487388.full.pdf) | tra giorni, M1, Utah 96 canali | R² del decoder dopo l'allineamento | emivita: FA allineata 1,03 giorni, NoMAD 61,4 giorni (reaching center-out) | indice di allineamento FA: 0,49 a 0 giorni, 0,41 a 6-10, 0,37-0,42 fino a 39 | Metrica diversa (R² contro indice): solo un'indicazione qualitativa che anche lì la FA allineata decade in fretta |

### Citazioni testuali

**Gallego et al. 2018**, Nat Commun, p. 3: "the three leading principal angles averaged 8.4 ± 2.3°, 11.3 ± 2.9°, and 15.1 ± 4.6°, while the corresponding surrogate thresholds were 31.0 ± 7.4°, 38.9 ± 6.9°, and 44.6 ± 6.4°." Il nullo è "generated with the tensor maximum entropy method" e preserva "the covariance of the original data over time and across targets, but not across neurons". Gli ultimi due angoli non principali sono confrontabili con il surrogato ("with only the final non-leading two angles comparable to the surrogate"). Nota: nella versione bioRxiv il nullo era descritto come piani orientati a caso; vale la versione pubblicata. Per H1 si può aggiungere lo stesso nullo TME (Elsayed & Cunningham 2017) accanto a quello di Elsayed 2016: è opzionale.

**Elsayed et al. 2016**:

- "We estimated the neural covariance C from the real neural responses obtained from data at all the times of the task."
- "We developed a Monte Carlo analysis that sampled random subspaces (10,000 samples) in the neural space according to C".

**Cunningham & Yu 2014**, p. 1507, sul perché serve un nullo per gli angoli: "With increasing dimensionality, two randomly chosen vectors will become increasingly orthogonal. Thus, the assessment of orthogonality should be performed relative to the chance distribution of angles rather than an intuitive expectation from lower dimensional spaces."

**Degenhart et al. 2020**, p. 8, con un nullo simile a quello di Valerio: i manifold stimati subito dopo l'instabilità "captured on average 76 ± 2% (mean ± s.e.) of the shared variance of the baseline manifolds", mentre "randomly generated manifolds captured on average only 17 ± 1%". In H1 l'indice di allineamento FA è 0,50 nella stessa sessione e 0,37-0,42 tra giorni, contro un nullo di 0,10-0,18. Lo schema è lo stesso (molto sopra il caso), ma il livello di H1 è più basso. Le due misure non sono identiche: va detto che il confronto è qualitativo.

**Abdulla et al. 2026**, abstract: "changes in the encoding map (from neurons to latents) is the dominant source of drift in motor cortex, while the latent map (from latents to behavior) remains stable over years." È coerente con H1: il sottospazio deriva tra i giorni (Mantel ρ = −0,50), mentre riaddestrare il readout sui 2 trial (fewshot) non aggiunge niente rispetto ad align.

**Gallego et al. 2020**: "the normalized similarity of the latent dynamics after alignment with CCA was 0.93 ± 0.03", contro 0,38 ± 0,14 senza allineamento. Il preprocessing è radice quadrata dei conteggi, bin da 30 ms, smoothing gaussiano con s.d. 50 ms e PCA giorno per giorno.

### Cosa dire nella presentazione

- Passa: il sottospazio è riproducibile tra giorni oltre il caso, con due nulli della letteratura (piani casuali come Gallego 2018, covarianza dei dati come Elsayed 2016).
- Non si può dire "stabile quanto in Gallego 2020" finché non c'è la loro metrica. La CCA sui latenti PCA a 10 dimensioni, su trial allineati per fase, è fattibile perché l'ordine delle fasi è sempre lo stesso.
- Il calo dell'indice nei primi 10 giorni è in linea con l'emivita breve della FA allineata in Karpowicz 2025.

## Quale metodo descrive meglio i dati: letteratura contro H1

La letteratura ha un ordine stabile: modelli dinamici profondi > GPFA ≈ smoothing > FA e PCA sui conteggi grezzi. H1 conferma la seconda metà dell'ordine. La prima metà la conferma solo quando LFADS ha più dati. Con 28 trial pareggia la GPFA sulla fase (51,7% contro 51,1%, bin legacy) e la supera sui canali nascosti (0,0460 contro 0,0449, 3 semi su 3). Con 12 trial resta sotto. Il controller vince sui canali nascosti (0,063) seguendo un ritmo a \~18 Hz, ma peggiora la fase (41,8%).

Nota sui numeri: in tesi vanno i valori della replica con i bin di FALCON (rep/tabelle/19250108T110520.md), non la colonna "originale" del notebook 04. La tabella qui sotto li usa. Le varianti di LFADS del §14 (controller, 28 trial, VAE per bin) esistono solo con i bin legacy e sono segnate così.

| Confronto | Letteratura | H1 (rif. S1, poi S2 e S5) | Confermato? |
| --- | --- | --- | --- |
| GPFA contro metodi a due stadi (smoothing + PCA/FA) | [Yu et al. 2009](https://proceedings.neurips.cc/paper/2008/hash/ad972f10e0800b49d76fed33a21f6698-Abstract.html): J Neurophysiol, 61 unità, bin 20 ms: errore leave-neuron-out decrescente da PCA a PPCA, FA, LDS e GPFA (tutte le differenze P < 0,001); smoothing ottimo circa 40 ms | fase (bin FALCON): GPFA 49,9% contro 41,4% di 25 PC smussati e 21,2% della FA. Consistenza single-trial: 0,137 contro 0,117 e 0,039. FA smussata contro PCA smussata (σ = 50 ms): 0,120 contro 0,127, quindi FA > PCA su questa misura non si vede | Sì |
| GPFA contro smoothing nel co-smoothing | [NLB'21](https://arxiv.org/pdf/2109.04463), MC\_Maze: GPFA 0,187, smoothing 0,211; MC\_Maze-S: 0,217 e 0,191 | 0,042 contro 0,042; 0,029 contro 0,025; 0,060 contro 0,056 | Sì: differenza piccola in entrambi i casi |
| LFADS contro GPFA e smoothing | [Pandarinath et al. 2018](https://www.biorxiv.org/content/10.1101/152884.full.pdf), Maze (202 neuroni, \~2300 trial): R² 0,91 contro 0,66 (smoothing) e 0,61 (GPFA). NLB MC\_Maze: AutoLFADS 0,346 | 12 trial: LFADS 0,039 contro 0,042 (GPFA), fase 45,7% contro 49,9% (bin FALCON). Con controller 0,063 sui nascosti (ritmo a \~18 Hz) ma 41,8% sulla fase (bin legacy) | Non con 12 trial. Il vantaggio del controller non viene dal task |
| Modelli dinamici profondi con pochi dati | NLB MC\_Maze-S: AutoLFADS 0,301, NDT 0,251, GPFA 0,217 | con 28 trial (più 2 sessioni dello stesso giorno): fase 51,7% contro 51,1%, nascosti 0,0460 contro 0,0449. La curva di LFADS sale ancora, quella della GPFA è piatta (notebook 04, §14.8, bin legacy, non replicato) | Sì: LFADS guadagna con i dati, la GPFA no |
| CEBRA-Behavior contro altri metodi | [Schneider et al. 2023](https://arxiv.org/pdf/2204.00673.pdf), S1 area 2 di macaco, center-out: CEBRA-Behavior 16D R² 88% sulla traiettoria, conv-pi-VAE 82% | CEBRA-Behavior 12 punti sotto CEBRA-Time sulla fase; velocità da 4D CEBRA ≤ 5% di R² | No. Area, compito e variabili diverse |
| Metodi non lineari contro lineari per la dimensione | [Altan et al. 2021](https://www.biorxiv.org/content/10.1101/2020.12.17.423196.full.pdf): su dati simulati non lineari senza rumore i lineari sovrastimano oltre il 400%; con rumore sovrastimano tutti | Isomap +3,6 punti sulla PCA (3D), contro \~10 attesi su un gemello lineare; nessuna dimensione intrinseca netta | Non confrontabile: Altan non ha dati reali per stimatore |

### Citazioni testuali

**Yu et al. 2009**, J Neurophysiol, p. 624:

- "PCA, PPCA, and FA yielded progressively lower prediction error (Wilcoxon paired-sample test, P <0.001)".
- "PCA has the worst performance because it has no explicit noise model and is thus unable to distinguish between changes in the underlying neural state and spiking noise."
- "GPFA (dashed black) outperformed LDS and the two-stage methods (Wilcoxon paired-sample test, P <0.001)."
- "for these data, the optimal smoothing kernel width was approximately 40 ms for both PPCA and FA".
- Abstract, p. 614: nelle simulazioni "GPFA performed tens of percent better than the best two-stage method."

**Pandarinath et al. 2018**, bioRxiv:

- "average R2 of 0.91 across the dataset, vs. 0.66, 0.61, and 0.34 for smoothing, GPFA, and binning, respectively."
- "LFADS using 25 (X velocity) or 50 (Y velocity) neurons outperformed the other techniques" anche quando gli altri metodi usavano tutti i 202 neuroni.
- Per lo stitching multi-sessione: "mean increase of 0.18 in R2" rispetto ai modelli a sessione singola.

**Schneider et al. 2023** (arXiv): CEBRA-Behavior a 16 dimensioni raggiunge R² 88% e "16D conv-pi-VAE achieved" 82%, "making our approach state-of-the-art on this data". Nel Discussion: CEBRA "allows the user to remove this unwanted variance and discover robust latents that are invariant to animal ID, sessions".

### Cosa dire nella presentazione

- Confermato: modellare il tempo (GPFA) batte i metodi statici, come in Yu 2009.
- Confermato: la GPFA sta allo stesso livello dello smoothing nel co-smoothing, come in NLB'21.
- Confermato in tendenza: LFADS migliora con i dati e con 28 trial pareggia o supera la GPFA. Con 12 trial resta sotto; in letteratura i trial sono \~2300. Il vantaggio del controller sui canali nascosti viene da un ritmo a \~18 Hz non legato al task: non va presentato come prova di dinamiche migliori. Un VAE che guarda un bin alla volta fa peggio della FA (17,1% contro 25,8% sulla fase, bin legacy): la non linearità senza il tempo non aiuta, coerente con Yu 2009.
- CEBRA: il suo stesso articolo indica l'addestramento multi-sessione come modo per avere latenti invarianti alla sessione. Va detto se su H1 è stato usato.

## Decoder e cross-sessione: letteratura contro H1

I tre risultati principali di H1 sul cross-sessione hanno un precedente diretto. Il primo: la ricentratura della media dei canali è il passo che conta, come nel BrainGate umano (Jarosiewicz 2015). Il secondo: i decoder sui latenti tengono tra i giorni meglio di quelli sui canali, come in Gallego 2020. Il terzo arriva dal paper FALCON, proprio su H1: l'allineamento non supervisionato non batte il decoder statico. NoMAD + WF fa 0,13 e CycleGAN + WF 0,12, contro 0,16 del Wiener filter zero-shot. È lo stesso risultato di Valerio. Lo 0,77 di NoMAD sulla scimmia non si trasferisce a H1.

| Risultato di H1 | Letteratura | Confermato? |
| --- | --- | --- |
| La ricentratura dà il guadagno maggiore: ridge sui canali da −0,073 a 0,146, 14/14 sessioni | [Jarosiewicz et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4765319), 2 partecipanti BrainGate: le derive del baseline rate pesano più di quelle della direzione preferita, e si correggono aggiornando la media per canale | Sì, nello stesso tipo di dati (umani, Utah, threshold crossings) |
| Decoder sui latenti tra giorni, leave-one-day-out: PCA 0,199 contro 0,245 dentro la sessione (81%); GPFA 82%; LFADS 88%; FA 59%; UMAP e CEBRA \~0 | [Gallego et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7007364): i decoder sui latenti allineati arrivano quasi al livello dei decoder dello stesso giorno; quelli sui canali degradano molto | Sì per PCA, GPFA e LFADS. Lì però c'è l'allineamento CCA e qui no |
| Zero-shot della ridge sui canali: perde dal 43% al 76% dell'R² senza il proprio giorno | [FALCON](https://www.biorxiv.org/content/10.1101/2024.09.15.613126.full.pdf): il Wiener filter perde fino a 0,14 di R² da held-in a held-out su H1 (0,28 su M1) | Sì come direzione; i protocolli sono diversi |
| Allineamento della FA debole: da 0,042 a 0,050 | [Karpowicz et al. 2025](https://www.biorxiv.org/content/10.1101/2022.04.06.487388.full.pdf), reaching center-out: decoder fisso 0,022, FA allineata 0,17, ADAN 0,29, NoMAD 0,77 (R² mediano) | Sì come ordine: la FA allineata è il metodo più debole anche lì |
| Decoder di base: 0,448 su minival | FALCON: decoder di esempio 0,195 con lo stesso evaluator (dato di Valerio) | Confronto valido solo su minival, non sulla classifica |

### FALCON su H1: i baseline del paper

Tabella 1 del paper NeurIPS (pagina 9 del PDF), R² held-out / held-in. OR = oracolo con dati non rilasciati, ZS = zero-shot, FSU = few-shot non supervisionato, FSS = few-shot supervisionato.

| Metodo | Classe | H1 held-out | H1 held-in | Confronto con Valerio |
| --- | --- | --- | --- | --- |
| Wiener filter | OR | 0,21 ± 0,04 | 0,24 | non confrontabile alla pari con lo 0,448 di Valerio (split diverso, 600 contro 1000 ms di storia). Il confronto valido è 0,448 contro 0,195 del decoder di esempio, su minival e con lo stesso evaluator |
| RNN | OR | 0,44 ± 0,13 | 0,51 | — |
| NDT2 Multi | OR | 0,63 ± 0,08 | 0,68 | — |
| Wiener filter | ZS | 0,16 ± 0,03 | 0,20 | ridge zero-shot sulle held-out −0,073 (storia azzerata a ogni trial: non confrontabile) |
| CycleGAN + WF | FSU | 0,12 ± 0,06 | 0,15 | align: 0,050-0,108 |
| NoMAD + WF | FSU | 0,13 ± 0,10 | 0,21 | align: 0,050-0,108 |
| NDT2 Multi | FSS | 0,52 ± 0,04 | 0,62 | fewshot: 0,108-0,150 |

Tabella 3 (pagina 38): un Wiener filter allenato solo sulla calibrazione held-out fa 0,11 ± 0,03 su H1, contro 0,21 dell'oracolo. È l'equivalente del gradino "scratch" di Valerio, che con 2 trial sta sotto zero.

**Citazioni testuali dal paper FALCON:**

- Pagina 33, sulla storia del decoder: "For M1 and H1, performance continued to rise with increased history. We capped history at 600ms to ensure reasonable use for iBCIs". Valerio trova lo stesso: la storia ottima è al bordo della griglia, 1000 ms.
- Pagina 37: "models are exploiting trial structure (distinct behavior at the start, middle, and end of trials) to reduce uncertainty about decoding at different timepoints."
- Pagina 37: "the fact that performance continues to improve with longer context for H1 remains a particularly concerning edge case that may be exploited in FALCON leaderboards."
- Pagina 38: "we established that the held-out calibration splits were insufficient to train new linear decoders on their own."
- Pagina 9: "M2 and H1, which show lower overall decoding performance, maintain that held-out scores are only a fraction of the potential performance indicated by held-in scores."

**Degenhart et al. 2020**, Nat Biomed Eng 4: 672-685. Letti l'abstract e il materiale supplementare allegato da Valerio; l'articolo principale, con i Methods, manca. È l'allineamento FA + Procrustes, in BCI online su primati non umani:

- Abstract: "The stabilizer does not require knowledge of user intent and can outperform supervised recalibration."
- Quantità di dati, supplementare p. 11: "16 trials was the minimum number of trials used for the first stabilization updates in the closed loop experiments, and 128 trials was the number of trials used for stabilization updates when the sliding buffer of our implemented stabilizer was full."
- Dati e dimensionalità, p. 11: "increasing the amount of data used for stabilization (e.g., going from 16 to 128 trials) recovers performance".
- Più giorni, p. 8: lo stabilizzatore batte il decoder fisso "for each of the 6 days tested" e il decoder ricalibrato ogni giorno "for the first 4 days".
- Varianza condivisa, p. 11: "the percent shared variance of the neural population \[…\] was equal to 32%, which was the average percent shared variance measured across the single-day baseline stabilizer models." Le misure sono su bin da 45 ms (p. 7: "the final two bins (90ms)").
- Confronto con H1: il metodo più simile di Valerio è fa\_native, cioè la FA rifatta sui 2 trial del giorno nuovo e ruotata con Procrustes. Fa 0,025 e perde contro align in 14 sessioni su 14. Degenhart usa da 16 a 128 trial per stimare la FA del giorno nuovo e scrive che con più dati la stabilizzazione migliora. Con 2 trial il risultato di H1 è coerente con questo. I trial di H1 durano circa 16 s, quindi in tempo il divario è minore di quanto dica il numero di trial; la durata dei trial di Degenhart non è nel supplementare.

### Citazioni testuali

**Jarosiewicz et al. 2015**, Sci Transl Med:

- "Nonstationarities in baseline rates were mitigated by updating our estimate of the baseline rate of each channel"
- Le derive della direzione preferita "did not have as catastrophic an effect on performance at these time scales as nonstationarities in baseline rates".
- "baseline shifts are unbounded and thus might not always be possible to accommodate".

**Gallego et al. 2020**:

- "This decoder nearly achieved the performance of a within-day decoder".
- Il decoder sui latenti allineati "clearly outperformed both decoders based directly on the recorded multiunit neural activity".
- "the performance of fixed decoders based on recorded neural activity rapidly degraded across days."

**FALCON** (Karpowicz, Ye et al. 2024): "with drops in WF performance up to 0.28 R2 (M1), 0.27 R2 (M2), and 0.14 R2 (H1)".

**Karpowicz et al. 2025** (NoMAD): R² mediano tra sessioni nel reaching center-out (12 sessioni in 38 giorni). Decoder fisso 0,022 (coppie a meno di 5 giorni), Aligned FA 0,17 con emivita 1,03 giorni, ADAN 0,29, NoMAD 0,77 con emivita 61,4 giorni.

### Cosa dire nella presentazione

- Confermato su dati umani: buona parte della deriva tra giorni è uno spostamento della media dei canali (Jarosiewicz 2015). Un meccanismo plausibile è già nel notebook 02: la soglia dei threshold crossing (−4,5 × RMS) viene ricalcolata a ogni sessione.
- Confermato: i latenti PCA, GPFA e LFADS reggono tra i giorni meglio dei canali grezzi (Gallego 2020).
- Confermato su H1 stesso: in FALCON l'allineamento non supervisionato (NoMAD, CycleGAN) resta sotto il decoder statico, e un decoder allenato solo sui dati del giorno nuovo crolla. Va citato come il precedente più diretto del risultato "align non aggiunge niente". L'unico baseline che recupera molto con pochi dati è NDT2 multi-sessione supervisionato (0,52), pre-addestrato su tutte le held-in.

## Punti deboli e come rispondere

Tre punti deboli hanno già una risposta in letteratura: GPFA ≈ smoothing, latenti FA poveri per la velocità, spettro piatto con molti canali. Gli altri due, quota condivisa del 4% e orologio, si chiudono solo con un'analisi in più.

| Punto debole | Risposta | Serve un'analisi? |
| --- | --- | --- |
| Spettro single-trial piatto: 100 PC per l'80% | La dimensionalità PCA cresce con i canali senza saturare: 31-38 a 96 canali, 163-218 a 1024 ([Silvernagel 2026](https://www.biorxiv.org/content/10.64898/2026.01.26.701668.full.pdf)). La media per condizione abbassa il PR da \~50 a \~21, quindi gran parte dello spettro è rumore privato | Sì: rifare l'80% su 96 canali, senza z-score. Lo smoothing è già escluso come causa (112 componenti con σ = 20 ms) |
| Quota di varianza condivisa per canale \~4% | Il notebook 02 (§9.5) lo mostra già: la quota mediana sale da 3,8% sui conteggi a 20 ms a 9,5% con σ = 20 ms, 16,7% con σ = 50 ms e 19,0% con σ = 100 ms. Il 4% è rumore di Poisson di bin brevi, non assenza di struttura. L'unico valore di riferimento trovato per M1 è Degenhart 2020 (supplementare, p. 11): 32% di varianza condivisa media. È però la quota di popolazione, trace(ΛΛᵀ) / trace(ΛΛᵀ + Ψ), su bin da 45 ms, non la mediana per canale | Sì: quota di popolazione sui conteggi grezzi a 45 ms, da confrontare con il 32% di Degenhart |
| L'orologio batte o pareggia i latenti sulla fase (bin FALCON): S1 50,1% contro 49,9% della GPFA, S5 63,8% contro 42,6%. Solo in S2 vince la GPFA (54,4% contro 47,2%) | Le fasi arrivano sempre nello stesso ordine, quindi il tempo dall'inizio del trial le predice per costruzione. L'orologio è un riferimento del compito, non un concorrente. Anche FALCON nota che su H1 i decoder sfruttano la struttura del trial (pagina 37). La domanda giusta è se i neuroni aggiungono informazione oltre il tempo | Sì: classificatore orologio + GPFA contro solo orologio, sugli stessi trial |
| GPFA appena sopra smoothing + GLM nel co-smoothing | In NLB'21 la GPFA sta sotto lo smoothing su MC\_Maze (0,187 contro 0,211). È un risultato atteso, non un difetto | No |
| Ridge sui 15 latenti FA: 0,100 contro 0,448 sui canali | Silvernagel 2026: gli stati neurali si separano in "a vanishingly small fraction of total variance (<10% at 1000 electrodes)". L'informazione sul comportamento può stare fuori dalle direzioni di varianza massima. Inoltre i latenti PCA (0,245) battono la FA (0,120) dentro la sessione. Abdulla 2026 (p. 1): un sottospazio supervisionato a 2 dimensioni, "Despite only capturing 3-7% of total variance", decodifica meglio dei metodi comuni | No: basta citarlo e mostrare il confronto PCA contro FA |

Un punto minore che un revisore potrebbe sollevare. Cunningham & Yu 2014 (p. 1506) scrivono che "neurons with low mean firing rates (for example, less than one spike per second) should typically be excluded", mentre Valerio tiene i canali da 0,5 Hz. Basta un controllo di robustezza: quanti canali cadono con la soglia a 1 Hz, e se PR e K\* cambiano.

### Due correzioni al documento di Valerio

- "Il manifold esiste ed è piccolo rispetto allo spazio dei canali": la prima metà regge nel senso debole. La seconda va riformulata, perché con i criteri della letteratura H1 è più alto della media in M1.
- Il paper FALCON riporta 172 canali per H1, i file NWB 176. Valerio lo ha già annotato nel notebook 02 e usa i 176 del file: in tesi basta una frase.

Terza correzione: nel documento dei risultati il PR 106 contro \~20 è attribuito al §3.5 della review (i metodi lineari sovrastimano la dimensione intrinseca). È rumore, non curvatura: va citato Cunningham & Yu 2014 o Yu 2009.

## Piano di lavoro a step

Stato al 3/11: Step 0 completato (commit 7cde125 sul branch soglia) e STOP 1 superato. Si parte dallo Step 1. Gli step sono otto, da 0 a 7. Dentro ogni step l'agente lavora da solo. Ci sono cinque punti di controllo (**STOP**): lì si ferma, riassume e aspetta l'OK di Valerio prima di passare allo step successivo.

### Step 0 · Preparazione e regole di decisione

1. Leggi tutto questo documento.
2. Controlla l'ambiente riproducendo due numeri di riferimento su S1 con il codice esistente. Il PR della PCA single-trial (σ = 50 ms, z-score, 160 canali) deve essere 106,1. Le dimensioni FA per il 95% della varianza condivisa (K = 15, conteggi grezzi) devono essere 14. Se uno dei due differisce, fermati e segnalalo.
3. Scrivi le regole qui sotto in `docs/soglia/regole_decisione.md` sul branch `soglia` e committale (fatto il 3/11).

| Regola | Confronto | Verdetto |
| --- | --- | --- |
| R1 | Gallego 2018: varianza dei primi 12 PC, 66 canali, pipeline di Gallego | "in linea" se la mediana delle estrazioni è ≥ 60%, altrimenti "sotto". Si riporta anche se cade in 73,4 ± 2 × 6,5% (60,4-86,4%) |
| R2 | Silvernagel 2026: componenti per l'80%, 96 canali, σ = 30 ms, senza z-score | "in linea" se la mediana cade in 31-38; "più alta" se > 38; "più bassa" se < 31 |
| R3 | Oby 2019 e Degenhart 2020: dimensioni FA per il 95% della varianza condivisa, bin 45 ms | "in linea" se la mediana cade in 5-11 (90 canali, Oby) e in 4-8 (75 canali, Degenhart) |
| R4 | Degenhart 2020: quota condivisa di popolazione | si riporta accanto al 32%, senza verdetto: la fonte non dà una dispersione |
| R5 | Esistenza nel senso debole (Parallel Analysis) | "sì" se k\_PA ≥ 1 con il nullo a circular shift in tutte e tre le sessioni e in entrambe le pipeline. k\_PA ≥ 1 è una soglia minima, quasi certa da superare: in tesi e in slide si riportano k\_PA e k\_PA/N, non il "sì" |
| R6 | Saturazione con il numero di canali | "satura" se il modello con plateau ha un AIC più basso di almeno 2 rispetto sia al modello lineare sia alla legge di potenza; altrimenti "non satura nel range osservato". Con 8 punti tra 20 e 160 canali questo è l'esito atteso (anche Silvernagel non vede saturazione fino a 1000 elettrodi): è un risultato normale, non un fallimento |
| R7 | Orologio + neuroni | i neuroni aggiungono informazione oltre il tempo se (orologio + GPFA) − (solo orologio) > 0 in 3 sessioni su 3, con p < 0,05 (permutazione) in ciascuna |

4. Prepara due domande per Valerio: (a) le regole vanno bene così? (b) le slide in PowerPoint o in Beamer?

5) **Git (3/11).** Git è installato via conda nell'ambiente `tesi-manifolds`. Dal Terminale sono stati creati il branch `soglia` in `~/tesi_h1_git`, il file `docs/soglia/regole_decisione.md` e lo script `scripts/soglia_check.py`, committati insieme (7cde125). Il controllo ha dato quel commit senza "-dirty" e senza problemi. Il punto congelato resta `e4ee5a8`, già marcato dal tag `esperimenti-2026-11-02`: `main` e il tag non si toccano. In `~/tesi_h1_git` c'è anche il link `data/raw` → `~/000954`, ignorato da git. All'inizio dello Step 1 rilancia `PYTHONPATH=$HOME/tesi_h1_git/src python scripts/soglia_check.py`: deve stampare un commit senza "-dirty". Se non è così, sistemalo prima di andare avanti.
6) **Latenti GPFA (verificato il 3/11).** Sono in `~/tesi_h1_work/rep/<sessione>/04_rep.pkl`, sotto `dicts` → `F_GP12`: una matrice 12.233 × 25 per ogni fold (0-4), più la chiave "tutti". I fattori FA sono in `F_FA12`, l'orologio in `arrays` → `clock`, fase e trial in `arrays` → `phase` e `trial`, le accuratezze in `ACC` e `ACC12`. I pickle ci sono per S1, S2 e S5; la struttura di S2 e S5 va controllata all'inizio dello Step 3. Ogni pickle pesa circa 0,9 GB: caricane uno alla volta. Non serve rifittare. Non servono link nel repo: i pickle si leggono con il percorso assoluto, e cache\_04 non serve agli Step 1-3.
7) **Numeri di controllo (verificati il 3/11).** Su S1 il PR ricalcolato è 106,1, le dimensioni condivise 14 e l'orologio 50,1%: coincidono con la replica.
8) **Decisione già presa:** la curva di saturazione dello Step 1d si fa solo su S1.

**STOP 1: attendi OK su regole e formato delle slide. Risposte di Valerio (3/11): regole approvate così come sono; slide in PowerPoint (.pptx). Lo STOP 1 è superato: l'agente parte dallo Step 1.**

**Collaudo del 3/11, dal Terminale (anticipo non registrato: non va in tabelle né in slide).**

- **Pacchetti.** `pytest` e `python-pptx` sono stati installati nell'ambiente il 3/11 (pytest 9.2.0, python-pptx 1.0.2). Se dovessero mancare, installali con `python -m pip install pytest python-pptx`.
- **Registro.** `results.RESULTS` è `/Users/valerio/tesi_h1_work/results`. La firma è `results.log_run(metrics, *, path=None, _auto=None, **keys)`.
- **Pickle.** In S1, S2 e S5 `04_rep.pkl` ha `F_GP12` (fold 0-4 e "tutti", 25 latenti), `clock`, `phase` e `trial`, con la stessa lunghezza di `X_counts`: 12.233, 11.646 e 12.078 bin.
- **Etichette di fase.** Carry, Grasp, Intertrial, Orient, Orient2, Presentation, Reach, Release, Shape, SnapTo, più un bin con etichetta vuota. In 1a togli anche quel bin. Intertrial vale 53, 92 e 45 bin; Presentation 6672, 6358 e 6364, circa il 55% della sessione. Il documento parla di 8 fasi e caso al 12,5%, ma qui ci sono 9 etichette oltre a Intertrial: allo Step 3 usa le stesse classi della replica e controlla come sono trattate. Se non torna, fermati e chiedi.
- **Durata dei trial.** Mediana 15,6, 15,0 e 15,7 s (da 13,2 a 19,3 s): per il nullo usa la mediana di ogni sessione.
- **R1 senza Intertrial.** 51,4, 52,0 e 54,4%: cambia di 0,1 punti al massimo rispetto a tutti i bin.
- **Tempi.** Una FA con 90 canali e K = 14 richiede 1,7 s, quindi le circa 3.140 FA di 1c e 1d stanno intorno ai 90 minuti (stima su dati smussati). I 2.400 surrogati dello Step 2 richiedono circa 1 minuto. Fai prima 1a, 1b, 1e e lo Step 2, poi 1c e 1d, infine 1f e 1g.

### Step 1 · Confronti di dimensionalità alla pari (autonomo)

Tutto in `src/tesi_h1/soglia.py`, con funzioni piccole e testate. Per ogni sessione (S1, S2, S5) servono estrazioni casuali di canali tra quelli attivi (20 estrazioni, semi 0-19), e si riportano mediana e \[min, max\].

**Prima cosa dello Step 1: il run registrato dei numeri di controllo.** Il 3/11 i due numeri sono stati ricalcolati dal Terminale con `python -`, quindi non risultano da nessun file e non hanno una riga in `h1_runs.csv`. Scrivi `scripts/soglia_controllo.py`, che ricalcola su S1 il PR (σ = 50 ms, z-score, 160 canali; atteso 106,1) e le dimensioni FA per il 95% della varianza condivisa (K = 15, conteggi grezzi, `svd_method="lapack"`; atteso 14). Per i dati usa `X_counts` da `~/tesi_h1_work/rep/19250108T110520/02_rep.pkl`. Registra i due valori con `results.log_run`, come fa `rep/dec_rep.py`. Committa lo script prima di lanciarlo: la riga nel registro deve avere un commit senza "-dirty".

- **1a · Gallego 2018.** Conteggi a 20 ms, radice quadrata, smoothing gaussiano σ = 50 ms. Tieni solo i bin dentro i trial, senza Intertrial. PCA sulla covarianza, senza z-score, su 66 canali. Calcola la varianza dei primi 12 PC. Ripeti con tutti i canali attivi, e anche con lo z-score per il confronto con il notebook 02.
- **1b · Silvernagel 2026.** Conteggi a 20 ms, smoothing gaussiano σ = 30 ms, PCA senza z-score, 96 canali: numero di componenti per l'80%. Ripeti con lo z-score.
- **1c · Oby 2019 e Degenhart 2020.** Ribinna dagli istanti degli spike a 45 ms (non dai bin da 20 ms). Usa conteggi grezzi, 90 canali per Oby e 75 per Degenhart. FA con K per cross-validation a 5 blocchi contigui (griglia 2-20, passo 2, `svd_method="lapack"`, come nel §9.1 del notebook 02). Per stare nei tempi, scegli K\* su 5 estrazioni per sessione e usalo per tutte le 20. Riporta: dimensioni per il 95% della varianza condivisa con K\*, K = 10 e K = 20; quota condivisa di popolazione trace(WWᵀ) / trace(WWᵀ + Ψ) sui conteggi non z-scorati; mediana della quota per canale.
- **1d · Curva di saturazione.** N = 20, 40, …, 160 canali, 10 estrazioni per N, solo su S1 (deciso allo Step 0). Misure: componenti per l'80% (pipeline 1b), varianza dei primi 12 PC (pipeline 1a), dimensioni FA per il 95% (pipeline 1c, K per CV su 3 estrazioni). Adatta tre modelli (lineare, potenza, esponenziale con plateau) e confronta gli AIC (regola R6).

**Nullo accanto a 1a e 1b (aggiunto il 3/11, dopo un anticipo dal Terminale).** Per ogni estrazione calcola la stessa misura sugli stessi canali dopo un circular shift indipendente per canale, con i criteri dello Step 2 e la durata mediana del trial di ogni sessione. Riporta mediana e \[min, max\] del nullo e della differenza dati − nullo, calcolata estrazione per estrazione. Le regole R1 e R2 non cambiano e il verdetto si scrive comunque; il nullo è una colonna in più e non è nelle regole committate: dillo così nel riepilogo.

**Anticipo del 3/11, non registrato: non va in tabelle né in slide.** Su tutti i bin, Intertrial compresi, con un solo surrogato per estrazione e 15,6 s per tutte le sessioni. R1: dati 51,4 / 52,1 / 54,5% (S1/S2/S5), nullo 45,2 / 46,0 / 45,2%. R2: dati 36 / 34 / 34 componenti, nullo 37 / 36 / 36. Quindi R2 cade in 31-38 anche sul nullo: quel confronto, da solo, non dimostra struttura condivisa. Le frasi di questo documento su R1 e R2 ("\~22-25%", "100 contro 31-38", "circa 3 volte più alto", "resterebbe circa al doppio") vengono da prima e non vanno riusate: nelle slide valgono i numeri dello Step 1.

**R2 e z-score: controllato il 3/11 sul PDF di Silvernagel 2026.** R2 si applica così com'è, senza z-score. Il testo non lo esclude con una frase esplicita: il §1.12 dice "Spiking data from all identified neural epochs were smoothed using a Gaussian filter with a 30 ms kernel" e "Standard PCA was performed", e il §1.16 non nomina uno z-score. Il §1.17 invece lo aggiunge solo per la FA: "Neural data were preprocessed as previously described, and all channels were standardized using a z-score transformation." Restano tre differenze da dichiarare: "30 ms kernel" non dice se 30 ms è la deviazione standard; la loro soglia è −3,5 × RMS contro −4,5 × RMS di H1 (§1.9); il loro nullo (§1.18) riguarda solo la SVCA, quindi per i loro 31-38 non c'è un confronto con un nullo.

**1e · PC per il 60% (aggiunta il 3/11, dopo aver visto R1).** Con le pipeline e le estrazioni di 1a e 1b, calcola quanti PC servono per il 60% della varianza, sui dati e sul nullo, con mediana, \[min, max\] e differenza dati − nullo per estrazione. Calcolalo anche con tutti i canali attivi, senza estrazioni, sui dati e su 20 surrogati del nullo. Il valore a 66 canali si confronta con m = 12 di Gallego 2018 e con 16 e 13 di Silvernagel 2026 (p. 7: "when adopting a 60% variance threshold \[…\] the reaching dimensionalities for Monkeys O and U drop to 16 and 13"). È un'analisi dichiarata a posteriori e non sostituisce R1: il verdetto R1 resta quello della regola. Precisa sempre che 12 è il valore che in Gallego garantisce "at least 60%" in tutti i dataset, con una media del 73,4%, quindi molti loro dataset arrivano al 60% con meno di 12 PC.

Anticipo del 3/11, non registrato e con le stesse limitazioni di sopra (dati / nullo, S1, S2, S5): pipeline di Gallego 16 / 18, 16 / 18, 15 / 18; pipeline di Silvernagel 20 / 22, 18 / 21, 18 / 22. Con tutti i canali, pipeline di Gallego: 33 / 41 su 160 canali, 33 / 42 su 166, 31 / 41 su 165.

**1f · Due gruppi di canali (esplorativa, aggiunta il 3/11, dopo aver visto i risultati).** Falla dopo 1d. Con il nullo, 1e e 1f lo Step 1 cresce di circa 30-60 minuti, per lo più per 1f (stima). Dividi i canali attivi in due gruppi: indice originale sotto 88 e da 88 in su. Per ciascun gruppo e per tutti i canali insieme, usa 66 canali, 20 estrazioni e la pipeline di 1a. Riporta la frequenza mediana, la quota di varianza dei 5 canali più variabili, e R1 su dati e nullo con la differenza dati − nullo per estrazione: senza z-score, con z-score e senza i 10 canali più variabili. Il verdetto R1 resta calcolato su tutti i canali attivi: non scegliere mai un gruppo per raggiungere la soglia. Non scrivere che i gruppi sono i due array: il taglio a 88 è un'ipotesi, e i file NWB non hanno una tabella degli elettrodi. Output: results/soglia/step1f.csv e .md.

Anticipo del 3/11, non registrato e con le stesse limitazioni di sopra (S1, S2, S5). Sotto 88: frequenza mediana 3,9 / 4,0 / 4,1 Hz; dati 66,7 / 67,8 / 66,6%; nullo 58,7 / 62,2 / 58,6%; differenza senza i 10 canali 1,3 / 1,7 / 0,8. Da 88 in su: frequenza mediana 14,7 / 15,7 / 17,1 Hz; dati 44,2 / 44,3 / 50,3%; nullo 35,7 / 35,7 / 37,8%; differenza senza i 10 canali 6,8 / 7,7 / 8,5. Quindi il gruppo che supera il 60% ha il nullo quasi alla soglia e la sua struttura sta in pochi canali. Mescolare i due gruppi non spiega la distanza da Gallego: 33+33 sta tra i due valori.

**1g · Truffatore e Frankenstein (esplorativa, aggiunta il 3/11, dopo aver visto i risultati).** Falla per ultima, dopo 1f. Non cambia nessun verdetto R1-R7 e non è nelle regole committate: dillo così nel riepilogo. Usa la pipeline di 1a, senza Intertrial e senza il bin con etichetta vuota, su S1, S2 e S5, con tutti i bin dei trial e nessun taglio a lunghezza fissa. Il nullo usa 20 surrogati per estrazione, con i criteri dello Step 2 e la durata mediana del trial di ogni sessione. Tempo stimato per tutta la 1g: pochi minuti. Se supera 30 minuti, riduci a 10 le estrazioni del Frankenstein e a 100 quelle del Truffatore (regola 8) e annotalo.

**Truffatore.** Scegli i canali guardando solo la loro varianza, mai le correlazioni. Gruppo A: i 12 canali più variabili più i 54 meno variabili. Gruppo B: i 66 canali contigui, in ordine di varianza, con il rapporto tra massimo e minimo più piccolo. Per ciascuno riporta la quota di varianza dei 12 canali più variabili del gruppo, R1 sui dati e R1 sul nullo a circular shift di 1a. Poi, su 200 estrazioni casuali di 66 canali, riporta l'r² tra quella quota e R1. Non presentare mai il gruppo A o B come valore di H1: servono solo a mostrare quanto R1 dipende dalle differenze di varianza.

**Frankenstein.** Dividi ogni trial in segmenti contigui della stessa fase e scarta il primo segmento se è Release. La chiave di un segmento è il nome della fase, più il numero di occorrenza nel trial. Per Presentation il nome è seguito dalla prima fase successiva diversa da Presentation, oppure da "fine". Con 66 canali e 20 estrazioni confronta:

- **Dati veri:** i canali come sono stati registrati.
- **Fasi da trial diversi:** per ogni canale e segmento, prendi il segmento con la stessa chiave da un altro trial estratto a caso, ricampionato alla stessa durata. Se la chiave manca in tutti gli altri trial, usa un segmento con lo stesso nome di fase; se manca anche quello, tieni il segmento del trial stesso. Riporta quante volte succede ciascun caso.
- **Frankenstein:** 66 indici distinti estratti tra i canali attivi in tutte e tre le sessioni, 22 assegnati a caso a ciascuna sessione, così nessun elettrodo compare due volte. La struttura è quella dei trial di S1. Per ogni canale, compresi quelli assegnati a S1, e per ogni segmento di S1, prendi da un trial a caso della sessione assegnata il segmento con la stessa chiave e ricampionalo alla durata del segmento di S1. Se la chiave manca, usa un segmento con lo stesso nome di fase; se manca anche quello, riempi con la media del canale in quella sessione. Riporta quante volte succede ciascun caso. Alla fine sottrai la media di ogni canale.
- **Nullo:** circular shift di 1a sui dati veri (per il Frankenstein, sulla matrice Frankenstein).

Riporta R1 con e senza z-score: mediana, \[min, max\] e differenze per estrazione rispetto al nullo. Riporta anche (fasi da trial diversi − nullo) / (dati − nullo). Precisa che questa quota non è lineare: nel collaudo uno scenario a metà tra compito e struttura interna dà circa il 30%. Non contare le dimensioni sopra il nullo nelle versioni mescolate: canali che pescano lo stesso trial conservano una piccola correlazione, e nel collaudo il conteggio risulta gonfiato.

**Controllo.** Per ogni canale, stima la covarianza tra la media dei trial pari e quella dei trial dispari, divisa per la varianza del singolo trial. Riporta la mediana tra canali, con l'allineamento fase per fase e con quello dal solo inizio del trial. L'allineamento dal solo inizio del trial non va usato per il Frankenstein: nel collaudo fa sparire il compito e produce un falso risultato.

**Parole.** Scrivi "la parte che richiede la registrazione simultanea", non "attività interna" o "dinamica intrinseca". Mescolando i trial si perde anche il segnale specifico di ogni condizione, e la deriva lenta comune e il rumore comune tra canali restano possibili. Output: `results/soglia/step1g.csv` e `.md`.

Anticipo del 3/11, non registrato: non va in tabelle né in slide (S1, S2, S5, un nullo da 20 surrogati). Truffatore, calcolato sui primi 662 bin di ogni trial (13,24 s, il trial più corto), per avere trial di uguale lunghezza. La specifica usa invece tutti i bin, quindi i numeri possono cambiare un po': vale il run registrato. Gruppo A: nullo 79,2 / 82,0 / 81,4%, dati 79,4 / 82,4 / 81,8%. Gruppo B: nullo 29,3 / 29,4 / 30,5%, dati 39,2 / 40,0 / 45,7%. r² 0,87 / 0,84 / 0,65. Frankenstein, R1 senza z-score: dati 51,4 / 52,0 / 54,4%; fasi da trial diversi 47,2 / 48,1 / 47,1%; nullo 45,2 / 45,9 / 45,1%; Frankenstein 46,6%, con il suo nullo a 44,6%. Con z-score: dati 31,2 / 31,9 / 33,3%; fasi da trial diversi 26,8 / 28,1 / 27,5%; nullo 24,5 / 24,5 / 24,9%; Frankenstein 27,6%, con il suo nullo a 24,4%. Quota: 33 / 37 / 22% senza z-score e 35 / 49 / 31% con z-score. Controllo: 2,4 / 4,0 / 2,5% fase per fase, 1,3 / 1,3 / 1,0% dal solo inizio del trial.

**Test in `tests/test_soglia.py`, da far passare prima dei dati veri:**

| Test | Dati sintetici | Risultato atteso |
| --- | --- | --- |
| T1 | rumore gaussiano bianco, N = 66, T = 12.000, z-score | varianza dei primi 12 PC tra 18% e 22% (12/66 = 18,2%, un po' di più per Marchenko-Pastur) |
| T2 | 5 fattori latenti lisci + rumore privato, N = 90, T = 6000, quota condivisa 30% | K\* per CV = 5 (accettato 4-6); dimensioni per il 95% = 4 o 5; quota condivisa di popolazione 0,30 ± 0,03 |
| T3 | 10 latenti con la stessa varianza che spiegano il 90% + rumore, N = 96 | componenti per l'80% ≤ 10 |
| T4 | spike casuali in 60 s | il ribinning a 45 ms conserva il numero totale di spike |
| T9 | conteggi di Poisson indipendenti con frequenze diverse tra i canali, senza latenti, N = 160, T = 12.000 | pipeline 1a e 1b: la mediana delle differenze dati − nullo è circa 0 (entro 1 punto percentuale in 1a, entro 1 componente in 1b) |
| T10 | 3 sessioni sintetiche da 15 trial ciascuna, con la stessa sequenza di fasi, gli stessi pesi dei canali e le stesse frequenze di base; cambiano solo durate e rumore (semi diversi). Conteggi di Poisson con 4 latenti che dipendono solo dalla fase e dal tempo dentro la fase; durate di fase variabili di ±40-50%, due varianti della sequenza | 1g: quota ≥ 90%; il controllo fase per fase è molto più alto di quello dal solo inizio del trial; Frankenstein entro 3 punti dai dati veri |
| T11 | come T10 (3 sessioni), ma con 4 latenti lisci indipendenti dal compito e diversi in ogni sessione | 1g: quota ≤ 10%; Frankenstein entro 1 punto dal suo nullo (senza z-score) |
| T12 | conteggi di Poisson indipendenti con frequenze diverse tra i canali, senza latenti | 1g, gruppo A: R1 sui dati entro 1 punto dal nullo e molto sopra la mediana delle estrazioni casuali |

Output: `results/soglia/step1_confronti.csv` e `.md`, con una tabella fonte · valore della fonte · H1 S1/S2/S5 mediana \[min-max\] · nullo e differenza dati − nullo (solo 1a e 1b) · verdetto R1-R4. Più la figura `results/soglia/step1_saturazione.png`.

Le analisi esplorative hanno file propri: `results/soglia/step1f.csv` e `.md`, `results/soglia/step1g.csv` e `.md`.

### Step 2 · Parallel Analysis (autonomo)

- Due pipeline sui dati single-trial: (a) quella del notebook 02 (20 ms, σ = 50 ms, z-score, tutti i canali attivi); (b) quella di Gallego (radice quadrata, σ = 50 ms, senza z-score).
- Nullo principale: circular shift indipendente per canale su tutta la sessione, 200 surrogati. Conserva l'autocorrelazione di ogni canale e distrugge solo le correlazioni tra canali. Attenzione: i trial di H1 sono stereotipati e durano circa 16 s. Se lo spostamento di un canale cade vicino a un multiplo della durata del trial, la struttura del task resta allineata tra i canali e il nullo diventa troppo forte. Estrai quindi lo spostamento di ogni canale in modo uniforme tra 2 s e T − 2 s, escludendo una finestra di ±2 s attorno a ogni multiplo della durata mediana del trial (15,6 s in S1; calcolala per ogni sessione). Riporta la durata usata e la frazione di spostamenti esclusi.
- k\_PA = numero di autovalori dei dati sopra il 95° percentile dell'autovalore dello stesso rango nei surrogati (definizione di Altan 2021).
- Ripeti con lo shuffle per canale di Altan, e mostra la differenza.

| Test | Dati sintetici | Risultato atteso |
| --- | --- | --- |
| T5 | rumore indipendente smussato con σ = 50 ms, N = 160 | con circular shift k\_PA = 0 in almeno 19 run su 20; con lo shuffle k\_PA > 0, che dimostra perché lo shuffle non va bene su dati smussati |
| T6 | 5 latenti + rumore come T2 | k\_PA = 5 |

Output: `results/soglia/step2_pa.csv` e `.md`: k\_PA e k\_PA/N per sessione, pipeline e nullo; verdetto R5.

**STOP 2: riepiloga gli Step 1 e 2 (tabelle, verdetti R1-R6, figura) e attendi OK.** Il verdetto decide il messaggio delle slide 6 e 7. Elenca 1e, 1f e 1g come analisi a posteriori, separate dai verdetti.

### Step 3 · Orologio + neuroni (autonomo)

- Usa gli stessi trial, gli stessi fold e lo stesso classificatore del riconoscimento delle fasi nella replica con i bin di FALCON (`rep/19250108T110520`). Ingressi: (a) solo l'orologio; (b) 25 latenti GPFA; (c) orologio + 25 latenti GPFA. Metrica: accuratezza bilanciata; il caso è 1 / numero di classi usate dalla replica (12,5% solo se sono 8).
- Nullo per (c) − (a): nei trial di test permuta i latenti GPFA tra trial interi, tenendo l'orologio, 200 volte.
- Facoltativo: accuratezza di (b) dentro i decili del tempo dall'inizio del trial.

| Test | Dati sintetici | Risultato atteso |
| --- | --- | --- |
| T7 | etichette determinate solo dal tempo | (c) − (a) ≈ 0, p > 0,05 |
| T8 | etichette con informazione in più nei latenti | (c) > (a), p < 0,05 |

Output: `results/soglia/step3_orologio.csv` e `.md`; verdetto R7.

### Step 4 · Controlli di robustezza (autonomo)

- **4a · Soglia a 1 Hz.** Cunningham & Yu 2014 suggeriscono di escludere i neuroni sotto circa 1 spike/s. Conta quanti canali si perdono e ricalcola su S1 il PR (pipeline del notebook 02), K\* e le dimensioni FA per il 95%. Riporta le differenze rispetto alla soglia a 0,5 Hz.
- **4b · Medie per condizione.** Varianza dei primi 2 e 6 PC (§8 del notebook 02), per il confronto con Churchland 2012 (6 PC) e Pandarinath 2015 (61% e 27% per il primo piano jPCA).

**STOP 3: riepiloga gli Step 3 e 4, poi proponi quali analisi opzionali dello Step 5 fare con il tempo rimasto. Attendi OK.**

### Step 5 · Analisi opzionali (solo quelle approvate, una alla volta)

- **5a · CCA alla Gallego 2020.** PCA a 10 dimensioni per sessione (radice quadrata, bin 30 ms, smoothing 50 ms), finestre di 1 s dall'inizio di ogni fase come nel §8 del notebook 02, CCA tra coppie di sessioni. Riporta le correlazioni canoniche medie, allineate e non allineate. Si confrontano con 0,93 e 0,38, ricordando che Gallego le normalizza sul valore dentro lo stesso giorno.
- **5b · Nullo TME per gli angoli**, come in Gallego 2018. Solo se esiste un'implementazione Python verificabile; altrimenti salta.
- **5c · Gemello IAAFT** per il test di Isomap del notebook 03: separa la curvatura dalla non gaussianità.
- **5d · GPFA su 61 canali o su una sola fase**, per il confronto con Yu 2009 (p\* = 10, range 8-12).

### Step 6 · Tabelle nuove nel documento dei risultati

Le altre correzioni (numeri "bin FALCON", rumore invece di curvatura, la frase sul manifold "piccolo") Valerio le ha già applicate: non rifarle. Resta solo da aggiungere al documento dei risultati le tabelle degli Step 1-4.

Scrivi tutto prima come diff in `results/soglia/diff_documento.md`.

**STOP 4: mostra il diff e attendi OK prima di applicarlo.**

### Step 7 · Figure e slide (autonomo)

1. Prepara le figure elencate nella sezione "Presentazione": quelle nuove dagli Step 1-3, le altre da `figures/` e `results/`. Stile uniforme, testo leggibile da lontano.
2. Costruisci le slide in PowerPoint (.pptx), come deciso allo Step 0, con le note del relatore: numeri e citazioni di ogni slide.
3. Controlla la durata: stima il parlato a circa 130 parole al minuto. Il totale deve stare tra 12 e 15 minuti.
4. Controllo finale: ogni numero in slide ha accanto il file di `results/` da cui viene (in un file `results/soglia/tracciabilita.md`), e ogni citazione è identica a quella di questo documento.

**STOP 5: consegna slide, note e file di tracciabilità.**

### Calendario

| Giorno | Step |
| --- | --- |
| mar 3/11, sera | Step 0, fatto dal Terminale; STOP 1 superato |
| mer 4/11 | Step 1 e 2 (STOP 2) |
| gio 5/11, mattina | Step 3 e 4 (STOP 3) |
| gio 5/11, pomeriggio | Step 5, solo le analisi approvate |
| ven 6/11 | Step 6 (STOP 4) |
| sab 7 - lun 9/11 | Step 7 (STOP 5) e prova a voce |
| mar 10/11 | Presentazione |

Se lo Step 0 slitta a mercoledì, tutto si sposta di mezza giornata: gli Step 1-3 si chiudono giovedì a pranzo, lo Step 4 (breve) va giovedì pomeriggio e lo Step 5 si salta.

## Presentazione (12-15 minuti)

La presentazione copre tutto il lavoro in 15 slide, per un totale di 15 minuti. Se la prova a voce supera i 15 minuti, unisci la slide 8 alla 7 e la 13 alla 12 (circa 13 minuti). Ogni slide ha un messaggio di una frase: il titolo della slide è quel messaggio, non un'etichetta. I numeri vanno presi dai file di `results/` (colonna "bin FALCON"); quelli scritti qui servono da controllo.

1. **Titolo** (0:15). "Neural manifolds for brain computer interface applications", Valerio Berardocco, Roma Tre, relatore, 10/11/2026.
2. **Le domande** (0:45). Messaggio: "Tre domande: il manifold c'è? Come si confronta con la letteratura? Quale metodo descrive meglio i dati e regge tra i giorni?" Uno schema con le tre domande e dove si trova la risposta nella presentazione.
3. **Il dataset FALCON H1** (1:00). Messaggio: "Un partecipante umano, un compito a 7 gradi di libertà fatto di 8 fasi". Da correggere dopo lo Step 3: il numero di fasi deve essere quello delle classi della replica (le etichette sono 8 senza Presentation, 9 con Presentation). Contenuto: 2 Utah array nell'area della mano, 176 multi-unit (il paper FALCON dice 172: nota a piè di pagina), movimento tentato open-loop, 16 condizioni, 13 sessioni held-in e 14 held-out a 6-20 giorni. Figure: `figures/01_task_phases.png` e `figures/01_neural_vs_kinematics.png`.
4. **Metodi e metriche** (1:00). Messaggio: "Sette metodi, confrontati con le stesse metriche". Uno schema a tre colonne: lineari (PCA, FA, GPFA), geometrici (Isomap, UMAP), deep (CEBRA, LFADS). Sotto, le metriche: dimensionalità, riconoscimento delle fasi, co-smoothing, R² del decoder, angoli principali.
5. **Il segnale c'è ma è distribuito** (1:00). Messaggio: "Nel singolo trial domina il rumore privato: la struttura condivisa è a bassa dimensionalità". Numeri: PR 106 single-trial; \~21 mediando 7 ripetizioni allineate, \~50 con finestre casuali; FA: 14 dimensioni per il 95% della varianza condivisa in S1, S2 e S5; quota condivisa da 3,8% a 16,7% con lo smoothing. Figure dal notebook 02 (§6.1 e §8). Fonte: Yu 2009, "PCA has the worst performance because it has no explicit noise model".
6. **Esiste un manifold? Test contro il caso** (1:30). Messaggio: "La struttura condivisa supera tutti i nulli: nel senso debole il manifold c'è". Numeri: k\_PA e k\_PA/N per sessione e pipeline (Step 2), non un sì/no; 42 angoli principali su 42 sotto il 5° percentile di tre nulli; indice di allineamento 0,50 contro 0,10-0,18; CEBRA e LFADS al caso sui gemelli senza struttura. Fonti: Cunningham & Yu 2014 sul nullo degli angoli; Perich 2025, "merely applying these methods does not necessarily imply the existence of a neural manifold".
7. **Rispetto alla letteratura** (1:30). Messaggio: da scrivere dopo lo STOP 2, in base ai verdetti R1-R3. Contenuto: una tabella a tre righe (Gallego 2018, Oby/Degenhart, Silvernagel) con valore della fonte, valore di H1 alla pari e verdetto, una riga con i PC per il 60% (Step 1e, dichiarata a posteriori) e il nullo, più la curva di saturazione. In basso due citazioni: Cunningham & Yu 2014, "the cutoff value is often arbitrary", e Gallego 2018, "the somewhat arbitrary choice of manifold dimensionality".
8. **E in senso forte?** (0:45). Messaggio: "C'è struttura non lineare, ma modesta, e nessuna dimensione intrinseca netta". Numeri: Isomap +3,6 punti contro −9,6 sui gemelli (5 su 5); TwoNN da 7,5 a 68, uguale sul gemello. Fonte: Altan 2021, "impractical or impossible to estimate the dimensionality of neural data when it is above \~20".
9. **Quale metodo riconosce le fasi** (1:15). Messaggio: "Modellare il tempo conta più della non linearità". Tabella S1/S2/S5 (bin FALCON): GPFA 49,9/54,4/42,6; LFADS 45,7/52,3/42,5; 25 PC 41,4/46,7/36,9; CEBRA 4D 40,3/44,0/34,9; FA 21,2/28,0/22,4; orologio 50,1/47,2/63,8. Sotto, il risultato dello Step 3 (orologio + neuroni). Fonte: Yu 2009, la GPFA batte i metodi a due stadi.
10. **Co-smoothing e quantità di dati** (1:00). Messaggio: "La GPFA è alla pari dello smoothing, come in NLB; LFADS ha bisogno di più trial". Numeri: bit/spike dalla replica; LFADS con 12 e con 28 trial (bin legacy); il controller segue un ritmo a 18 Hz. Fonti: NLB'21 (GPFA 0,187 contro smoothing 0,211 su MC\_Maze); Pandarinath 2018.
11. **Il decoder** (1:00). Messaggio: "Il ridge sui canali con 1000 ms di storia fa 0,448 su minival". Numeri: 0,448 su minival contro 0,195 del decoder di esempio di FALCON, con lo stesso evaluator: è l'unico confronto alla pari. Lo 0,24 del Wiener filter held-in (Tabella 1 di FALCON) va solo in nota, perché lo split di valutazione è diverso e la storia è di 600 ms invece di 1000. Con i 15 latenti FA: 0,100. Fonti: FALCON, "For M1 and H1, performance continued to rise with increased history"; Abdulla 2026, 2 dimensioni e il 3-7% della varianza bastano per decodificare.
12. **Cross-sessione** (1:30). Messaggio: "Tra i giorni conta ricentrare la media dei canali; l'allineamento con 2 trial non aggiunge niente". Tabella delle mediane su 14 sessioni (zero\_shot / recenter / align / fewshot) per ridge sui canali, PCA, LFADS, GPFA e FA. Figura da `results/crosssession/` (quella con i guadagni per gradino). Fonti: Jarosiewicz 2015 (ricentratura); FALCON su H1 (NoMAD 0,13 e CycleGAN 0,12 contro 0,16 del decoder statico); Degenhart 2020 (da 16 a 128 trial per stabilizzare).
13. **Stabilità del sottospazio** (0:45). Messaggio: "Il sottospazio deriva con i giorni ma resta sempre sopra il caso". Numeri: Mantel ρ = −0,50; indice 0,49 a 0 giorni, 0,41 a 6-10, 0,37-0,42 fino a 39. Fonti: Degenhart 2020 (76% contro 17% di un manifold casuale); Abdulla 2026 (la deriva sta nella mappa neuroni → latenti).
14. **Conclusioni** (1:00). Tre risposte, una per domanda della slide 2, con la frase di Cunningham & Yu 2014 sulle affermazioni relative.
15. **Limiti e lavoro futuro** (0:45). Un solo partecipante, open-loop; 2 trial di adattamento; non è la valutazione nascosta di FALCON; iperparametri di LFADS fissi; CEBRA multi-sessione non provato; jPCA e tangling rimandati.

**Slide di riserva**, da tenere dopo la 15 per le domande: regole di decisione (Step 0); dettagli della Parallel Analysis (Step 2); tabella completa del cross-sessione; citazioni testuali principali con pagina; Truffatore e Frankenstein (Step 1g), solo dopo OK allo STOP 2, contro l'obiezione "è solo il compito".&#32;

## Dati che mancano

Restano aperte due cose, nessuna bloccante. Tutto il resto è arrivato dai notebook, dal repo e dai PDF.

**Risolti dai notebook (3/11):**

- Bin per sessione: S1 12.233, S2 11.646, S5 12.078, 15 trial ciascuna (notebook 01).
- Medie per condizione: finestre di 1 s dall'inizio della fase, su dati smussati (σ = 50 ms) e z-scorati, matrice 800 × 160 (notebook 02, §8).
- 14 dimensioni per il 95%: S1, K = 15, conteggi grezzi; con σ = 20-50 ms diventano 18 (§9.3, §9.5).
- 172 contro 176 canali: già annotato nel notebook 02.
- Quota condivisa e smoothing, TwoNN, gemello per la curvatura, LFADS con 28 trial: già nei notebook e ora nel documento.

**Ancora aperti:**

1. **Le parole esatte del relatore** del 2/11, se sono scritte da qualche parte (mail, appunti). Servono per controllare che i criteri della sezione 2 rispondano proprio alla sua richiesta.
2. **Varianza cumulativa a k = 2 e 6 sulle medie per condizione**, per Churchland 2012 e Pandarinath 2015. Facoltativo: è una riga nel §8 del notebook 02.

**Risolti nel pomeriggio del 3/11 (repo e PDF):**

- 95% della varianza condivisa: 14 dimensioni (FA) e 21 (GPFA) in S1, S2 e S5 (rep/tabelle/confronto.md, §2).
- CEBRA nel cross-sessione: un solo modello CEBRA-Time sulle 13 held-in concatenate, senza etichette di sessione (crosssession.py). La modalità multi-sessione non è stata provata. Quindi non si può dire che "CEBRA multi-sessione non allinea le sessioni". Si può dire solo che il modello unico non ha nessun vincolo ad allinearle.
- La review citata nei notebook è quella di Valerio, "Neural Manifolds" (maggio 2026). Non contiene soglie di varianza.
- In tesi va la colonna "bin FALCON". Il documento dei risultati usa ancora i numeri "originale" in tre punti (sintesi, metodi deep, criterio di esistenza): vanno sostituiti.
- PDF: arrivati tutti. Degenhart 2020 (articolo e supplementare), Abdulla 2026, Silvernagel 2026 completo, Gallego 2018, Yu 2009, FALCON, Cunningham & Yu 2014, Vyas 2020, Perich 2025.

## Bibliografia

Tutti i testi sono stati aperti oggi. Nella colonna DOI, "verificato" vuol dire che il DOI compare nella pagina aperta. "Da verificare" vuol dire che il DOI è quello che conosco ma non l'ho visto in una pagina aperta.

| Riferimento | Fonte aperta | DOI |
| --- | --- | --- |
| Altan, Solla, Miller, Perreault 2021. PLoS Comput Biol 17(11): e1008591 | [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.12.17.423196.full.pdf) | 10.1371/journal.pcbi.1008591, verificato |
| Churchland et al. 2012. Nature 487: 51-56 | [PDF](https://web.stanford.edu/~shenoy/GroupPublications/ChurchlandEtAlNature2012.pdf) | 10.1038/nature11129, verificato |
| Elsayed et al. 2016. Nat Commun 7: 13239 | [PDF](https://churchland.zuckermaninstitute.columbia.edu/sites/churchland.zuckermaninstitute.columbia.edu/files/content/2016%20OrthogPlanMove.pdf) | 10.1038/ncomms13239, verificato |
| Gallego et al. 2018. Nat Commun 9: 4233 | [bioRxiv 176081](https://www.biorxiv.org/content/10.1101/176081.full.pdf) | 10.1038/s41467-018-06560-z, verificato (PDF; PubMed PMID 30315158) |
| Gallego et al. 2020. Nat Neurosci 23: 260-270 | [PMC7007364](https://pmc.ncbi.nlm.nih.gov/articles/PMC7007364) | 10.1038/s41593-019-0555-4, da verificare |
| Jarosiewicz et al. 2015. Sci Transl Med 7(313): 313ra179 | [PMC4765319](https://pmc.ncbi.nlm.nih.gov/articles/PMC4765319) | 10.1126/scitranslmed.aac7328, da verificare |
| Jazayeri & Ostojic 2021. Curr Opin Neurobiol 70: 113-120 | [arXiv 2107.04084](https://arxiv.org/pdf/2107.04084) | 10.1016/j.conb.2021.08.002, da verificare |
| Karpowicz, Ye et al. 2024 (FALCON). NeurIPS Datasets and Benchmarks | [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.15.613126.full.pdf); [NeurIPS](https://neurips.cc/virtual/2024/poster/97780) | 10.1101/2024.09.15.613126, verificato |
| Karpowicz et al. 2025 (NoMAD). Nat Commun 16 | [bioRxiv](https://www.biorxiv.org/content/10.1101/2022.04.06.487388.full.pdf) | 10.1038/s41467-025-59652-y, verificato |
| Oby et al. 2019. PNAS 116(30): 15210-15215 | [supplementare](https://homes.cs.washington.edu/~mgolub/publications/ObyPNAS2019_supp.pdf) | 10.1073/pnas.1820296116, da verificare |
| Pandarinath et al. 2015. eLife 4: e07436 | [eLife](https://elifesciences.org/articles/7436) | 10.7554/eLife.07436, verificato |
| Pandarinath et al. 2018. Nat Methods 15: 805-815 | [bioRxiv 152884](https://www.biorxiv.org/content/10.1101/152884.full.pdf) | 10.1038/s41592-018-0109-9, da verificare |
| Pei et al. 2021 (NLB'21). NeurIPS Datasets and Benchmarks | [arXiv 2109.04463](https://arxiv.org/pdf/2109.04463) | arXiv 2109.04463, verificato |
| Sadtler et al. 2014. Nature 512: 423-426 | [PDF](https://users.ece.cmu.edu/~byronyu/papers/SadtlerNature2014.pdf) | 10.1038/nature13665, verificato |
| Schneider, Lee, Mathis 2023 (CEBRA). Nature 617: 360-368 | [arXiv 2204.00673](https://arxiv.org/pdf/2204.00673.pdf) | 10.1038/s41586-023-06031-6, verificato |
| Silvernagel et al. 2026. bioRxiv preprint | [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.01.26.701668.full.pdf) | 10.64898/2026.01.26.701668, verificato |
| Williamson et al. 2016. PLoS Comput Biol 12(12): e1005141 | [PDF](https://users.ece.cmu.edu/~byronyu/papers/WilliamsonPLCB2016.pdf) | 10.1371/journal.pcbi.1005141, verificato |
| Yu et al. 2009. J Neurophysiol 102: 614-635 | [NeurIPS 2008](https://proceedings.neurips.cc/paper/2008/hash/ad972f10e0800b49d76fed33a21f6698-Abstract.html) | 10.1152/jn.90941.2008, verificato (PDF) |

**Aggiunti il 3/11, dai PDF di Valerio** (DOI letto nel PDF):

- Cunningham & Yu 2014. Dimensionality reduction for large-scale neural recordings. Nat Neurosci 17(11): 1500-1509. 10.1038/nn.3776
- Vyas, Golub, Sussillo & Shenoy 2020. Computation through neural population dynamics. Annu Rev Neurosci 43: 249-275. 10.1146/annurev-neuro-092619-094115
- Perich, Narain & Gallego 2025. A neural manifold view of the brain. Nat Neurosci 28(8): 1582-1597. 10.1038/s41593-025-02031-z
- Karpowicz, Ye et al. 2024 (FALCON): versione NeurIPS Datasets and Benchmarks Track. Numeri di pagina citati sopra dal PDF, copertina inclusa.

**Aggiunti nel pomeriggio del 3/11** (DOI letto nel PDF):

- Abdulla, Clarke, Jun & Nuyujukian 2026. Stability of neural manifolds at minimal dimensionality despite motor representational drift. bioRxiv, 10.64898/2026.01.30.702162 (versione del 2 febbraio 2026).
- Silvernagel et al. 2026. Non-saturating dimensionality, contextual dependence, and the limits of unsupervised decoding in motor cortex. bioRxiv, 10.64898/2026.01.26.701668: letto il PDF completo con il supplementare.
- Degenhart et al. 2020: letti articolo e supplementare.
- Berardocco 2026. Neural Manifolds (review, maggio 2026): è la review citata nei notebook.

Note sulle fonti arrivate dopo (ora tutte lette):

- Abdulla et al. 2026, "Stability of neural manifolds at minimal dimensionality despite motor representational drift" (bioRxiv 10.64898/2026.01.30.702162). Il [sito del laboratorio](https://bil.stanford.edu/pubs) lo dà come accettato in Nat Commun.
- Degenhart et al. 2020, Nat Biomed Eng 4: 672-685, 10.1038/s41551-020-0542-9 (verificato nel PDF del supplementare): letti articolo e supplementare.
- Gallego 2018 e Yu 2009 sono ora letti nella versione pubblicata (PDF di Valerio); le citazioni nel documento vengono da lì.

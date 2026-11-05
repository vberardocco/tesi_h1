# Regole di decisione (Step 0) - fissate il 3/11/2026, prima dei risultati degli Step 1-3

R1 - Gallego 2018: varianza dei primi 12 PC su 66 canali (radice quadrata, bin 20 ms, gaussiana 50 ms, trial concatenati, PCA senza z-score), 20 estrazioni per sessione. "in linea" se la mediana e' >= 60%, altrimenti "sotto". Si riporta anche se cade in 73,4 +/- 2 x 6,5% (60,4-86,4%).
R2 - Silvernagel 2026: componenti per l'80% su 96 canali (gaussiana 30 ms, senza z-score). "in linea" se la mediana cade in 31-38; "piu' alta" se > 38; "piu' bassa" se < 31.
R3 - Oby 2019 e Degenhart 2020: dimensioni FA per il 95% della varianza condivisa (bin 45 ms, conteggi grezzi, K per cross-validation). "in linea" se la mediana cade in 5-11 (90 canali) e in 4-8 (75 canali).
R4 - Degenhart 2020: quota condivisa di popolazione trace(WW^T)/trace(WW^T + Psi), riportata accanto al 32%, senza verdetto.
R5 - Parallel Analysis con circular shift (spostamento minimo 2 s, esclusi +/-2 s attorno ai multipli della durata mediana del trial): esistenza nel senso debole se k_PA >= 1 in S1, S2 e S5 con entrambe le pipeline. E' una soglia minima: in tesi e in slide si riportano k_PA e k_PA/N.
R6 - Saturazione (solo S1, N = 20-160): "satura" se il modello con plateau ha AIC piu' basso di almeno 2 rispetto a lineare e potenza; altrimenti "non satura nel range osservato" (esito atteso).
R7 - Orologio + neuroni: i neuroni aggiungono informazione oltre il tempo se (orologio + GPFA) - (solo orologio) > 0 in 3 sessioni su 3, con p < 0,05 (permutazione dei latenti tra trial) in ciascuna.

# Fase 2 (5/11)

Regole scritte e committate il 5/11/2026, prima di qualunque calcolo della fase 2. Testo di Valerio, invariato.

R8 - Sensibilita' della Parallel Analysis al preprocessing.
- Griglia, pipeline del notebook 02: sigma in {20, 50, 100} ms x z-score in {si', no}.
- Griglia, pipeline di Gallego (radice): sigma in {20, 50, 100} ms.
- Per ogni sessione: k_PA con circular shift e k_PA / N.
- Verdetto "esistenza robusta" se k_PA >= 1 in tutte le combinazioni e in tutte e 3 le sessioni.
- Il numero si riporta come intervallo min-max sulla griglia, per sessione. Non si sceglie una combinazione "migliore".
- Controllo: la combinazione sigma = 50 ms con z-score deve riprodurre 19 / 17 / 15, e Gallego con sigma = 50 ms deve riprodurre 11 / 9 / 11. Se non li riproduce, fermarsi e dirlo prima di andare avanti.

R9 - Stimatori di dimensione intrinseca (alla Altan et al. 2021).
- Stimatori: TwoNN; MLE di Levina-Bickel con k = 10 e k = 20; correlation dimension (Grassberger-Procaccia); DANCo, se disponibile in scikit-dimension (skdim) e se gira in tempi ragionevoli, altrimenti si scrive che e' stato saltato e perche'.
- Ingressi, tutti con i bin di FALCON: (a) dati smussati del singolo trial, canali attivi; (b) latenti GPFA (25 dimensioni); (c) medie per condizione (16 condizioni); (d) 5 gemelli lineari e gaussiani con la stessa covarianza di (a); (e) surrogati TME (vedi R10), per (c).
- Campionamento: n in {500, 1000, 2000, 5000, tutti i punti}, 10 estrazioni per n, seed fissati. Se un ingresso ha meno punti, si usano i valori di n possibili.
- "Stima stabile" se, da n = 1000 a tutti i punti, la mediana cambia meno del 20% e l'intervallo interquartile tra le estrazioni e' sotto il 20% della mediana.
- "Distinguibile dal gemello" se, con tutti i punti, la mediana dei dati cade fuori dall'intervallo [min, max] dei gemelli.
- Previsione dichiarata (Altan): su (a) le stime sono instabili e non distinguibili dal gemello, su (b) e (c) sono stabili. Il verdetto e' "replica Altan" se va cosi', "non replica" altrimenti, con il dettaglio di dove non torna.

R10 - Nullo TME per la struttura non lineare.
- Riferimento: Elsayed & Cunningham 2017, Nature Neuroscience, "Structure in neural population recordings: an expected byproduct of simpler phenomena?".
- Implementazione: prima un'implementazione Python affidabile; se non c'e', il metodo portato dal codice MATLAB ufficiale (github.com/gamaleldin/TME): massima entropia con le tre covarianze marginali (tempo, neuroni, condizioni) del tensore delle medie per condizione T x N x C.
- Validazione prima dell'uso: i surrogati devono riprodurre le tre covarianze marginali dei dati con un errore relativo (norma di Frobenius) sotto il 5%. Si riporta l'errore. Se la validazione fallisce, R10 e' "inapplicabile": non si usano surrogati non validati.
- Nota: per costruzione il TME conserva la covarianza tra neuroni, quindi conserva anche lo spettro PCA. Per questo NON serve a testare la dimensionalita' lineare, ma solo cio' che va oltre le covarianze marginali. Qui si usa per la struttura non lineare della slide 8.
- Statistica: vantaggio Isomap - PCA nella ricostruzione delle distanze a d = 3. E' la stessa metrica del notebook 03, calcolata sul tensore delle medie per condizione con i bin di FALCON, sia per i dati sia per 100 surrogati TME.
- p = (1 + numero di surrogati con statistica >= dati) / (100 + 1).
- Verdetto: "struttura non lineare oltre le marginali" se p < 0,05 in 3 sessioni su 3; "spiegata dalle marginali" se p >= 0,05 in 3 su 3; "misto" negli altri casi.
- Si riporta anche il vantaggio Isomap - PCA sul singolo trial con i bin di FALCON, contro i 5 gemelli gaussiani (come nel notebook 03): e' l'aggiornamento diretto dei numeri +3,6 e -9,6 della slide 8.

R7, verifica del p (nessuna regola nuova): se le permutazioni sono 99, rilancio con 999 e stessi seed; se sono di piu', si scrive il numero. Il verdetto di R7 non cambia.

## Precisazioni operative (5/11, scritte prima dei risultati)

Proposte da Claude Code nella stima dei tempi del 5/11 pomeriggio; Valerio ha dato l'ok a procedere con le scelte consigliate. Non cambiano il testo delle regole: dicono come si applicano dove il testo non basta.

P1 (R9, ingressi con meno di 1000 punti). Le medie per condizione (c) e i loro surrogati TME (e) hanno 800 punti (16 condizioni x 50 bin): per loro la stabilita' si valuta da n = 500 a tutti i punti.
P2 (R9, come si calcolano i criteri). "La mediana cambia meno del 20%": |mediana(tutti i punti) - mediana(n_min)| / mediana(n_min) < 0,20, con n_min = 1000 (500 per P1). L'intervallo interquartile deve stare sotto il 20% della mediana a ogni n tra n_min e l'ultimo n con 10 estrazioni (con tutti i punti c'e' una sola stima). "Distinguibile": il valore dei dati con tutti i punti fuori da [min, max] dei 5 gemelli con tutti i punti (per (c) lo stesso confronto con i 5 surrogati TME, riportato senza entrare nella previsione). La previsione di Altan si controlla per stimatore e sessione; "replica Altan" solo se torna in tutte le celle, altrimenti "non replica" con l'elenco delle celle che non tornano. Se DANCo e' saltato, il verdetto vale sugli altri stimatori.
P3 (R10, validazione). Il 5% si applica alle covarianze marginali attese della distribuzione di massima entropia adattata (calcolo esatto): e' il controllo che l'implementazione sia giusta. Si riportano anche, senza effetto sull'applicabilita', l'errore della media dei 100 surrogati e l'errore mediano del singolo surrogato. Motivo: in una simulazione 50 x 160 x 16 il solo rumore di campionamento da' 22-71% sul singolo surrogato e 2-7% sulla media di 100.
P4 (R10, dati e statistica). Tensore delle medie per condizione = la PSTH dello Step 4b (8 fasi di movimento x trial dispari/pari, finestre di 1 s dall'inizio della fase, gaussiana 50 ms, z-score), T = 50, C = 16. TME di tipo TNC con il tensore delle medie M.TNC, come 'surrogate-TNC' in demo.m; semi 0-99. Statistica come nel notebook 03: PCA a 25 dimensioni dei punti, Isomap con k = 10 e distanze precalcolate, varianza residua delle distanze, vantaggio = (PCA - Isomap) a d = 3, su tutti gli 800 punti.
P5 (R10, singolo trial). Pipeline del notebook 03 con i bin di FALCON: gaussiana 50 ms, z-score, PCA a 25 stimata sui bin delle fasi di movimento, un bin ogni 5, 5 gemelli a fasi casuali (semi 0-4), S1, S2, S5. Controllo: con i bin legacy in S1 deve riprodurre +3,6 e -9,6 del notebook 03.
P6 (R9, ingressi e stimatori). (a) pipeline del notebook 02 (gaussiana 50 ms, z-score), 160-166 canali, sui bin delle fasi di movimento (come TwoNN nel notebook 03); (b) F_GP12["tutti"] della replica sugli stessi bin; (d) gemelli a fasi casuali di tutta la sessione (notebook 03), semi 0-4, stessi bin; (e) i primi 5 surrogati TME di R10 (semi 0-4). skdim 0.5.0: TwoNN con il 10% scartato, MLE con fit(n_neighbors=k) e media delle stime locali (Levina-Bickel), CorrInt con k1 = 10 e k2 = 20, DANCo con k = 10. Semi delle estrazioni 0-9.
P7 (R9, tempi di DANCo). DANCo gira in processi paralleli. Se dopo le estrazioni 0-4 il tempo previsto del blocco R9 supera 2 ore, DANCo si ferma a 5 estrazioni per n e la riduzione si annota.
P8 (R8). Bin come nello Step 2: pipeline 02 su tutti i bin della sessione, pipeline di Gallego sui bin dei trial; 200 surrogati, seme 0 per ogni combinazione; k_PA = k_seq (primi autovalori consecutivi sopra soglia).

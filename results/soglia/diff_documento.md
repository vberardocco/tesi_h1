# Step 6 · Diff per il documento dei risultati

**Applicato il 4/11** dopo l'OK allo STOP 4 ("Sì, con 5a e 5d"): punti 1-4, dalla revisione 44 alla 51 del documento,
senza altre modifiche nel frattempo. Non applicati: il punto 5 (figura) e i tre ritocchi in fondo.

**Documento**: "Risultati tesi — Neural manifolds for BCI (FALCON H1)", https://claude.ai/artifact/LW13sSXHP7FDYZiyezocit,
scheda "Tab 1", letta alla revisione 44 (4/11). Prima di applicare si rilegge: se nel frattempo è cambiato, valgono le
modifiche di Valerio e il diff si adatta.

**Regola seguita** (prompt, Step 6): solo aggiunte delle tabelle degli Step 1-4; le altre correzioni (bin FALCON, rumore
invece di curvatura, la frase sul manifold "piccolo") sono già nel documento e non si toccano. Il testo esistente non
cambia, salvo le spunte del punto 1. Numeri dal registro `results/h1_runs.csv` (esperimento "soglia") e dai file
`results/soglia/step*.md`; punto decimale come nel resto del documento.

Modifiche:

1. spunta delle due voci segnaposto della sezione "Esistenza del manifold";
2. nuova sottosezione con le tabelle degli Step 1-4, subito dopo quelle voci;
3. una riga nella tabella "Fonti e punti aperti";
4. facoltativo: Step 5 (5a, 5d), in coda alla nuova sottosezione;
5. facoltativo: la figura della saturazione sotto R6.

In fondo, tre ritocchi al testo esistente che **non** sono nel diff (da decidere).

---

## 1 · Spunta delle voci segnaposto

Dove: sezione "Esistenza del manifold", lista di controllo (blocco `m1xwwe0j7t7.15654`).

```diff
- [ ] Confronti alla pari (Step 1), Parallel Analysis (Step 2), orologio + neuroni (Step 3), robustezza (Step 4)
- [ ] Riportare qui i verdetti R1-R7 dopo lo STOP 2 e lo STOP 3
+ [x] Confronti alla pari (Step 1), Parallel Analysis (Step 2), orologio + neuroni (Step 3), robustezza (Step 4)
+ [x] Riportare qui i verdetti R1-R7 dopo lo STOP 2 e lo STOP 3
```

## 2 · Nuova sottosezione dopo la lista di controllo

Dove: subito dopo il blocco `m1xwwe0j7t7.15654`, prima di "Fonti e punti aperti". Testo da inserire (markdown):

```markdown
### Confronti alla pari e verdetti R1-R7

Alla pari con la letteratura, H1 sta sotto la soglia di Gallego 2018 (R1), in linea con Silvernagel 2026 (R2) e in linea con Oby 2019 e Degenhart 2020 solo in S2 (R3). La struttura condivisa supera sempre il nullo a circular shift (R5), e orologio e latenti GPFA insieme riconoscono la fase meglio del solo orologio (R7). Regole fissate il 3/11 prima dei risultati (commit 7cde125); bin FALCON; mediana su 20 estrazioni di canali.

| Regola | Confronto alla pari | Fonte o criterio | H1: S1 / S2 / S5 | Verdetto |
| --- | --- | --- | --- | --- |
| R1 | Varianza dei primi 12 PC, 66 canali, radice, σ 50 ms, senza z-score | Gallego 2018: ≥ 60% (media 73.4%) | 51.4 / 52.0 / 54.4% (nullo 45.2 / 46.0 / 45.2%) | sotto |
| R2 | Componenti per l'80%, 96 canali, σ 30 ms, senza z-score | Silvernagel 2026: 31-38 | 35 / 35 / 33.5 (nullo 37 / 36.5 / 35.5) | in linea |
| R3 | Dimensioni FA per il 95% della varianza condivisa, bin 45 ms, K per cross-validation | Oby 2019: 5-11 (90 canali); Degenhart 2020: 4-8 (75 canali) | 90 canali: 11 / 8 / 9; 75 canali: 9 / 8 / 9 | in linea solo in S2 |
| R4 | Quota condivisa di popolazione, 75 canali, bin 45 ms | Degenhart 2020: 32% | 14.3 / 13.8 / 15.9% | nessun verdetto |
| R5 | Parallel Analysis con circular shift, tutti i canali | k_PA ≥ 1 in ogni sessione e pipeline | pipeline del notebook 02: 19 / 17 / 15 (9-12% di N); pipeline di Gallego: 11 / 9 / 11 (5-7% di N) | sì |
| R6 | Saturazione con il numero di canali, S1, N = 20-160 | plateau con AIC più basso di almeno 2 | nessuna delle tre misure satura | non satura nel range osservato |
| R7 | Fase da orologio + 25 latenti GPFA contro il solo orologio | (c) − (a) > 0 con p < 0.05 in 3 sessioni su 3 | +21.2 / +26.3 / +11.6 punti, p = 0.010 | sì |

- R1: tutte le estrazioni stanno sopra il nullo (+6.2 / +6.2 / +9.0 punti), nessuna arriva al 60%.
- R2: anche il nullo cade in 31-38, quindi questo confronto da solo non mostra struttura condivisa.
- R3: la cross-validation è piatta tra K = 8 e 12 e le dimensioni seguono K (9 con K = 10, 18 con K = 20): il verdetto dipende dalla scelta di K.
- R5: con la pipeline del notebook 02 lo shuffle per canale di Altan 2021, sui dati smussati, porta k_PA a 47-51: per questo si usa il circular shift.
- R6: per le dimensioni FA il plateau ha l'AIC più basso, ma solo di 1.8 sotto la legge di potenza.

#### Orologio + neuroni (Step 3)

Stessi punti, blocchi e classificatore della replica: 8 fasi di movimento (caso 12.5%), 10 vicini, accuratezza bilanciata. In (c) il peso dell'orologio è scelto sui soli trial di training; il nullo permuta i latenti tra trial di test.

| Sessione | (a) orologio | (b) GPFA, 25 latenti | (c) orologio + GPFA | nullo di (c) | p |
| --- | --- | --- | --- | --- | --- |
| S1 | 50.1% | 49.9% | 71.3% | 51.1% | 0.010 |
| S2 | 47.2% | 54.4% | 73.5% | 47.0% | 0.010 |
| S5 | 63.8% | 42.6% | 75.4% | 61.1% | 0.010 |

Con lo z-score di tutte le 26 colonne, invece del peso scelto per cross-validation, in S5 (c) scende sotto l'orologio (−5.5 punti): variante senza verdetto.

#### Robustezza (Step 4)

| Controllo | S1 | S2 | S5 |
| --- | --- | --- | --- |
| Soglia a 1 Hz invece di 0.5 Hz: canali / PR / K* / dimensioni FA per il 95% | 148 (−12) / 96.7 (−9.4) / 15 (=) / 14 (=) | — | — |
| Medie per condizione: primi 2 PC | 25.7% | 30.1% | 24.5% |
| Medie per condizione: primi 6 PC | 43.0% | 45.2% | 39.5% |

I primi 2 PC sono un tetto per qualunque piano jPCA: il confronto con Pandarinath 2015 (61% in T6, 27% in T7) e con Churchland 2012 (6 PC) è solo indicativo, perché condizioni e finestre sono diverse.

#### Analisi a posteriori (aggiunte dopo i primi risultati; non cambiano i verdetti)

| Analisi | H1: S1 / S2 / S5 | Riferimento |
| --- | --- | --- |
| PC per il 60%, 66 canali, pipeline di Gallego (1e) | 16 / 16 / 15 (nullo 19 / 18 / 18) | Gallego 2018: m = 12 garantisce almeno il 60% in tutti i dataset; Silvernagel 2026: 16 e 13 |
| PC per il 60%, tutti i canali attivi (1e) | 33 / 33 / 31 (nullo 41 / 42 / 41) | — |
| R1 nei canali con indice < 88 (1f) | 66.6 / 67.7 / 66.5% (nullo 58.6 / 62.2 / 58.7%); senza i 10 più variabili +2.2 / +2.3 / +4.0 punti sul nullo | il taglio a 88 è un'ipotesi, non i due array |
| R1 nei canali con indice ≥ 88 (1f) | 44.2 / 44.4 / 50.4% (nullo 35.6 / 35.8 / 37.9%); senza i 10 più variabili +7.9 / +9.0 / +10.6 punti | — |
| r² tra la quota dei 12 canali più variabili e R1, 200 estrazioni (1g) | 0.84 / 0.84 / 0.66 | — |
| Struttura sopra il nullo che resta mescolando i trial, senza z-score (1g) | 24 / 35 / 23% | quota non lineare |
| Frankenstein (22 canali per sessione, trial di S1), R1 contro il suo nullo (1g) | 46.9% contro 45.1% | — |

La quota della 1g non è lineare: nel collaudo uno scenario a metà tra compito e struttura interna dà circa il 30%. Mescolando i trial si perde la parte che richiede la registrazione simultanea, ma anche il segnale specifico di ogni condizione; la deriva lenta comune resta possibile.
```

## 3 · Una riga nella tabella "Fonti e punti aperti"

Dove: tabella `m1xwwe0j7t7.16019`, dopo la riga di `results/table_timing.md`.

```diff
  | `results/table_timing.md` | Tempi di calcolo |
+ | `results/soglia/` | Confronti con la letteratura e verdetti R1-R7: `step1_confronti.md`, `step2_pa.md`, `step3_orologio.md`, `step4_robustezza.md`, `step1f.md`, `step1g.md`, figura `step1_saturazione.png` |
  | `results/h1_runs.csv` | Registro di tutti i run |
```

## 4 · Facoltativo: Step 5 (5a e 5d)

Il prompt chiede le tabelle degli Step 1-4; 5a e 5d sono state approvate dopo. Se le vuoi nel documento, vanno in coda
alla sottosezione del punto 2:

```markdown
#### Analisi opzionali (Step 5)

| Analisi | H1 | Letteratura |
| --- | --- | --- |
| CCA alla Gallego 2020 (5a): correlazioni canoniche allineate, normalizzate sul valore dentro lo stesso giorno | S1-S2 0.99, S1-S5 0.95, S2-S5 0.96 (non allineate 0.73 / 0.51 / 0.49) | Gallego 2020: 0.93 allineate, 0.38 non allineate |
| GPFA su 61 canali, S1 (5d): fattori scelti per cross-validation | 20-25, con il massimo al bordo della griglia: è un limite inferiore | Yu 2009: p* = 10 (8-12 per target), 61 unità |

- 5a: sui singoli trial i valori grezzi sono bassi (0.28-0.31) e il controllo con le condizioni scambiate dà 0.22; il confronto con Gallego è qualitativo.
- 5d: criteri diversi (Yu usa l'errore leave-neuron-out, un target alla volta). Su dati sintetici non lineari la stessa procedura sceglie più fattori dei latenti veri.
```

## 5 · Facoltativo: figura della saturazione

Caricare `results/soglia/step1_saturazione.png` nel documento, sotto la tabella dei verdetti, con la riga:
"Dimensionalità e numero di canali in S1: nessuna delle tre misure satura tra 20 e 160 canali (R6)."

---

## Non nel diff (da decidere)

- Nella tabella dei criteri di esistenza, la riga "Dimensionalità delle medie per condizione" finisce con "confronto alla
  pari da fare". Ora è fatto: si potrebbe sostituire con "vedi R3 qui sotto".
- In "Punti aperti", la voce "Confronto con la letteratura chiesto dal relatore" si potrebbe spuntare.
- La data sotto il titolo è 3/11: si potrebbe aggiornare al giorno in cui si applica il diff.

# R9 · Controlli per la dimensione intrinseca (passi 2 e 3) — regole

Scritte il 5/11, **prima** di calcolare le curve sui dati veri. Analisi **a posteriori**: non cambia R9
("La previsione P2, che abbiamo derivato da Altan 2021, non è confermata in nessuna delle 15 celle (5 stimatori × 3
sessioni)") e va dichiarata così in ogni file e in ogni slide. Prompt: `prompt_r9_controlli.md` del 5/11.
Passo 1 (stimatori verificati, 21 righe su 21): condition `9_verifica_stimatori_id`.

## Dati

- **H1**: ingresso (a) di R9 in S1, S2, S5 (pipeline del notebook 02: gaussiana 50 ms = 2,5 bin, z-score; bin delle
  fasi di movimento in ordine temporale; `soglia_cache/fase2/S*_a.npy`).
- **Gemelli**: i 5 gemelli a fasi casuali di R9 per sessione (`S*_d0..d4.npy`).
- **Controllo senza rumore**: tassi attesi del generatore, smussati come (a) e con z-score, senza Poisson.
- **Controllo con rumore**: conteggi di Poisson del generatore con preprocessing (a), a tre quote condivise.
- Solo l'ingresso (a): (b) GPFA e (c) medie per condizione non si riproducono in modo semplice sul generatore.

## Generatore (soglia2, funzioni nuove)

1. Latenti: d + 1 segnali di rumore gaussiano smussati nel tempo con σ_lat bin, normalizzati punto per punto
   (punti su S^d). d = 6 (7 segnali); d = 3 (4 segnali) per T3.
2. Mappa: F = tanh(Z W + b), 64 unità, W ~ N(0, 1) · 0,7 · √7, b ~ U(−0,5; 0,5); S = F A, A ~ N(0, 1) 64 × 160;
   z-score per canale.
3. Tassi: λ = (frequenza media del canale in S1) · exp(g · S − g²/2) · 0,02 s; conteggi di Poisson. Le 160 frequenze
   sono quelle dei canali di S1 sui bin dell'ingresso (a).
4. Preprocessing come (a): gaussiana σ = 2,5 bin, z-score per canale (canali a varianza nulla tolti).
5. 5507 bin in ordine temporale, 160 canali (come (a) di S1). σ_lat ∈ {5, 10} bin, riportati entrambi. 3 semi.

**Guadagno g.** Si sceglie (bisezione, seme 0) perché la quota condivisa per canale **misurata come nella slide 5**
(FA sui conteggi smussati σ = 50 ms e con z-score, K per cross-validation a 5 blocchi contigui su {5, 10, 15, 20, 30},
mediana della quota per canale ||w_i||² / (||w_i||² + ψ_i)) sia 0,167 (H1, S1), poi 0,45 e 0,65. Si calibra per
ciascun σ_lat. Differenza dichiarata: per H1 il 16,7% è misurato su tutta la sessione, qui sui 5507 bin generati.
Per ogni livello si riporta anche la **quota vera**: mediana per canale di var(tasso atteso smussato) / var(conteggi
smussati).

## Test (tests/test_soglia2.py), da far passare prima delle curve

| Test | Dati | Atteso |
|---|---|---|
| T1 | generatore, ogni livello e σ_lat, seme 0 | quota FA misurata entro ± 0,02 dal valore richiesto |
| T2 | tassi attesi smussati, senza Poisson, d = 6, un bin ogni 10 e ogni 20 | TwoNN e MLE10 tra 4,5 e 7,5 in tutti i semi |
| T3 | come T2 con d = 3 | TwoNN e MLE10 tra 2,5 e 4,5; mediana sotto quella di T2 |

Nei test T2 e T3 la stima per seme è la mediana sugli sfasamenti iniziali.

## Curve (stimatori TwoNN e MLE10, quelli verificati al passo 1)

- **Diradamento (principale)**: un bin ogni m, m ∈ {1, 2, 5, 10, 20}, tutti gli sfasamenti 0..m − 1 (sull'ordine delle
  righe). Per ogni dataset: mediana e [min, max] sugli sfasamenti; per i controlli anche sui 3 semi.
- **Campionamento casuale**: n ∈ {500, 1000, 2000, 5000, tutti}, 10 estrazioni (semi 0-9), come R9.
- **Theiler**: tutti i punti, w ∈ {0, 1, 3, 5, 10, 20, 40} bin, con `soglia2.stime_theiler` (gruppo = trial per H1 e
  gemelli, un gruppo solo per i controlli). Non entra nelle regole.
- CorrInt solo se il tempo totale resta sotto 30 minuti; DANCo no.

## Letture (sulla curva di diradamento)

Per un dataset e uno stimatore, M10 e M20 sono le mediane a m = 10 e m = 20 (per i controlli: mediane su sfasamenti e
semi, separatamente per σ_lat e per livello).

- **Stabile**: max(M10, M20) / min(M10, M20) ≤ 1,25.
- **Intorno a d**: M10 e M20 entrambe in [d − 1,5; d + 1,5].
- **Sensibilità (condizione per leggere il resto)**: il controllo senza rumore (d = 6) deve essere stabile e intorno a
  6 per TwoNN e per MLE10, per entrambi i σ_lat. Se non lo è: **fermarsi e chiedere**.
- **Frase A**, per uno stimatore: il controllo con la quota di H1 (0,167) è stabile e intorno a 6 per entrambi i σ_lat,
  e H1 non è (stabile e intorno a 6) in nessuna delle tre sessioni.
- **Frase B**, per uno stimatore: il controllo con la quota di H1 non è stabile o non è intorno a 6 per almeno un σ_lat.
- Altro caso (controllo a posto e H1 stabile e intorno a 6 in almeno una sessione): né A né B, si riporta così com'è.
- Frase finale: A (o B) se vale per entrambi gli stimatori; altrimenti si riporta stimatore per stimatore.
- **H1 contro gemelli**: per ogni punto delle curve si riporta se la mediana di H1 cade in [min, max] dei 5 gemelli
  della stessa sessione (min e max delle loro mediane).

Frasi possibili:
- A. "A parità di rumore, una dimensione intrinseca 6 sarebbe stata vista; su H1 non c'è una dimensione intrinseca
  netta di quell'ordine."
- B. "Con il rapporto segnale/rumore e il campionamento di H1, TwoNN e MLE non stimano la dimensione intrinseca
  nemmeno quando esiste per costruzione."

Uscite: `results/soglia/r9_controlli.csv` e `.md`, `results/soglia/r9_curve.png`; righe in `h1_runs.csv` (chiavi come
in `soglia_step9b.py`, condition `9c_*`). Niente push senza chiedere; il deck non si tocca senza OK.

## Modifica a posteriori (5/11, prima delle curve sui dati veri; scelta di Valerio, "opzione 1")

Motivo: con il generatore committato (3176d14) due condizioni scritte sopra non si possono rispettare.
- La quota FA della slide 5 non supera ~0,59: sale con g fino a g ≈ 1,4 (0,587 con σ_lat 5, 0,574 con σ_lat 10) e poi
  scende (0,44 e 0,20 a g = 2; soglia_cache/r9c/scan_g.json). La quota vera arriva invece a 0,65 già a g ≈ 1,05.
- T2 per seme fallisce: al livello 0,45 MLE10 7,6-8,1; al livello 0,167 con σ_lat 5 MLE10 7,51 in un seme (soglia 7,5).
  Il controllo senza rumore dipende da g (curvatura di exp(g S)); la MLE di Levina-Bickel sta ~10% sopra MacKay-Ghahramani.

Cosa cambia:
1. **Livelli**: 0,167 (H1) e 0,45 come prima; il terzo livello, 0,65, è sostituito dal **massimo raggiungibile**,
   chiamato 0,58, con g = 1,4 fisso per entrambi i σ_lat (quota FA misurata 0,587 e 0,574, seme 0). T1 vale per i tre.
2. **Decide solo il livello di H1 (0,167)**: le frasi A e B lo usavano già. 0,45 e 0,58 sono descrittivi.
3. **T2 e T3** si controllano solo al g del livello 0,167, sulle **mediane sui 3 semi** a m = 10 e m = 20 (come la regola
   di sensibilità), non seme per seme. Il valore per seme di 7,51 (MLE10, σ_lat 5) si dichiara.
4. **Sensibilità**: il controllo senza rumore al g del livello 0,167, stabile e intorno a 6 per TwoNN e MLE10, per
   entrambi i σ_lat. Il controllo senza rumore agli altri g si riporta, senza effetto sulle letture.

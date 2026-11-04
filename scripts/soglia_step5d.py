"""Step 5d (soglia, opzionale, approvata allo STOP 3): GPFA su 61 canali, per il confronto con Yu 2009.

Solo S1 (tempo: circa 27 minuti per 10 estrazioni; la regola 8 vieta meno di 10 estrazioni). Si usa l'opzione
"61 canali" e non "una sola fase": per fase ci sono circa 15 finestre per sessione, troppo poche per la
cross-validation a 5 blocchi.
Come nel notebook 02 (par. 10): le 119 finestre da 1 s dall'inizio di ogni fase di movimento, radice dei
conteggi a 20 ms (bin di FALCON), GPFA di elephant con 500 iterazioni e seme fisso; cross-validation a 5 blocchi
contigui di finestre, voto = log-likelihood per bin sulle finestre lasciate fuori; d scelto con la regola del
notebook (il più piccolo d ≤ d migliore che il migliore non batte in tutti i blocchi), e anche il d migliore.
61 canali estratti a caso tra i 160 attivi, 10 estrazioni (semi 0-9); griglia d = 2, 5, 8, 10, 12, 15, 20, 25.
Riferimento: la replica sceglie d = 25 con tutti i 160 canali. Yu 2009: p* = 10 (8-12 per target), con 61 unità
e un criterio diverso (errore leave-neuron-out). Nei test una GPFA lineare su dati di Poisson con esponenziale
sceglie più fattori dei latenti veri: la d scelta è un tetto per la dimensione dei latenti.

Uscite: ~/tesi_h1_work/results/soglia/step5d_gpfa.csv e step5d_gpfa.md; righe nel registro.
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step5d.py
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from tesi_h1 import io, results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
GRIGLIA = [2, 5, 8, 10, 12, 15, 20, 25]
SEMI, N_CANALI, N_JOBS = range(10), 61, 6
SOLO_TABELLA = "--solo-tabella" in sys.argv    # riscrive solo step5d_gpfa.md da step5d_gpfa.csv (niente stime, niente registro)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def uno(X, fin, col, d, tr, te):
    p = soglia.gpfa_fit(soglia.sequenze_gpfa(X, [fin[i] for i in tr], col), d)
    return soglia.gpfa_ll_per_bin(p, soglia.sequenze_gpfa(X, [fin[i] for i in te], col))


s = soglia.carica("S1")
ses = io.load_session(soglia.DATA / "sub-HumanPitt-held-in-calib" / f"sub-HumanPitt-held-in-calib_ses-{s.sid}.nwb",
                      bins="falcon")
fin = io.phase_windows(ses, win_s=1.0, align="start")
X = s.counts
d_rif = int(pickle.load(open(soglia.REP / s.sid / "02_rep.pkl", "rb"))["numbers"]["D_GP"])
folds = list(KFold(n_splits=5, shuffle=False).split(np.arange(len(fin))))
cols = {seme: soglia.estrai(X.shape[1], N_CANALI, np.random.default_rng(seme)) for seme in SEMI}
log(f"S1: {X.shape[1]} canali attivi, {len(fin)} finestre; riferimento della replica con tutti i canali: d = {d_rif}")

if SOLO_TABELLA:
    df = pd.read_csv(OUT / "step5d_gpfa.csv")
else:
    compiti = [(seme, d, k) for seme in SEMI for d in GRIGLIA for k in range(5)]
    ll = Parallel(n_jobs=N_JOBS, verbose=0)(delayed(uno)(X, fin, cols[seme], d, *folds[k]) for seme, d, k in compiti)
    LL = np.array(ll).reshape(len(SEMI), len(GRIGLIA), 5)
    log("stime finite")
    righe = []
    for i, seme in enumerate(SEMI):
        best, d = soglia.scegli_d(LL[i], GRIGLIA)
        righe.append(dict(seme=seme, n_canali=N_CANALI, d_migliore=best, d_scelto=d,
                          **{f"ll_d{g}": float(v) for g, v in zip(GRIGLIA, LL[i].mean(1))}))
        log(f"estrazione {seme}: d migliore {best}, d scelto {d}")
    df = pd.DataFrame(righe)
    df.to_csv(OUT / "step5d_gpfa.csv", index=False)
    soglia.registra(righe, ["d_migliore", "d_scelto", "n_canali"] + [f"ll_d{g}" for g in GRIGLIA],
                    esperimento="soglia", method="GPFA", latent_dim=None, decoder=None, session=s.chiave,
                    bins="falcon", split="cv5_finestre", condition="5d_gpfa_61canali", fold=None, k_shot=None,
                    H_ms=None)
summ = {f"{m}_{k}": f(df[m]) for m in ("d_migliore", "d_scelto")
        for k, f in (("mediana", np.median), ("min", np.min), ("max", np.max))}
al_bordo = int((df.d_migliore == GRIGLIA[-1]).sum())
md = ["# Step 5d · GPFA su 61 canali (opzionale, solo S1)", "",
      f"Commit {results.code_version()[0]}. Procedura del notebook 02 (par. 10.2) su {N_CANALI} canali estratti a caso "
      f"tra i 160 attivi, 10 estrazioni; {len(fin)} finestre da 1 s, radice dei conteggi, 500 iterazioni, 5 blocchi "
      "contigui di finestre, voto = log-likelihood per bin sulle finestre lasciate fuori.", "",
      "| | d scelto (regola del notebook) | d con il voto medio più alto |", "| --- | --- | --- |",
      f"| H1, S1, 61 canali (mediana [min-max] su 10 estrazioni) | {summ['d_scelto_mediana']:.1f} "
      f"[{summ['d_scelto_min']:.0f}-{summ['d_scelto_max']:.0f}] | {summ['d_migliore_mediana']:.1f} "
      f"[{summ['d_migliore_min']:.0f}-{summ['d_migliore_max']:.0f}] |",
      f"| H1, S1, 160 canali (replica) | {d_rif} | — |",
      "| Yu 2009, 61 unità (18 single unit + 43 multiunit), leave-neuron-out | p* = 10 (8-12 per target) | — |", "",
      "Voto medio sulle finestre lasciate fuori, per d (mediana sulle estrazioni, differenza da d = 2):", "",
      "| " + " | ".join(f"d = {g}" for g in GRIGLIA) + " |", "| " + " | ".join("---" for _ in GRIGLIA) + " |",
      "| " + " | ".join(f"{np.median(df[f'll_d{g}'] - df['ll_d2']):+.4f}" for g in GRIGLIA) + " |", "",
      "Avvertenze: Yu 2009 sceglie p* con l'errore leave-neuron-out, qui con la log-likelihood sulle finestre "
      "lasciate fuori; Yu stima un target alla volta, qui tutte le fasi insieme. Nei test (tests/test_soglia.py) la "
      "stessa procedura su conteggi di Poisson con un'esponenziale di 3 latenti sceglie 8 fattori: con dati non "
      "lineari la d scelta per cross-validation è un tetto per la dimensione dei latenti, non una stima."]
if al_bordo:
    md += ["", f"**Al bordo della griglia**: il voto medio più alto è a d = {GRIGLIA[-1]} in {al_bordo} estrazioni su "
           f"{len(df)}, e la curva sale ancora tra d = {GRIGLIA[-2]} e {GRIGLIA[-1]}. La d di H1 con 61 canali è quindi "
           "almeno quella riportata: un limite inferiore, non una stima chiusa. Per trovare il massimo servono valori "
           "più alti (il notebook 02 arrivava a 50)."]
(OUT / "step5d_gpfa.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

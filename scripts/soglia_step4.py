"""Step 4 (soglia): controlli di robustezza.

4a · Soglia a 1 Hz (Cunningham & Yu 2014), solo S1: canali persi rispetto a 0,5 Hz; PR della PCA con la pipeline
     del notebook 02 (gaussiana σ = 50 ms, z-score, tutti i bin, tutti i canali attivi); K* della FA per
     cross-validation come nel par. 9.1 del notebook 02 (conteggi grezzi a 20 ms z-scorati, griglia 2, 5, 10, 15,
     20, 30, 5 blocchi contigui, svd_method="lapack"); dimensioni per il 95% della varianza condivisa con K*.
     Lo stesso calcolo a 0,5 Hz fa da riferimento (atteso: PR 106,1, K* 15, 14 dimensioni).
4b · Medie per condizione (par. 8 del notebook 02), S1, S2, S5: 16 condizioni (8 fasi di movimento × trial dispari
     e pari), finestre di 1 s dall'inizio della fase su dati smussati (σ = 50 ms) e z-scorati, matrice 800 × N;
     varianza cumulativa dei primi 2, 6 e 10 PC. La matrice si confronta con PSTH della replica (02_rep.pkl).
     I primi 2 PC danno il massimo di varianza su un piano: sono un tetto per qualunque piano jPCA.

Uscite: ~/tesi_h1_work/results/soglia/step4_robustezza.csv e step4_robustezza.md; righe nel registro.
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step4.py
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd

from tesi_h1 import io, results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
GRIGLIA = [2, 5, 10, 15, 20, 30]
T0 = time.time()
KEYS = dict(esperimento="soglia", latent_dim=None, decoder=None, bins="falcon", split="sessione", fold=None,
            k_shot=None, H_ms=None, seed=None)


def log(msg):
    print(f"[{(time.time() - T0) / 60:4.1f} min] {msg}", flush=True)


def zscore(X):
    return (X - X.mean(0)) / X.std(0)


def sessione(nome):
    sid = soglia.SESSIONI[nome]
    return io.load_session(soglia.DATA / "sub-HumanPitt-held-in-calib" / f"sub-HumanPitt-held-in-calib_ses-{sid}.nwb",
                           bins="falcon")


# 4a · soglia a 1 Hz, S1
s = sessione("S1")
righe_a = []
for hz in (0.5, 1.0):
    act = io.active_units(s, min_hz=hz)
    X = s.spikes[:, act].astype(float)
    ev = soglia.autovalori(soglia.pipeline_02(X), zscore=True)
    cv = soglia.fa_cv(zscore(X), GRIGLIA, n_jobs=6)
    K = GRIGLIA[int(np.argmax(cv))]
    f = soglia.fa_fit(zscore(X), K)
    r = dict(soglia_hz=hz, n_canali=len(act), PR=soglia.participation_ratio(ev), n80=soglia.n_per(ev, 0.8), K_star=K,
             dim95=soglia.dim_condivisa(f), **{f"ll_K{k}": float(v) for k, v in zip(GRIGLIA, cv)})
    righe_a.append(r)
    results.log_run({k: v for k, v in r.items() if k != "soglia_hz"}, method="PCA+FA", session="S1_set_1",
                    condition=f"4a_soglia_{hz:g}hz", **KEYS)
    log(f"4a, {hz:g} Hz: {len(act)} canali, PR {r['PR']:.1f}, K* {K}, dimensioni per il 95% {r['dim95']}")
ref, uno = righe_a
if round(ref["PR"], 1) != 106.1 or ref["dim95"] != 14:
    sys.exit("4a: il riferimento a 0,5 Hz non riproduce PR 106,1 e 14 dimensioni: mi fermo")
persi = np.setdiff1d(io.active_units(s, 0.5), io.active_units(s, 1.0))
log(f"4a: persi {len(persi)} canali (indici {persi.tolist()})")

# 4b · medie per condizione, S1, S2, S5
righe_b = []
for nome, sid in soglia.SESSIONI.items():
    s = sessione(nome)
    act = io.active_units(s, 0.5)
    Z = zscore(soglia.pipeline_02(s.spikes[:, act]))
    win = io.phase_windows(s, win_s=1.0, align="start")
    conds = [(ph, v) for ph in io.MOVEMENT_PHASES for v in ("dispari", "pari")]
    reps = {c: np.stack([Z[w["start"]:w["stop"]] for w in win
                         if (w["tag"], "dispari" if w["trial"] % 2 == 1 else "pari") == c]) for c in conds}
    PSTH = np.concatenate([reps[c].mean(0) for c in conds])
    rif = pickle.load(open(soglia.REP / sid / "02_rep.pkl", "rb"))["arrays"]["PSTH"]
    diff = float(np.abs(PSTH - rif).max())
    if diff > 1e-6:
        sys.exit(f"4b, {nome}: PSTH diversa da quella della replica (differenza massima {diff:.2e}): mi fermo")
    ev = soglia.autovalori(PSTH)
    r = dict(sessione=nome, n_canali=len(act), n_righe=len(PSTH), ripetizioni_min=min(len(v) for v in reps.values()),
             ripetizioni_max=max(len(v) for v in reps.values()), var2=100 * soglia.quota_primi(ev, 2),
             var3=100 * soglia.quota_primi(ev, 3), var6=100 * soglia.quota_primi(ev, 6),
             var10=100 * soglia.quota_primi(ev, 10), PR=soglia.participation_ratio(ev), diff_replica=diff)
    righe_b.append(r)
    results.log_run({k: v for k, v in r.items() if k != "sessione"}, method="PCA", session=soglia.CHIAVI[nome],
                    condition="4b_medie_condizione", **KEYS)
    log(f"4b, {nome}: PSTH {PSTH.shape} (uguale alla replica, diff {diff:.1e}); primi 2 PC {r['var2']:.1f}%, "
        f"6 PC {r['var6']:.1f}%, 10 PC {r['var10']:.1f}%")

A, B = pd.DataFrame(righe_a), pd.DataFrame(righe_b)
pd.concat([A.assign(analisi="4a"), B.assign(analisi="4b")]).to_csv(OUT / "step4_robustezza.csv", index=False)
md = ["# Step 4 · Controlli di robustezza", "", f"Commit {results.code_version()[0]}.", "",
      "## 4a · Soglia di attività a 1 Hz invece di 0,5 Hz (S1)", "",
      "Cunningham & Yu 2014 (p. 1506): neuroni sotto circa 1 spike/s \"should typically be excluded\".", "",
      "| Soglia | canali | PR (σ 50 ms, z-score) | componenti per l'80% | K* (FA, CV) | dimensioni FA per il 95% |",
      "| --- | --- | --- | --- | --- | --- |"]
for r in righe_a:
    md.append(f"| {r['soglia_hz']:g} Hz | {r['n_canali']} | {r['PR']:.1f} | {r['n80']} | {r['K_star']} | {r['dim95']} |")
md += ["", f"Differenze (1 Hz − 0,5 Hz): canali {uno['n_canali'] - ref['n_canali']:+d}, PR {uno['PR'] - ref['PR']:+.1f}, "
       f"componenti per l'80% {uno['n80'] - ref['n80']:+d}, K* {uno['K_star'] - ref['K_star']:+d}, dimensioni per il 95% "
       f"{uno['dim95'] - ref['dim95']:+d}. Canali persi (indici originali): {persi.tolist()}.", "",
       "Log-likelihood di cross-validation per K (media sui 5 blocchi):", "",
       "| Soglia | " + " | ".join(f"K = {k}" for k in GRIGLIA) + " |", "| --- | " + " | ".join("---" for _ in GRIGLIA) + " |"]
for r in righe_a:
    md.append(f"| {r['soglia_hz']:g} Hz | " + " | ".join(f"{r[f'll_K{k}']:.4f}" for k in GRIGLIA) + " |")
md += ["", "## 4b · Medie per condizione (16 condizioni × 50 bin, z-score, σ 50 ms)", "",
       "| Sessione | canali | ripetizioni per condizione | primi 2 PC | primi 3 PC | primi 6 PC | primi 10 PC | PR |",
       "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for r in righe_b:
    md.append(f"| {r['sessione']} | {r['n_canali']} | {r['ripetizioni_min']}-{r['ripetizioni_max']} | {r['var2']:.1f}% | "
              f"{r['var3']:.1f}% | {r['var6']:.1f}% | {r['var10']:.1f}% | {r['PR']:.1f} |")
md += ["", "Confronti: Churchland 2012 usa 6 PC (k = 6) e 2-3 piani jPCA catturano il 50-70% della varianza totale; "
       "Pandarinath 2015: il primo piano jPCA cattura il 61% (T6) e il 27% (T7), 28% in media nel macaco. La varianza "
       "dei primi 2 PC è il massimo su qualunque piano, quindi è un tetto per il primo piano jPCA. Condizioni, "
       "finestre e preprocessing sono diversi (16 condizioni, 1 s dall'inizio della fase, z-score): il confronto è "
       "solo indicativo."]
(OUT / "step4_robustezza.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

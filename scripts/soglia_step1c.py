"""Step 1c (soglia): Oby 2019 (90 canali) e Degenhart 2020 (75 canali), regole R3 e R4.

Per S1, S2 e S5: conteggi ribinnati a 45 ms dagli istanti degli spike (conteggi grezzi, solo bin interi con il
centro nei bin dei trial). FA con svd_method="lapack"; K per cross-validation a 5 blocchi contigui sui
conteggi z-scorati, griglia 2-20 passo 2 (notebook 02, par. 9.1). K* = massimo della curva media su 5
estrazioni (semi 0-4), poi usato per tutte le 20 estrazioni (semi 0-19, gli stessi canali).
Per ogni estrazione:
- dimensioni per il 95% della varianza condivisa (autovalori di W Wᵀ) con K*, K = 10 e K = 20, su conteggi
  z-scorati (convenzione del notebook 02 e del controllo da 14 dimensioni); per confronto anche senza z-score;
- quota condivisa di popolazione trace(W Wᵀ) / trace(W Wᵀ + Ψ) con K*, sui conteggi non z-scorati (R4);
- mediana della quota condivisa per canale (con K*; non dipende dallo z-score).

Uscite: ~/tesi_h1_work/results/soglia/step1c_estrazioni.csv e step1c_cv.csv; righe nel registro.
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step1c.py
"""
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from tesi_h1 import results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
GRIGLIA = list(range(2, 21, 2))
SEMI_CV, SEMI = range(5), range(20)
FONTI = {"oby": 90, "degenhart": 75}
N_JOBS = 6
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def zscore(X):
    return (X - X.mean(0)) / X.std(0)


def cv_uno(X, K, tr, te):
    return soglia.fa_fit(X[tr], K).score(X[te])


def stime(X, K_star):
    """Le FA di una estrazione: K*, 10, 20 su z-score; K* senza z-score."""
    Xz = zscore(X)
    out = {}
    for K in sorted({K_star, 10, 20}):
        f = soglia.fa_fit(Xz, K)
        out[f"dim95_K{K}"] = soglia.dim_condivisa(f)
        if K == K_star:
            out.update(dim95_Kstar=soglia.dim_condivisa(f), quota_canali_mediana=float(np.median(soglia.quota_canali(f))),
                       quota_pop_z=soglia.quota_popolazione(f), pr_condiviso=soglia.participation_ratio(
                           soglia.autovalori_condivisi(f)), n_iter=f.n_iter_)
    f = soglia.fa_fit(X, K_star)
    out.update(quota_pop=soglia.quota_popolazione(f), dim95_Kstar_noz=soglia.dim_condivisa(f))
    return out


righe, curve = [], []
with Parallel(n_jobs=N_JOBS) as par:
    for nome in soglia.SESSIONI:
        s = soglia.carica(nome)
        X45, m45 = soglia.conteggi_45ms(s)
        log(f"{nome}: {X45.shape[0]} bin da 45 ms dei trial, {X45.shape[1]} canali, {int(X45.sum())} spike")
        for fonte, n in FONTI.items():
            cols = {seme: soglia.estrai(X45.shape[1], n, np.random.default_rng(seme)) for seme in SEMI}
            folds = list(KFold(n_splits=5, shuffle=False).split(X45))
            Xz = {seme: zscore(X45[:, cols[seme]]) for seme in SEMI_CV}
            ll = par(delayed(cv_uno)(Xz[seme], K, tr, te) for seme in SEMI_CV for K in GRIGLIA for tr, te in folds)
            ll = np.array(ll).reshape(len(SEMI_CV), len(GRIGLIA), 5).mean(2)
            K_star = GRIGLIA[int(np.argmax(ll.mean(0)))]
            K_draw = [GRIGLIA[int(i)] for i in ll.argmax(1)]
            for i, seme in enumerate(SEMI_CV):
                curve += [dict(sessione=nome, fonte=fonte, n_canali=n, seme=seme, K=K, ll=ll[i, j])
                          for j, K in enumerate(GRIGLIA)]
            keys = dict(esperimento="soglia", method="FA", latent_dim=None, decoder=None, session=s.chiave,
                        bins="falcon", split="cv5_contigui", condition=f"1c_{fonte}_cv", fold=None, k_shot=None,
                        H_ms=None, seed=None)
            results.log_run({"K_star": K_star, **{f"ll_media_K{K}": float(v) for K, v in zip(GRIGLIA, ll.mean(0))},
                             **{f"K_star_seme{seme}": K for seme, K in zip(SEMI_CV, K_draw)}}, **keys)
            log(f"  {fonte} ({n} canali): K* = {K_star} (per estrazione: {K_draw})")
            res = par(delayed(stime)(X45[:, cols[seme]], K_star) for seme in SEMI)
            recs = [dict(seme=seme, n_canali=n, K_star=K_star, n_bin=len(X45), **r) for seme, r in zip(SEMI, res)]
            metriche = ["dim95_Kstar", "dim95_K10", "dim95_K20", "dim95_Kstar_noz", "quota_pop", "quota_pop_z",
                        "quota_canali_mediana", "pr_condiviso", "n_iter", "K_star", "n_canali", "n_bin"]
            summ = soglia.registra(recs, metriche, esperimento="soglia", method="FA", latent_dim=K_star,
                                   decoder=None, session=s.chiave, bins="falcon", split="sessione",
                                   condition=f"1c_{fonte}", fold=None, k_shot=None, H_ms=None)
            for r in recs:
                r.update(sessione=nome, fonte=fonte)
            righe += recs
            log(f"  {fonte}: dimensioni per il 95% {summ['dim95_Kstar_mediana']:.1f} "
                f"[{summ['dim95_Kstar_min']:.0f}-{summ['dim95_Kstar_max']:.0f}] con K*; K=10 "
                f"{summ['dim95_K10_mediana']:.1f}, K=20 {summ['dim95_K20_mediana']:.1f}; senza z-score "
                f"{summ['dim95_Kstar_noz_mediana']:.1f}; quota di popolazione {summ['quota_pop_mediana']:.3f}; "
                f"quota per canale {summ['quota_canali_mediana_mediana']:.3f}")

pd.DataFrame(curve).to_csv(OUT / "step1c_cv.csv", index=False)
df = pd.DataFrame(righe)
cols = ["sessione", "fonte", "n_canali", "seme", "K_star"]
df[cols + [c for c in df.columns if c not in cols]].to_csv(OUT / "step1c_estrazioni.csv", index=False)
log(f"salvato {OUT / 'step1c_estrazioni.csv'} e step1c_cv.csv")

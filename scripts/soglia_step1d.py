"""Step 1d (soglia): curva di saturazione con il numero di canali, solo S1 (deciso allo Step 0), regola R6.

N = 20, 40, ..., 160 canali attivi, 10 estrazioni per N (semi 0-9; gli stessi canali per le tre misure):
- componenti per l'80% (pipeline 1b: conteggi, gaussiana σ = 30 ms, senza z-score, bin dei trial);
- varianza dei primi 12 PC (pipeline 1a: radice quadrata, gaussiana σ = 50 ms, senza z-score);
- dimensioni FA per il 95% della varianza condivisa (pipeline 1c: conteggi a 45 ms z-scorati); K per
  cross-validation a 5 blocchi contigui su 3 estrazioni (semi 0-2), griglia 2-20 passo 2 ristretta ai K che
  rispettano il limite di Ledermann (N − K)² ≥ N + K.
Sulle 8 mediane si adattano tre modelli (lineare, potenza, plateau esponenziale) e si confrontano gli AIC:
"satura" se il plateau ha AIC più basso di almeno 2 rispetto a entrambi gli altri (R6).

Uscite: ~/tesi_h1_work/results/soglia/step1d_estrazioni.csv, step1d_modelli.csv, step1_saturazione.png;
righe nel registro. Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step1d.py
"""
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                               # noqa: E402
import numpy as np                                                            # noqa: E402
import pandas as pd                                                           # noqa: E402
from joblib import Parallel, delayed                                          # noqa: E402
from sklearn.model_selection import KFold                                     # noqa: E402

from tesi_h1 import palette, results, soglia                                  # noqa: E402

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
N_LIST = list(range(20, 161, 20))
SEMI, SEMI_CV = range(10), range(3)
GRIGLIA = list(range(2, 21, 2))
N_JOBS = 6
SOLO = "--solo-figura" in sys.argv          # ridisegna solo la figura da step1d_estrazioni.csv (niente FA, niente registro)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def zscore(X):
    return (X - X.mean(0)) / X.std(0)


def cv_uno(X, K, tr, te):
    return soglia.fa_fit(X[tr], K).score(X[te])


def dim95(X, K):
    return soglia.dim_condivisa(soglia.fa_fit(X, K))


if SOLO:
    df = pd.read_csv(OUT / "step1d_estrazioni.csv")
else:
    s = soglia.carica("S1")
    m = s.maschera
    Ya = soglia.pipeline_gallego(s.counts)[m]
    Yb = soglia.pipeline_silvernagel(s.counts)[m]
    X45, _ = soglia.conteggi_45ms(s)
    Ntot = s.counts.shape[1]
    log(f"S1: {Ntot} canali, {m.sum()} bin dei trial, {len(X45)} bin da 45 ms")

    righe, kstar = [], {}
    with Parallel(n_jobs=N_JOBS) as par:
        for N in N_LIST:
            cols = {seme: soglia.estrai(Ntot, N, np.random.default_rng(seme)) for seme in SEMI}
            griglia = [K for K in GRIGLIA if soglia.ledermann(N, K)]
            folds = list(KFold(n_splits=5, shuffle=False).split(X45))
            ll = par(delayed(cv_uno)(zscore(X45[:, cols[seme]]), K, tr, te)
                     for seme in SEMI_CV for K in griglia for tr, te in folds)
            ll = np.array(ll).reshape(len(SEMI_CV), len(griglia), 5).mean(2).mean(0)
            K = griglia[int(np.argmax(ll))]
            kstar[N] = K
            unici = {tuple(c) for c in cols.values()}                       # con N = 160 le estrazioni coincidono
            d = dict(zip(unici, par(delayed(dim95)(zscore(X45[:, list(c)]), K) for c in unici)))
            for seme in SEMI:
                c = cols[seme]
                righe.append(dict(N=N, seme=seme, K_star=K, var12=soglia.r1(Ya[:, c]),
                                  n80=soglia.n_per(soglia.autovalori(Yb[:, c]), 0.80), dim95=d[tuple(c)]))
            sel = [r for r in righe if r["N"] == N]
            log(f"N = {N:3d}: K* {K:2d} (griglia {griglia[0]}-{griglia[-1]}); mediane var12 "
                f"{np.median([r['var12'] for r in sel]):.1f}, n80 {np.median([r['n80'] for r in sel]):.1f}, "
                f"dim95 {np.median([r['dim95'] for r in sel]):.1f}")
            soglia.registra([{**r, "seme": r["seme"]} for r in sel], ["var12", "n80", "dim95", "K_star"],
                            esperimento="soglia", method=None, latent_dim=None, decoder=None, session=s.chiave,
                            bins="falcon", split="sessione", condition=f"1d_saturazione_N{N}", fold=None, k_shot=None,
                            H_ms=None)

    df = pd.DataFrame(righe)
    df.to_csv(OUT / "step1d_estrazioni.csv", index=False)

MISURE = {"n80": "componenti per l'80% (1b)", "var12": "varianza dei primi 12 PC, % (1a)",
          "dim95": "dimensioni FA per il 95% condiviso (1c)"}
med = df.groupby("N")[list(MISURE)].median()
modelli = []
fits = {}
for mis in MISURE:
    out = soglia.modelli_saturazione(med.index.to_numpy(), med[mis].to_numpy())
    fits[mis] = out
    for nome in ("lineare", "potenza", "plateau"):
        modelli.append(dict(misura=mis, modello=nome, rss=out[nome]["rss"], aic=out[nome]["aic"],
                            parametri=" ".join(f"{p:.6g}" for p in out[nome]["par"])))
    if SOLO:
        continue
    results.log_run({**{f"aic_{k}": out[k]["aic"] for k in ("lineare", "potenza", "plateau")},
                     **{f"rss_{k}": out[k]["rss"] for k in ("lineare", "potenza", "plateau")},
                     "R6_satura": float(out["satura"])},
                    esperimento="soglia", method=None, latent_dim=None, decoder=None, session="S1_set_1",
                    bins="falcon", split="sessione", condition=f"1d_saturazione_{mis}", fold=None, k_shot=None,
                    H_ms=None, seed=None)
for mis, out in fits.items():
    log(f"{mis}: AIC lineare {out['lineare']['aic']:.2f}, potenza {out['potenza']['aic']:.2f}, plateau "
        f"{out['plateau']['aic']:.2f} -> {'satura' if out['satura'] else 'non satura nel range osservato'}")
if not SOLO:
    pd.DataFrame(modelli).to_csv(OUT / "step1d_modelli.csv", index=False)

# Figura: mediane di H1 (S1) con [min, max], tre modelli, valori della letteratura in grigio
STILE = {"lineare": (palette.CAT[0], "-"), "potenza": (palette.CAT[1], "--"), "plateau": (palette.CAT[2], ":")}
LETT = {"n80": [(96, 31, 38, "Silvernagel 2026\n(96 canali)", "sotto")],
        "var12": [(66, 60, 60, "Gallego 2018: ≥ 60%\n(66 canali)", "sopra")],
        "dim95": [(90, 5, 11, "Oby 2019\n(90 canali)", "sotto"), (75, 4, 8, "Degenhart 2020\n(75 canali)", "sotto a sinistra")]}
fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.0))
xx = np.linspace(20, 160, 200)
for ax, (mis, lab) in zip(axs, MISURE.items()):
    palette.style_axes(ax)
    g = df.groupby("N")[mis]
    ax.errorbar(med.index, med[mis], yerr=[med[mis] - g.min(), g.max() - med[mis]], fmt="o", ms=5,
                color=palette.INK, ecolor=palette.INK2, elinewidth=1, capsize=2, label="H1, S1: mediana [min, max]",
                zorder=3)
    for nome, (col, ls) in STILE.items():
        p = fits[mis][nome]["par"]
        y = (p[0] + p[1] * xx if nome == "lineare" else p[0] * xx ** p[1] if nome == "potenza"
             else p[0] + p[1] * np.exp(-xx / p[2]))
        ax.plot(xx, y, color=col, ls=ls, lw=2, label=f"{nome} (AIC {fits[mis][nome]['aic']:.1f})")
    for x, lo, hi, txt, dove in LETT[mis]:
        ax.plot([x, x], [lo, hi], color=palette.NEUTRAL, lw=6, alpha=0.5, solid_capstyle="butt", zorder=2)
        if lo == hi:
            ax.plot([x], [lo], marker="_", ms=16, mew=3, color=palette.NEUTRAL, zorder=2)
        if dove == "sopra":
            ax.annotate(txt, (x, hi), xytext=(4, 4), textcoords="offset points", fontsize=7.5, color=palette.INK2)
        else:
            sx = dove.endswith("sinistra")
            ax.annotate(txt, (x, lo), xytext=(-4 if sx else 4, -4), textcoords="offset points", fontsize=7.5,
                        color=palette.INK2, va="top", ha="right" if sx else "left")
    verdetto = "satura" if fits[mis]["satura"] else "non satura nel range osservato"
    ax.set_title(f"{lab}\nR6: {verdetto}", fontsize=9.5, color=palette.INK)
    ax.set_xlabel("numero di canali N", fontsize=9, color=palette.INK2)
    ax.set_xticks(N_LIST)
    ax.legend(fontsize=7.5, frameon=False, loc="best")
fig.suptitle("Dimensionalità e numero di canali, S1 (10 estrazioni per N)", fontsize=11, color=palette.INK)
fig.tight_layout()
fig.savefig(OUT / "step1_saturazione.png", dpi=200, bbox_inches="tight")
log(f"salvato {OUT / 'step1_saturazione.png'}, step1d_estrazioni.csv, step1d_modelli.csv")

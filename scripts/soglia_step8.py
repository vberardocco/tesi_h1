"""Fase 2, R8 (soglia): sensibilità della Parallel Analysis al preprocessing; quota condivisa della slide 5 con i bin
di FALCON.

R8 (regole in docs/soglia/regole_decisione.md, commit 1aa7c5d; precisazione P8):
- pipeline del notebook 02: gaussiana σ ∈ {20, 50, 100} ms, in Hz, con e senza z-score, tutti i bin della sessione;
- pipeline di Gallego: radice quadrata, gaussiana σ ∈ {20, 50, 100} ms, senza z-score, bin dei trial;
- nullo: circular shift indipendente per canale come nello Step 2 (2 s - T − 2 s, esclusi ±2 s attorno ai multipli
  della durata mediana del trial), 200 surrogati, seme 0 per ogni combinazione; k_PA = primi autovalori consecutivi
  sopra il 95° percentile dello stesso rango.
- Controllo prima di tutto il resto: 02 con σ = 50 ms e z-score deve dare 19 / 17 / 15, Gallego con σ = 50 ms
  11 / 9 / 11. Se non torna, lo script si ferma senza registrare niente.
- Verdetto: "esistenza robusta" se k_PA ≥ 1 in tutte le combinazioni e in tutte e 3 le sessioni; il numero si riporta
  come intervallo min-max sulla griglia, per sessione.

Quota condivisa (slide 5, senza verdetto): come nel par. 9.5 del notebook 02, FA con K per cross-validation (5 blocchi
contigui, svd_method="lapack") sui conteggi grezzi z-scorati (griglia 2, 5, 10, 15, 20, 30) e sui dati smussati con
σ = 20, 50, 100 ms e z-scorati (griglia 5, 10, 15, 20, 30); mediana della quota condivisa per canale. Controllo: con i
bin legacy in S1 il notebook 02 dava 3,8% (conteggi) e 16,7% (σ = 50 ms).

Uscite: ~/tesi_h1_work/results/soglia/step8_sigma.csv, step8_quota.csv, step8_sigma.md, step8_sigma.png; righe
nel registro (condition 8_sigma_*).
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step8.py
"""
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                # noqa: E402
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402

from tesi_h1 import io, palette, results, soglia, soglia2                      # noqa: E402

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
N_SURR = 200
ATTESI = {"02_s50_z": {"S1": 19, "S2": 17, "S5": 15}, "gallego_s50": {"S1": 11, "S2": 9, "S5": 11}}
GRIGLIA_GREZZI = [2, 5, 10, 15, 20, 30]
GRIGLIA_SMUSSATI = [5, 10, 15, 20, 30]
QUOTA_LEGACY_02 = {0: 3.8, 50: 16.7}           # notebook 02_new, par. 9.5 (S1, bin legacy)
KEYS = dict(esperimento="soglia", latent_dim=None, decoder=None, split="sessione", fold=None, k_shot=None,
            H_ms=None)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def virgola(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


sess = {nome: soglia.carica(nome) for nome in soglia.SESSIONI}
griglia = soglia2.griglia_r8()


def calcola(s, comb):
    nome, pipe, sigma, z, solo_trial = comb
    f = soglia2.pipeline_02_sigma if pipe == "02" else soglia2.pipeline_gallego_sigma
    Y = f(s.counts, sigma)
    m = s.maschera if solo_trial else np.ones(len(Y), bool)
    ammessi, escl = soglia.spostamenti_ammessi(len(s.counts), s.durata_trial)
    k = soglia2.k_pa(Y, m, z, ammessi, N_SURR, seme=0)
    N = Y.shape[1]
    log(f"{s.nome} {nome:12s}: k_PA {k:3d} ({k / N:.1%})")
    return dict(sessione=s.nome, combinazione=nome, pipeline=pipe, sigma_ms=sigma, zscore=z, N=N, n_bin=int(m.sum()),
                k_pa=k, k_pa_su_N=k / N, durata_trial_s=s.durata_trial * soglia.BIN_S, frazione_esclusi=escl,
                n_surr=N_SURR, seme=0)


# 1 · controllo di riproduzione (Step 2)
righe = []
for comb in griglia:
    if comb[0] in ATTESI:
        righe += [calcola(s, comb) for s in sess.values()]
sbagliati = [f"{r['sessione']} {r['combinazione']}: {r['k_pa']} invece di {ATTESI[r['combinazione']][r['sessione']]}"
             for r in righe if r["k_pa"] != ATTESI[r["combinazione"]][r["sessione"]]]
if sbagliati:
    msg = "Controllo R8 fallito, mi fermo senza registrare: " + "; ".join(sbagliati)
    (OUT / "step8_controllo_fallito.md").write_text(msg + "\n")
    sys.exit(msg)
log("controllo riuscito: 19 / 17 / 15 e 11 / 9 / 11 riprodotti")

# 2 · il resto della griglia
for comb in griglia:
    if comb[0] not in ATTESI:
        righe += [calcola(s, comb) for s in sess.values()]
ordine = {c[0]: i for i, c in enumerate(griglia)}
df = pd.DataFrame(righe)
df["ordine"] = df.combinazione.map(ordine)
df = df.sort_values(["sessione", "ordine"]).drop(columns="ordine").reset_index(drop=True)
df.to_csv(OUT / "step8_sigma.csv", index=False)
for r in df.to_dict("records"):
    results.log_run({k: float(r[k]) for k in ("k_pa", "k_pa_su_N", "N", "n_bin", "sigma_ms", "zscore",
                                              "frazione_esclusi", "n_surr")},
                    method="PCA", session=soglia.CHIAVI[r["sessione"]], bins="falcon",
                    condition=f"8_sigma_{r['combinazione']}", seed=0, **KEYS)
robusta = bool((df.k_pa >= 1).all())
interv = df.groupby("sessione").agg(k_min=("k_pa", "min"), k_max=("k_pa", "max"), kN_min=("k_pa_su_N", "min"),
                                    kN_max=("k_pa_su_N", "max"))
for nome, r in interv.iterrows():
    results.log_run({k: float(v) for k, v in r.items()}, method="PCA", session=soglia.CHIAVI[nome], bins="falcon",
                    condition="8_sigma_intervallo", seed=0, **KEYS)
results.log_run({"R8_esistenza_robusta": float(robusta), "k_min": float(df.k_pa.min()),
                 "combinazioni_con_k0": float((df.k_pa < 1).sum())},
                method="PCA", session=None, bins="falcon", condition="8_sigma_R8", seed=None, **KEYS)
log(f"R8: {'esistenza robusta' if robusta else 'NON robusta'}; intervalli {interv.to_dict('index')}")


# 3 · figura
COL = {("02", True): palette.CAT[0], ("02", False): palette.CAT[1], ("gallego", False): palette.CAT[2]}
fig, axs = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True, sharey=True)
etich = [f"{'02' if p == '02' else 'Gallego'}\nσ {sg} ms" + ("" if p == "gallego" else ("\nz-score" if z else "\nsenza z"))
         for _, p, sg, z, _ in griglia]
for ax, (nome, g) in zip(axs, df.groupby("sessione", sort=False)):
    palette.style_axes(ax)
    g = g.set_index("combinazione").loc[[c[0] for c in griglia]]
    x = np.arange(len(g))
    cols = [COL[(p, z)] for p, z in zip(g.pipeline, g.zscore)]
    ax.bar(x, g.k_pa, color=cols, width=0.7,
           edgecolor=[palette.INK if c in ATTESI else "none" for c in g.index], linewidth=1.4)
    for xi, (k, kn) in enumerate(zip(g.k_pa, g.k_pa_su_N)):
        ax.annotate(f"{k}\n{virgola(100 * kn)}%", (xi, k), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=7.5, color=palette.INK2)
    ax.axhline(1, color=palette.NEUTRAL, lw=1, ls="--")
    ax.set_ylabel(f"{nome}: k_PA", fontsize=9, color=palette.INK2)
    ax.set_title(f"{nome} (N = {int(g.N.iloc[0])}): k_PA da {int(g.k_pa.min())} a {int(g.k_pa.max())}",
                 fontsize=9.5, color=palette.INK, loc="left")
axs[-1].set_xticks(np.arange(len(griglia)))
axs[-1].set_xticklabels(etich, fontsize=7.5)
axs[0].set_ylim(0, df.k_pa.max() * 1.3)
fig.suptitle("R8 · Parallel Analysis (circular shift, 200 surrogati) al variare del preprocessing — "
             f"{'esistenza robusta' if robusta else 'esistenza NON robusta'}\n"
             "bordo nero = combinazioni dello Step 2 (controllo); tratteggio = k_PA = 1; sopra le barre k_PA e k_PA/N",
             fontsize=10, color=palette.INK)
fig.tight_layout()
fig.savefig(OUT / "step8_sigma.png", dpi=200, bbox_inches="tight")
log("figura salvata")


# 4 · quota condivisa della slide 5 (FA, K per cross-validation)
def zscore(X):
    return (X - X.mean(0)) / X.std(0)


def quota(counts, sessione, bins):
    out = []
    X = np.asarray(counts, float)
    for sigma in (0, 20, 50, 100):
        if bins == "legacy" and sigma not in QUOTA_LEGACY_02:
            continue
        Z = zscore(X if sigma == 0 else soglia.liscia(X, sigma))
        gr = GRIGLIA_GREZZI if sigma == 0 else GRIGLIA_SMUSSATI
        cv = soglia.fa_cv(Z, gr, n_jobs=6)
        K = gr[int(np.argmax(cv))]
        f = soglia.fa_fit(Z, K)
        r = dict(sessione=sessione, bins=bins, sigma_ms=sigma, K_star=K, K_al_bordo=K == gr[-1],
                 quota_canale_mediana=100 * float(np.median(soglia.quota_canali(f))),
                 quota_popolazione=100 * soglia.quota_popolazione(f), dim95=soglia.dim_condivisa(f),
                 PR_condiviso=soglia.participation_ratio(soglia.autovalori_condivisi(f)))
        log(f"quota {sessione} {bins} σ {sigma:3d}: K* {K}, quota per canale mediana {r['quota_canale_mediana']:.1f}%")
        out.append(r)
    return out


rq = []
for nome, s in sess.items():
    rq += quota(s.counts, nome, "falcon")
sl = io.load_session(soglia.DATA / "sub-HumanPitt-held-in-calib" /
                     f"sub-HumanPitt-held-in-calib_ses-{soglia.SESSIONI['S1']}.nwb", bins="legacy")
rq += quota(sl.spikes[:, io.active_units(sl, min_hz=0.5)], "S1", "legacy")
dq = pd.DataFrame(rq)
dq.to_csv(OUT / "step8_quota.csv", index=False)
for r in dq.to_dict("records"):
    results.log_run({k: float(r[k]) for k in ("K_star", "K_al_bordo", "quota_canale_mediana", "quota_popolazione",
                                              "dim95", "PR_condiviso")},
                    method="FA", session=soglia.CHIAVI[r["sessione"]], bins=r["bins"],
                    condition=f"8_sigma_quota_s{r['sigma_ms']}", seed=0, **KEYS)
leg = dq[dq.bins == "legacy"].set_index("sigma_ms").quota_canale_mediana
ctrl_q = {s: round(float(leg[s]), 1) == v for s, v in QUOTA_LEGACY_02.items()}
log(f"controllo quota legacy S1: {dict(leg.round(1))} contro {QUOTA_LEGACY_02}: {ctrl_q}")

# 5 · md
md = ["# Fase 2 · R8 · Parallel Analysis al variare del preprocessing", "",
      f"Commit {results.code_version()[0]}. Regole: docs/soglia/regole_decisione.md (commit 1aa7c5d). Circular shift, "
      f"{N_SURR} surrogati, seme 0 per ogni combinazione; k_PA = primi autovalori consecutivi sopra il 95° percentile.",
      "", "Controllo: 02 con σ = 50 ms e z-score = 19 / 17 / 15, Gallego con σ = 50 ms = 11 / 9 / 11: riprodotti.", "",
      "| Sessione | " + " | ".join(e.replace("\n", " ") for e in etich) + " |",
      "| --- | " + " | ".join("---" for _ in griglia) + " |"]
for nome, g in df.groupby("sessione", sort=False):
    g = g.set_index("combinazione").loc[[c[0] for c in griglia]]
    md.append(f"| {nome} (N = {int(g.N.iloc[0])}) | " +
              " | ".join(f"{k} ({virgola(100 * kn)}%)" for k, kn in zip(g.k_pa, g.k_pa_su_N)) + " |")
md += ["", "Intervallo min-max sulla griglia, per sessione (k_PA; k_PA/N):", ""]
for nome, r in interv.iterrows():
    md.append(f"- {nome}: {int(r.k_min)}-{int(r.k_max)}; {virgola(100 * r.kN_min)}-{virgola(100 * r.kN_max)}%")
md += ["", f"**R8**: {'esistenza robusta' if robusta else 'esistenza NON robusta'} (k_PA ≥ 1 in "
       f"{int((df.k_pa >= 1).sum())} combinazioni su {len(df)}).", "",
       "## Quota condivisa per canale (FA, K per cross-validation), per la slide 5", "",
       "Come nel par. 9.5 del notebook 02. Senza verdetto.", "",
       "| Sessione | bin | σ (ms) | K* | quota per canale, mediana | quota di popolazione | dimensioni per il 95% |",
       "| --- | --- | --- | --- | --- | --- | --- |"]
for r in dq.to_dict("records"):
    md.append(f"| {r['sessione']} | {r['bins']} | {'conteggi' if r['sigma_ms'] == 0 else r['sigma_ms']} | "
              f"{r['K_star']}{' (bordo)' if r['K_al_bordo'] else ''} | {virgola(r['quota_canale_mediana'])}% | "
              f"{virgola(r['quota_popolazione'])}% | {r['dim95']} |")
md += ["", "Controllo con i bin legacy (S1) contro il notebook 02 (3,8% e 16,7%): " +
       ", ".join(f"σ {s}: {virgola(float(leg[s]))}% ({'riprodotto' if ok else 'NON riprodotto'})"
                 for s, ok in ctrl_q.items()) + "."]
(OUT / "step8_sigma.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
log("fine")

"""Fase 2, R10 (soglia): nullo TME per la struttura non lineare; vantaggio di Isomap sul singolo trial con i bin di FALCON.

Regole in docs/soglia/regole_decisione.md (commit 1aa7c5d), precisazioni P3, P4, P5.

A · Singolo trial (aggiorna +3,6 e −9,6 della slide 8): pipeline del notebook 03 (io.smooth_rates σ = 50 ms, z-score,
    PCA a 25 stimata sui bin delle fasi di movimento, un bin ogni 5, Isomap con k = 10), dati contro 5 gemelli a fasi
    casuali (semi 0-4), d = 1..15. Controllo: con i bin legacy in S1 deve tornare +3,6 (dati) e −9,6 (media dei
    gemelli) a d = 3, come nel notebook 03.
B · Nullo TME (R10): tensore delle medie per condizione dello Step 4b (8 fasi × trial dispari/pari, finestre di 1 s
    dall'inizio della fase, gaussiana 50 ms, z-score), T = 50 × N × C = 16, confrontato con la PSTH della replica.
    TME di tipo TNC (src/tesi_h1/tme.py, porting del codice MATLAB ufficiale). Validazione (P3): covarianze
    marginali attese della distribuzione adattata contro quelle dei dati, errore relativo di Frobenius < 5% in tutti e
    tre i modi; si riportano anche l'errore della media dei 100 surrogati e quello mediano del singolo surrogato.
    Statistica: vantaggio Isomap − PCA a d = 3 (PCA a 25 dei punti, Isomap k = 10) sugli 800 punti, dati e 100
    surrogati (semi 0-99); p = (1 + #{surrogati ≥ dati}) / 101. Verdetto: "struttura non lineare oltre le marginali"
    se p < 0,05 in 3 sessioni su 3, "spiegata dalle marginali" se p ≥ 0,05 in 3 su 3, "misto" altrimenti;
    "inapplicabile" se la validazione fallisce.
Nota: il TME conserva per costruzione la covarianza tra neuroni, quindi lo spettro PCA: non testa la dimensionalità
lineare, solo ciò che va oltre le covarianze marginali.

Uscite: ~/tesi_h1_work/results/soglia/step10_tme.csv, step10_nullo.csv, step10_singolo.csv, step10_tme.md,
step10_tme.png, step10_isomap_singolo.png; i primi 5 surrogati per R9 in ~/tesi_h1_work/soglia_cache/fase2/;
righe nel registro (condition 10_tme_*).
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step10.py
"""
import pickle
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                # noqa: E402
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402
from sklearn.decomposition import PCA                                          # noqa: E402
from sklearn.preprocessing import StandardScaler                               # noqa: E402

from tesi_h1 import io, palette, results, soglia, soglia2, tme                 # noqa: E402

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = results.WORK / "soglia_cache" / "fase2"
CACHE.mkdir(parents=True, exist_ok=True)
N_SUR = 100
N_GEM = 5
D_STAT = 3
D_FIG = 10
ATTESO_LEGACY = {"dati": 3.6, "gemelli_media": -9.6, "gemelli_max": -5.3}   # notebook 03, par. 5.2 (d = 3)
KEYS = dict(esperimento="soglia", latent_dim=None, decoder=None, split="sessione", fold=None, k_shot=None, H_ms=None)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def virgola(x, nd=1, segno=False):
    s = f"{x:+.{nd}f}" if segno else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def nwb(sid):
    return soglia.DATA / "sub-HumanPitt-held-in-calib" / f"sub-HumanPitt-held-in-calib_ses-{sid}.nwb"


def singolo_trial(counts, fase):
    """Par. 5.2 del notebook 03: vantaggio di Isomap (punti) per d = 1..15, dati e gemelli."""
    Z = StandardScaler().fit_transform(io.smooth_rates(np.asarray(counts), sigma_ms=50).astype(float))
    mov = np.isin(fase, io.MOVEMENT_PHASES)
    bins_all = np.flatnonzero(mov)
    bins = bins_all[bins_all % soglia2.STEP == 0]
    Z25 = PCA(n_components=soglia2.K_PCA).fit(Z[bins_all]).transform(Z)
    ri, rp = soglia2.curve_rv(Z25[bins])
    gem = [soglia2.curve_rv(soglia2.fasi_casuali(Z25, g)[bins]) for g in range(N_GEM)]
    return 100 * (rp - ri), np.array([100 * (p - i) for i, p in gem]), len(bins)


# A0 · controllo con i bin legacy (S1)
sl = io.load_session(nwb(soglia.SESSIONI["S1"]), bins="legacy")
act = io.active_units(sl, min_hz=0.5)
fase_l = np.array([soglia.nome_base(p) for p in io.phase_per_bin(sl)], dtype=object)
adv_l, gem_l, n_l = singolo_trial(sl.spikes[:, act], fase_l)
legacy = {"dati": adv_l[D_STAT - 1], "gemelli_media": gem_l[:, D_STAT - 1].mean(),
          "gemelli_max": gem_l[:, D_STAT - 1].max()}
ctrl_legacy = {k: round(float(v), 1) == ATTESO_LEGACY[k] for k, v in legacy.items()}
log(f"controllo legacy S1 ({n_l} punti): " + ", ".join(f"{k} {v:+.2f} (atteso {ATTESO_LEGACY[k]:+.1f})"
                                                      for k, v in legacy.items()))
results.log_run({**{f"{k}_d3": float(v) for k, v in legacy.items()}, "riprodotto": float(all(ctrl_legacy.values())),
                 "n_punti": float(n_l)}, method="Isomap", session="S1_set_1", bins="legacy",
                condition="10_tme_singolo_controllo", seed=0, **KEYS)
del sl

righe, nulli, singolo = [], [], []
for nome, sid in soglia.SESSIONI.items():
    s = soglia.carica(nome)
    # A · singolo trial, bin di FALCON
    adv, gem, n_pt = singolo_trial(s.counts, s.fase)
    for d in range(1, soglia2.D_MAX + 1):
        singolo.append(dict(sessione=nome, d=d, dati=adv[d - 1], **{f"gemello{g}": gem[g, d - 1] for g in range(N_GEM)}))
    g3 = gem[:, D_STAT - 1]
    log(f"{nome} singolo trial ({n_pt} punti): dati {adv[D_STAT - 1]:+.2f}, gemelli media {g3.mean():+.2f} "
        f"[{g3.min():+.2f}, {g3.max():+.2f}]")
    results.log_run({"dati_d3": float(adv[D_STAT - 1]), "gemelli_media_d3": float(g3.mean()),
                     "gemelli_min_d3": float(g3.min()), "gemelli_max_d3": float(g3.max()),
                     "gemelli_sotto_dati_d3": float((g3 < adv[D_STAT - 1]).sum()), "n_punti": float(n_pt),
                     **{f"dati_d{d}": float(adv[d - 1]) for d in range(1, D_FIG + 1)},
                     **{f"gemelli_media_d{d}": float(gem[:, d - 1].mean()) for d in range(1, D_FIG + 1)}},
                    method="Isomap", session=s.chiave, bins="falcon", condition="10_tme_singolo", seed=0, **KEYS)

    # B · tensore delle medie per condizione e TME
    si = io.load_session(nwb(sid), bins="falcon")
    Zc = soglia2.pipeline_02_sigma(s.counts, 50)
    Zc = (Zc - Zc.mean(0)) / Zc.std(0)
    X, rip = soglia2.tensore_condizioni(Zc, io.phase_windows(si, win_s=1.0, align="start"))
    rif = pickle.load(open(soglia.REP / sid / "02_rep.pkl", "rb"))["arrays"]["PSTH"]
    diff = float(np.abs(soglia2.impila(X) - rif).max())
    if diff > 1e-6:
        sys.exit(f"{nome}: tensore delle medie diverso dalla PSTH della replica ({diff:.2e}): mi fermo")
    np.savez_compressed(CACHE / f"cond_{nome}.npz", X=X)
    sig, M = tme.marginali(X)
    me = tme.adatta(sig, M)
    sur = [tme.campiona(me, np.random.default_rng(seme)) for seme in range(N_SUR)]
    val = tme.validazione(me, sig, sur)
    valida = all(val[f"atteso_{m}"] < 0.05 for m in "TNC")
    log(f"{nome} TME {X.shape}: obiettivo {me.obiettivo_log:.1e}, iterazioni {me.iterazioni}, "
        + ", ".join(f"{k} {100 * v:.2f}%" for k, v in val.items()) + f" -> {'valida' if valida else 'NON valida'}")
    results.log_run({**{f"err_{k}": float(v) for k, v in val.items()}, "valida": float(valida),
                     "obiettivo_log": me.obiettivo_log, "costo_originale": tme.costo_originale(me),
                     "iterazioni": float(me.iterazioni), "convergenza": float(me.convergenza),
                     "T": float(X.shape[0]), "N": float(X.shape[1]), "C": float(X.shape[2]),
                     "ripetizioni_min": float(rip.min()), "ripetizioni_max": float(rip.max())},
                    method="TME", session=s.chiave, bins="falcon", condition="10_tme_validazione", seed=None, **KEYS)
    stat = soglia2.vantaggio_isomap(soglia2.pca25(soglia2.impila(X)), d=D_STAT)
    r = dict(sessione=nome, N=X.shape[1], T=X.shape[0], C=X.shape[2], valida=valida,
             obiettivo_log=me.obiettivo_log, **{f"err_{k}": v for k, v in val.items()}, stat_dati=stat,
             singolo_punti=n_pt, singolo_dati_d3=adv[D_STAT - 1], singolo_gemelli_media_d3=g3.mean(), singolo_gemelli_min_d3=g3.min(),
             singolo_gemelli_max_d3=g3.max())
    if valida:
        ns = np.array([soglia2.vantaggio_isomap(soglia2.pca25(soglia2.impila(Y)), d=D_STAT) for Y in sur])
        p = soglia2.p_permutazione(stat, ns)
        nulli += [dict(sessione=nome, seme=i, stat=v) for i, v in enumerate(ns)]
        r.update(nullo_mediana=float(np.median(ns)), nullo_p95=float(np.percentile(ns, 95)), nullo_min=float(ns.min()),
                 nullo_max=float(ns.max()), p=p, n_sur=N_SUR)
        np.savez_compressed(CACHE / f"tme_{nome}.npz", sur=np.stack(sur[:5]), semi=np.arange(5))
        log(f"{nome} TME: dati {stat:+.2f}, nullo mediana {np.median(ns):+.2f} [95° {np.percentile(ns, 95):+.2f}], "
            f"p {p:.3f}")
        results.log_run({"stat_dati": stat, "nullo_mediana": r["nullo_mediana"], "nullo_p95": r["nullo_p95"],
                         "nullo_min": r["nullo_min"], "nullo_max": r["nullo_max"], "p": p, "n_sur": float(N_SUR)},
                        method="Isomap", session=s.chiave, bins="falcon", condition="10_tme_isomap", seed=0, **KEYS)
    righe.append(r)
    del s, si, sur

df = pd.DataFrame(righe)
df.to_csv(OUT / "step10_tme.csv", index=False)
pd.DataFrame(nulli).to_csv(OUT / "step10_nullo.csv", index=False)
pd.DataFrame(singolo).to_csv(OUT / "step10_singolo.csv", index=False)
if not df.valida.all():
    verdetto, codice = "inapplicabile", np.nan
else:
    sotto = int((df.p < 0.05).sum())
    verdetto = {3: "struttura non lineare oltre le marginali", 0: "spiegata dalle marginali"}.get(sotto, "misto")
    codice = {3: 2.0, 0: 0.0}.get(sotto, 1.0)
results.log_run({"R10_codice": codice, "sessioni_valide": float(df.valida.sum()),
                 "sessioni_p_sotto_005": float((df.get("p", pd.Series(dtype=float)) < 0.05).sum())},
                method="Isomap", session=None, bins="falcon", condition="10_tme_R10", seed=None, **KEYS)
log(f"R10: {verdetto}")

# figure
nd = pd.DataFrame(nulli)
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
for ax, r in zip(axs, righe):
    palette.style_axes(ax)
    if r["valida"]:
        v = nd[nd.sessione == r["sessione"]].stat
        ax.hist(v, bins=20, color=palette.NEUTRAL, alpha=0.7, label=f"{N_SUR} surrogati TME")
        ax.axvline(r["nullo_p95"], color=palette.INK2, ls=":", lw=1, label="95° percentile del nullo")
        ttl = f"{r['sessione']}: dati {virgola(r['stat_dati'], segno=True)}, p = {virgola(r['p'], 3)}"
    else:
        ttl = f"{r['sessione']}: TME non validato"
    ax.axvline(r["stat_dati"], color=palette.color("Isomap"), lw=2.2, label="dati")
    ax.set_title(ttl, fontsize=9.5, color=palette.INK)
    ax.set_xlabel("vantaggio Isomap − PCA a d = 3 (punti)", fontsize=9, color=palette.INK2)
axs[0].set_ylabel("surrogati", fontsize=9, color=palette.INK2)
axs[0].legend(fontsize=7.5, frameon=False, loc="upper left")
fig.suptitle(f"R10 · Medie per condizione (16 × 50 bin) contro il nullo TME (tempo, neuroni, condizioni) — {verdetto}",
             fontsize=10.5, color=palette.INK)
fig.tight_layout()
fig.savefig(OUT / "step10_tme.png", dpi=200, bbox_inches="tight")

sd = pd.DataFrame(singolo)
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
for ax, (nome, g) in zip(axs, sd.groupby("sessione", sort=False)):
    palette.style_axes(ax)
    g = g[g.d <= D_FIG]
    for k in range(N_GEM):
        ax.plot(g.d, g[f"gemello{k}"], color=palette.NEUTRAL, lw=1, label="gemelli lineari e gaussiani (5)" if k == 0 else None)
    ax.plot(g.d, g.dati, "o-", color=palette.color("Isomap"), lw=2, ms=4, label="dati")
    ax.axhline(0, color=palette.INK2, lw=0.8)
    r3 = g[g.d == D_STAT].iloc[0]
    gm = r3[[f"gemello{k}" for k in range(N_GEM)]].astype(float)
    ax.set_title(f"{nome}: d = 3 dati {virgola(r3.dati, segno=True)}, gemelli {virgola(gm.mean(), segno=True)}",
                 fontsize=9.5, color=palette.INK)
    ax.set_xlabel("dimensioni d", fontsize=9, color=palette.INK2)
axs[0].set_ylabel("PCA − Isomap (punti percentuali)", fontsize=9, color=palette.INK2)
axs[0].legend(fontsize=7.5, frameon=False, loc="lower left")
fig.suptitle("Singolo trial, bin di FALCON: vantaggio di Isomap sulla PCA (sopra lo zero = Isomap meglio)",
             fontsize=10.5, color=palette.INK)
fig.tight_layout()
fig.savefig(OUT / "step10_isomap_singolo.png", dpi=200, bbox_inches="tight")
log("figure salvate")

# md
md = ["# Fase 2 · R10 · Nullo TME per la struttura non lineare", "",
      f"Commit {results.code_version()[0]}. Regole: docs/soglia/regole_decisione.md (commit 1aa7c5d), precisazioni "
      "P3-P5. TME: src/tesi_h1/tme.py, porting del codice MATLAB ufficiale (github.com/gamaleldin/TME), tipo TNC.", "",
      "**Nota.** Per costruzione il TME conserva la covarianza tra neuroni, quindi conserva anche lo spettro PCA. Per "
      "questo non serve a testare la dimensionalità lineare, ma solo ciò che va oltre le covarianze marginali. Qui si "
      "usa per la struttura non lineare della slide 8.", "",
      "## Validazione dei surrogati (errore relativo di Frobenius sulle covarianze marginali)", "",
      "| Sessione | T × N × C | attesa: tempo / neuroni / condizioni | media di 100 surrogati | singolo surrogato (mediana) | valida |",
      "| --- | --- | --- | --- | --- | --- |"]
for r in righe:
    md.append(f"| {r['sessione']} | {r['T']} × {r['N']} × {r['C']} | "
              + " / ".join(f"{virgola(100 * r[f'err_atteso_{m}'], 3)}%" for m in "TNC") + " | "
              + " / ".join(f"{virgola(100 * r[f'err_media_{m}'])}%" for m in "TNC") + " | "
              + " / ".join(f"{virgola(100 * r[f'err_singolo_{m}'])}%" for m in "TNC") + f" | {'sì' if r['valida'] else 'no'} |")
md += ["", "Il criterio del 5% (P3) si applica alle covarianze attese della distribuzione adattata. La media dei surrogati "
       "e il singolo surrogato si allontanano per il solo rumore di campionamento (i surrogati sono centrati sul tensore "
       "delle medie dei dati, M.TNC).", "",
       "## Statistica: vantaggio Isomap − PCA a d = 3 sulle medie per condizione", "",
       "| Sessione | dati | nullo TME: mediana [95° percentile; max] | p |", "| --- | --- | --- | --- |"]
for r in righe:
    if r["valida"]:
        md.append(f"| {r['sessione']} | {virgola(r['stat_dati'], segno=True)} | {virgola(r['nullo_mediana'], segno=True)} "
                  f"[{virgola(r['nullo_p95'], segno=True)}; {virgola(r['nullo_max'], segno=True)}] | {virgola(r['p'], 3)} |")
    else:
        md.append(f"| {r['sessione']} | {virgola(r['stat_dati'], segno=True)} | non calcolato (TME non validato) | — |")
md += ["", f"**R10**: {verdetto}.", "",
       "## Singolo trial con i bin di FALCON (aggiorna +3,6 e −9,6 della slide 8)", "",
       "| Sessione | punti | dati, d = 3 | gemelli, media [min, max] | gemelli sotto i dati |", "| --- | --- | --- | --- | --- |"]
for r in righe:
    sotto = int((sd[(sd.sessione == r["sessione"]) & (sd.d == D_STAT)][[f"gemello{k}" for k in range(N_GEM)]].values
                 < r["singolo_dati_d3"]).sum())
    md.append(f"| {r['sessione']} | {r['singolo_punti']} | {virgola(r['singolo_dati_d3'], segno=True)} | "
              f"{virgola(r['singolo_gemelli_media_d3'], segno=True)} [{virgola(r['singolo_gemelli_min_d3'], segno=True)}, "
              f"{virgola(r['singolo_gemelli_max_d3'], segno=True)}] | {sotto} su {N_GEM} |")
md += ["", f"Controllo con i bin legacy in S1 ({n_l} punti) contro il notebook 03: dati {virgola(legacy['dati'], 2, True)} "
       f"(atteso +3,6), gemelli media {virgola(legacy['gemelli_media'], 2, True)} (atteso −9,6), gemello migliore "
       f"{virgola(legacy['gemelli_max'], 2, True)} (atteso −5,3): "
       f"{'riprodotto' if all(ctrl_legacy.values()) else 'NON riprodotto'}."]
(OUT / "step10_tme.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
log("fine")

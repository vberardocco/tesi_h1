"""R9 · controlli per la dimensione intrinseca (passo 3), ANALISI A POSTERIORI: non cambia R9.

Regole scritte prima dei calcoli: docs/soglia/regole_r9_controlli.md (commit 067e8f5), con la modifica a posteriori
(opzione 1) scritta prima delle curve: decide solo il livello 0,167; il terzo livello è il massimo raggiungibile (0,58). Generatore e letture in
src/tesi_h1/soglia2.py; g calibrato da scripts/soglia_r9c_calibra.py (soglia_cache/r9c/calibrazione.json).
Dataset: H1 ingresso (a) in S1, S2, S5; i 5 gemelli di R9 per sessione; il controllo senza rumore (tassi attesi, al
g di ogni livello) e con rumore (Poisson) alle quote 0,167 / 0,45 / 0,58 (massimo raggiungibile); σ_lat 5 e 10 bin; 3 semi.
Curve: diradamento (m = 1, 2, 5, 10, 20, tutti gli sfasamenti), campionamento casuale (n come R9, 10 estrazioni),
Theiler (tutti i punti, w = 0-40 bin; gruppo = trial per H1 e gemelli). Stimatori TwoNN e MLE10.
Ogni stima finita va in soglia_cache/r9c/stime.jsonl: rilanciando lo script si riparte da lì.
Uscite: ~/tesi_h1_work/results/soglia/r9_controlli.csv, r9_controlli.md, r9_curve.png, r9_controlli_stime.csv;
righe nel registro (condition 9c_*).
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue PYTHONPATH=src python scripts/soglia_r9c_curve.py
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                # noqa: E402
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402

from tesi_h1 import palette, results, soglia, soglia2                          # noqa: E402

OUT = results.RESULTS / "soglia"
CACHE = results.WORK / "soglia_cache"
F2, RC = CACHE / "fase2", CACHE / "r9c"
STIME = RC / "stime.jsonl"
CAL = json.loads((RC / "calibrazione.json").read_text())
FREQ = F2 / "S1_freq_a.npy"
SESS = ("S1", "S2", "S5")
N_GEM, SEMI, SIGMI_LAT = 5, (0, 1, 2), (5, 10)
EMME = (1, 2, 5, 10, 20)
DOBLIU = (0, 1, 3, 5, 10, 20, 40)
STIM = ("TwoNN", "MLE10")
N_PROC = 6
KEYS = dict(esperimento="soglia", decoder=None, bins="falcon", split="sessione", fold=None, k_shot=None, H_ms=None)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def virgola(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


# --------------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------------
def datasets():
    """Elenco dei dataset: dict con id, tipo (h1, gemello, senza_rumore, rumore), sessione, livello, σ_lat, seme."""
    out = []
    for s in SESS:
        out.append(dict(id=f"h1_{s}", tipo="h1", sessione=s, quota=None, sigma_lat=None, seme=None))
        for g in range(N_GEM):
            out.append(dict(id=f"gem_{s}_{g}", tipo="gemello", sessione=s, quota=None, sigma_lat=None, seme=g))
    for sl in SIGMI_LAT:
        for q in soglia2.QUOTE_CONTROLLO:
            for seme in SEMI:
                for tipo in ("senza_rumore", "rumore"):
                    out.append(dict(id=f"{tipo}_q{q}_s{sl}_{seme}", tipo=tipo, sessione=None, quota=q, sigma_lat=sl,
                                    seme=seme))
    return out


def carica(ds):
    """Restituisce (X, gruppo, tempo) del dataset, in ordine temporale."""
    if ds["tipo"] in ("h1", "gemello"):
        f = F2 / (f"{ds['sessione']}_a.npy" if ds["tipo"] == "h1" else f"{ds['sessione']}_d{ds['seme']}.npy")
        X = np.load(f)
        gt = np.load(F2 / f"{ds['sessione']}_meta_mov.npy")
        return X, gt[0], gt[1]
    c = CAL[f"{ds['quota']}_{ds['sigma_lat']}"]
    gen = soglia2.genera_controllo(np.load(FREQ), c["g"], ds["seme"], sigma_lat=ds["sigma_lat"])
    X = soglia2.preprocessa_a(gen["tassi"] if ds["tipo"] == "senza_rumore" else gen["conteggi"])
    return X, np.zeros(len(X)), np.arange(len(X))


# --------------------------------------------------------------------------------------------
# Lavori
# --------------------------------------------------------------------------------------------
def lavori(ds):
    """Un lavoro = (curva, x): diradamento m, campionamento n, Theiler (tutti i w insieme)."""
    n_tot = 5507 if ds["tipo"] in ("senza_rumore", "rumore") else len(np.load(F2 / f"{ds['sessione']}_a.npy",
                                                                            mmap_mode="r"))
    out = [("diradamento", m) for m in EMME]
    out += [("casuale", n) for n in soglia2.valori_n(n_tot)]
    out += [("theiler", -1)]
    return out


def esegui(ds, curva, x):
    """Restituisce una lista di righe {id, curva, x, rip, stimatore, stima}."""
    X, gr, te = carica(ds)
    righe = []
    if curva == "diradamento":
        st = soglia2.stime_diradamento(X, x, STIM)
        for s in STIM:
            righe += [dict(id=ds["id"], curva=curva, x=x, rip=o, stimatore=s, stima=float(v)) for o, v in enumerate(st[s])]
    elif curva == "casuale":
        semi = [0] if x == len(X) else range(10)
        for j in semi:
            Xs = X[soglia2.estrazione(len(X), x, j)]
            for s in STIM:
                righe.append(dict(id=ds["id"], curva=curva, x=x, rip=j, stimatore=s, stima=soglia2.stima_id(Xs, s)))
    else:
        st = soglia2.stime_theiler(X, gr, te, list(DOBLIU))
        for w in DOBLIU:
            for s in STIM:
                righe.append(dict(id=ds["id"], curva=curva, x=w, rip=0, stimatore=s, stima=st[(w, s)]))
    return righe


def calcola():
    gia = set()
    if STIME.exists():
        for r in map(json.loads, STIME.read_text().splitlines()):
            gia.add((r["id"], r["curva"], -1 if r["curva"] == "theiler" else r["x"]))   # Theiler: un lavoro per tutti i w
    todo = [(ds, c, x) for ds in datasets() for c, x in lavori(ds) if (ds["id"], c, x) not in gia]
    log(f"lavori da fare: {len(todo)} (già fatti: {len(gia)})")
    with ProcessPoolExecutor(N_PROC) as ex, open(STIME, "a") as f:
        fut = {ex.submit(esegui, ds, c, x): (ds["id"], c, x) for ds, c, x in todo}
        for i, fu in enumerate(as_completed(fut), 1):
            for r in fu.result():
                f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                log(f"{i}/{len(todo)}")


# --------------------------------------------------------------------------------------------
# Riassunto, letture, figura
# --------------------------------------------------------------------------------------------
def riassunto():
    st = pd.DataFrame([json.loads(l) for l in STIME.read_text().splitlines()])
    meta = pd.DataFrame(datasets())
    st = st.merge(meta, on="id")
    st.to_csv(OUT / "r9_controlli_stime.csv", index=False)
    # mediane: per H1 e gemelli per dataset; per i controlli su ripetizioni e semi insieme
    st["gruppo"] = np.where(st.tipo.isin(["h1", "gemello"]), st.id, st.id.str.rsplit("_", n=1).str[0])   # senza il seme
    rias = (st.groupby(["gruppo", "tipo", "sessione", "quota", "sigma_lat", "curva", "x", "stimatore"], dropna=False)
            .stima.agg(mediana="median", minimo="min", massimo="max", n="size").reset_index())
    rias.to_csv(OUT / "r9_controlli.csv", index=False)
    return st, rias


def M(rias, gruppo, stim, m):
    r = rias[(rias.gruppo == gruppo) & (rias.stimatore == stim) & (rias.curva == "diradamento") & (rias.x == m)]
    return float(r.mediana.iloc[0])


def letture(rias):
    L, tab = {}, []
    for stim in STIM:
        def lett(gr):
            m10, m20 = M(rias, gr, stim, 10), M(rias, gr, stim, 20)
            return dict(M10=m10, M20=m20, **soglia2.lettura_diradamento(m10, m20, 6))
        sens = {(q, sl): lett(f"senza_rumore_q{q}_s{sl}") for sl in SIGMI_LAT for q in soglia2.QUOTE_CONTROLLO}
        ctrl = {(q, sl): lett(f"rumore_q{q}_s{sl}") for sl in SIGMI_LAT for q in soglia2.QUOTE_CONTROLLO}
        h1 = {s: lett(f"h1_{s}") for s in SESS}
        sens_ok = all(sens[(0.167, sl)]["stabile"] and sens[(0.167, sl)]["intorno"] for sl in SIGMI_LAT)
        c167 = [ctrl[(0.167, sl)] for sl in SIGMI_LAT]
        ctrl_ok = all(v["stabile"] and v["intorno"] for v in c167)
        h1_ok = any(v["stabile"] and v["intorno"] for v in h1.values())
        frase = "A" if ctrl_ok and not h1_ok else ("B" if not ctrl_ok else "altro")
        L[stim] = dict(sensibilita=sens_ok, frase=frase, sens=sens, ctrl=ctrl, h1=h1)
        for k, v in sens.items():
            tab.append(dict(stimatore=stim, dataset=f"senza rumore, g di q {k[0]}, σ_lat {k[1]}", **v))
        for k, v in ctrl.items():
            tab.append(dict(stimatore=stim, dataset=f"rumore, quota {k[0]}, σ_lat {k[1]}", **v))
        for k, v in h1.items():
            tab.append(dict(stimatore=stim, dataset=f"H1 {k}", **v))
    return L, pd.DataFrame(tab)


def figura(rias):
    CUR = (("diradamento", "un bin ogni m"), ("casuale", "punti estratti n"), ("theiler", "finestra di Theiler w (bin)"))
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5), sharey="row")
    col_s = dict(zip(SESS, (palette.CAT[0], palette.CAT[1], palette.CAT[2])))
    col_q = dict(zip(soglia2.QUOTE_CONTROLLO, (palette.CAT[3], palette.CAT[4], palette.CAT[6])))
    for i, stim in enumerate(STIM):
        for j, (cur, xl) in enumerate(CUR):
            ax = axs[i, j]
            r = rias[(rias.stimatore == stim) & (rias.curva == cur)]
            gem = r[r.tipo == "gemello"].groupby("x").mediana.agg(["min", "max"])
            xs = lambda x: np.where(np.asarray(x) == 0, 0.5, x) if cur == "theiler" else np.asarray(x)   # noqa: E731
            ax.fill_between(xs(gem.index), gem["min"], gem["max"], color=palette.GRID, label="gemelli (3 sessioni)")
            for s in SESS:
                g = r[r.gruppo == f"h1_{s}"].sort_values("x")
                ax.plot(xs(g.x), g.mediana, "o-", color=col_s[s], lw=1.8, ms=4, label=f"H1 {s}")
            for sl, ls in zip(SIGMI_LAT, ("-", ":")):
                g = r[r.gruppo == f"senza_rumore_q0.167_s{sl}"].sort_values("x")
                ax.plot(xs(g.x), g.mediana, ls, color=palette.INK, lw=1.2, label=f"senza rumore (g di 0,167), σ_lat {sl}")
                for q in soglia2.QUOTE_CONTROLLO:
                    g = r[r.gruppo == f"rumore_q{q}_s{sl}"].sort_values("x")
                    ax.plot(xs(g.x), g.mediana, ls, color=col_q[q], lw=1.4,
                            label=f"controllo quota {virgola(q, 3 if q == 0.167 else 2)}, σ_lat {sl}")
            ax.axhline(6, color=palette.INK2, ls="--", lw=1, label="d = 6")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(xl + (" (0 a sinistra)" if cur == "theiler" else ""), fontsize=9, color=palette.INK)
            if j == 0:
                ax.set_ylabel(f"{stim} (mediana)", fontsize=9, color=palette.INK)
            palette.style_axes(ax)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("R9 · controlli A POSTERIORI (non cambiano R9): dimensione intrinseca stimata su H1 (a), gemelli e "
                 "generatore con d = 6", fontsize=10.5, color=palette.INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    fig.savefig(OUT / "r9_curve.png", dpi=200, bbox_inches="tight")


def main():
    calcola()
    st, rias = riassunto()
    L, tab = letture(rias)
    figura(rias)
    log("figura salvata")
    # H1 contro gemelli, per ogni punto delle curve
    hg = []
    for s in SESS:
        for (cur, x, stim), g in rias[rias.gruppo == f"h1_{s}"].groupby(["curva", "x", "stimatore"]):
            gm = rias[(rias.tipo == "gemello") & (rias.sessione == s) & (rias.curva == cur) & (rias.x == x)
                      & (rias.stimatore == stim)].mediana
            v = float(g.mediana.iloc[0])
            hg.append(dict(sessione=s, curva=cur, x=x, stimatore=stim, h1=v, gem_min=gm.min(), gem_max=gm.max(),
                           dentro=bool(gm.min() <= v <= gm.max())))
    hg = pd.DataFrame(hg)
    hg.to_csv(OUT / "r9_controlli_h1_gemelli.csv", index=False)
    frasi = {s: L[s]["frase"] for s in STIM}
    frase = frasi["TwoNN"] if len(set(frasi.values())) == 1 else "per stimatore: " + ", ".join(
        f"{s} {f}" for s, f in frasi.items())
    sens_ok = all(L[s]["sensibilita"] for s in STIM)
    # registro
    for _, r in tab.iterrows():
        results.log_run(dict(M10=r.M10, M20=r.M20, stabile=float(r.stabile), intorno_6=float(r.intorno)),
                        method=r.stimatore, latent_dim=None, session=None, condition=f"9c_{r.dataset}", seed=None,
                        **KEYS)
    results.log_run({"sensibilita_ok": float(sens_ok), "frase_A": float(frase == "A"), "frase_B": float(frase == "B"),
                     "h1_dentro_gemelli_quota": float(hg.dentro.mean()), "minuti": (time.time() - T0) / 60},
                    method="TwoNN+MLE10", latent_dim=None, session=None, condition="9c_verdetto", seed=None, **KEYS)
    # md
    cal = "; ".join(f"quota {virgola(c['quota'], 3)}, σ_lat {c['sigma_lat']}: g = {c['g']:.3f}, FA {virgola(c['quota_fa'], 3)}"
                    for c in CAL.values())
    fr = np.load(FREQ)
    qv = {k: np.median([soglia2.quota_vera(soglia2.genera_controllo(fr, c["g"], sm, sigma_lat=c["sigma_lat"]))
                        for sm in SEMI]) for k, c in CAL.items()}
    md = ["# R9 · Controlli per la dimensione intrinseca — ANALISI A POSTERIORI", "",
          f"Commit {results.code_version()[0]}. Regole: docs/soglia/regole_r9_controlli.md (commit 067e8f5, prima dei "
          "calcoli; modifica a posteriori \"opzione 1\" prima delle curve: decide solo il livello 0,167, il terzo livello è "
          "il massimo raggiungibile 0,58 al posto di 0,65, T2 sulle mediane dei semi). Non cambia R9: la previsione P2, che abbiamo derivato da Altan 2021, non è confermata in nessuna "
          "delle 15 celle (5 stimatori × 3 sessioni).", "",
          f"Calibrazione (seme 0): {cal}.", "",
          "Quota vera del generatore (var del tasso atteso smussato / var dei conteggi smussati, mediana sui canali, "
          "mediana sui 3 semi): " + "; ".join(f"quota {virgola(CAL[k]['quota'], 3)}, σ_lat {CAL[k]['sigma_lat']}: "
                                              f"{virgola(v, 3)}" for k, v in qv.items()) + ".", "",
          f"**Sensibilità** (controllo senza rumore al g del livello 0,167, stabile e intorno a 6 per TwoNN e MLE10, "
          "entrambi i σ_lat): "
          f"{'sì' if sens_ok else 'NO'}.", "",
          f"**Frase**: {frase}.", "",
          "## Letture (diradamento, mediane a m = 10 e m = 20)", "",
          "| stimatore | dataset | M10 | M20 | stabile | intorno a 6 |", "|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        md.append(f"| {r.stimatore} | {r.dataset} | {virgola(r.M10, 2)} | {virgola(r.M20, 2)} | "
                  f"{'sì' if r.stabile else 'no'} | {'sì' if r.intorno else 'no'} |")
    md += ["", "## Curve (mediana [min, max])", ""]
    for cur in ("diradamento", "casuale", "theiler"):
        md += [f"### {cur}", "", "| stimatore | dataset | " + " | ".join(
            str(x) for x in sorted(rias[rias.curva == cur].x.unique())) + " |", "|---|---|" + "---|" * rias[
            rias.curva == cur].x.nunique()]
        for (stim, gr), g in rias[rias.curva == cur].groupby(["stimatore", "gruppo"]):
            if gr.startswith("gem_"):
                continue
            g = g.set_index("x").sort_index()
            md.append(f"| {stim} | {gr} | " + " | ".join(
                f"{virgola(r.mediana)} [{virgola(r.minimo)}, {virgola(r.massimo)}]" for _, r in g.iterrows()) + " |")
        md.append("")
    md += ["## H1 contro gemelli (mediana di H1 dentro [min, max] dei 5 gemelli)", "",
           f"Dentro in {int(hg.dentro.sum())} punti su {len(hg)}. Dettaglio: r9_controlli_h1_gemelli.csv.", ""]
    for (cur, stim), g in hg.groupby(["curva", "stimatore"]):
        md.append(f"- {stim}, {cur}: " + "; ".join(
            f"{s} " + ", ".join(f"{x}:{'d' if d else 'F'}" for x, d in zip(gg.x, gg.dentro)) for s, gg in g.groupby("sessione"))
            + " (d = dentro, F = fuori)")
    md += ["", f"Tempo totale di questo lancio: {(time.time() - T0) / 60:.1f} min. Uscite: r9_controlli.csv, "
           "r9_controlli_stime.csv, r9_controlli_h1_gemelli.csv, r9_curve.png."]
    (OUT / "r9_controlli.md").write_text("\n".join(md) + "\n")
    log(f"sensibilità {'ok' if sens_ok else 'NO'}; frase {frase}")


if __name__ == "__main__":
    main()

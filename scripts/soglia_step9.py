"""Fase 2, R9 (soglia): stimatori di dimensione intrinseca alla Altan et al. 2021.

Regole in docs/soglia/regole_decisione.md (commit 1aa7c5d), precisazioni P1, P2, P6, P7.
Ingressi per sessione (bin di FALCON):
  (a) pipeline del notebook 02 (gaussiana 50 ms, z-score), tutti i canali attivi, bin delle fasi di movimento;
  (b) latenti GPFA F_GP12["tutti"] della replica (25 dimensioni), stessi bin;
  (c) medie per condizione: il tensore 50 × N × 16 di R10 impilato (800 punti × N);
  (d) 5 gemelli a fasi casuali di tutta la sessione (a), semi 0-4, stessi bin;
  (e) i primi 5 surrogati TME di R10 (semi 0-4), impilati come (c). Solo se R10 li ha validati.
Stimatori (skdim 0.5.0): TwoNN, MLE di Levina-Bickel con k = 10 e 20, correlation dimension, DANCo.
Campionamento: n ∈ {500, 1000, 2000, 5000, tutti} (solo i valori sotto il numero di punti, più tutti), 10 estrazioni
(semi 0-9) per n; con tutti i punti una stima.
Criteri (P2): stabile = |med(tutti) − med(n_min)| / med(n_min) < 20% e IQR < 20% della mediana a ogni n con 10
estrazioni da n_min (1000; 500 per (c), P1); distinguibile = dati con tutti i punti fuori da [min, max] dei 5 gemelli.
Previsione P2 (derivata da Altan 2021; la griglia stimatore × sessione è nostra) per stimatore e sessione: (a) instabile
e non distinguibile, (b) e (c) stabili. "confermata" se torna in tutte le celle, altrimenti "non confermata".
Calcolo: processi paralleli (N_PROC); prima i quattro stimatori veloci, poi DANCo con le estrazioni 0-4 (e tutti i
punti), poi 5-9 solo se il tempo previsto del blocco resta sotto 2 ore (P7). Ogni stima finita è scritta subito in
~/tesi_h1_work/soglia_cache/fase2/step9_stime.jsonl: rilanciando lo script si riparte da lì.

Uscite: ~/tesi_h1_work/results/soglia/step9_iddim.csv (riassunto per n), step9_criteri.csv, step9_stime.csv (tutte
le stime), step9_iddim.md, step9_iddim.png; righe nel registro (condition 9_iddim_*).
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue PYTHONPATH=~/tesi_h1_git/src \
     python scripts/soglia_step9.py
"""
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                # noqa: E402
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402

from tesi_h1 import palette, results, soglia, soglia2                          # noqa: E402

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = results.WORK / "soglia_cache" / "fase2"
STIME = CACHE / "step9_stime.jsonl"
INIZIO = CACHE / "step9_inizio.json"
N_PROC = 6
LIMITE_S = 2 * 3600
VELOCI = ("TwoNN", "MLE10", "MLE20", "CorrInt")
N_GEM = 5
NOMI_ING = {"a": "(a) singolo trial, canali", "b": "(b) latenti GPFA", "c": "(c) medie per condizione",
            "d": "(d) gemelli di (a)", "e": "(e) surrogati TME di (c)"}
KEYS = dict(esperimento="soglia", decoder=None, bins="falcon", split="sessione", fold=None, k_shot=None, H_ms=None)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def virgola(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def prepara():
    """Salva gli ingressi in .npy (una volta sola) e restituisce {(sessione, ingresso, replica): percorso}."""
    ing = {}
    for nome, sid in soglia.SESSIONI.items():
        file_ing = {k: CACHE / f"{nome}_{k}.npy" for k in ["a", "b", "c"] + [f"d{g}" for g in range(N_GEM)]}
        tme_npz = CACHE / f"tme_{nome}.npz"
        if tme_npz.exists():
            file_ing.update({f"e{g}": CACHE / f"{nome}_e{g}.npy" for g in range(N_GEM)})
        if not all(p.exists() for p in file_ing.values()):
            s = soglia.carica(nome)
            mov = np.isin(s.fase, soglia.FASI_MOVIMENTO)
            Z = soglia.pipeline_02(s.counts)
            Z = (Z - Z.mean(0)) / Z.std(0)
            np.save(file_ing["a"], Z[mov])
            for g in range(N_GEM):
                np.save(file_ing[f"d{g}"], soglia2.fasi_casuali(Z, g)[mov])
            F = pickle.load(open(soglia.REP / sid / "04_rep.pkl", "rb"))["dicts"]["F_GP12"]["tutti"]
            if len(F) != len(Z):
                raise ValueError(f"{nome}: latenti GPFA {F.shape} e dati {Z.shape} di lunghezza diversa")
            np.save(file_ing["b"], np.asarray(F, float)[mov])
            del F
            cond = CACHE / f"cond_{nome}.npz"
            if not cond.exists():
                raise FileNotFoundError(f"{cond}: manca l'uscita di R10 (scripts/soglia_step10.py)")
            np.save(file_ing["c"], soglia2.impila(np.load(cond)["X"]))
            if tme_npz.exists():                                    # solo se R10 ha validato il TME
                t = np.load(tme_npz)
                for g in range(N_GEM):
                    np.save(file_ing[f"e{g}"], soglia2.impila(t["sur"][g]))
            log(f"{nome}: ingressi salvati ({int(mov.sum())} bin di movimento, {Z.shape[1]} canali)")
        for k, p in file_ing.items():
            ing[(nome, k[0], int(k[1:]) if len(k) > 1 else 0)] = p
    return ing


def lavori(ing, stimatori, semi):
    out = []
    for (nome, k, rep), p in ing.items():
        n_tot = len(np.load(p, mmap_mode="r"))
        for n in soglia2.valori_n(n_tot):
            for j in ([0] if n == n_tot else semi):
                if n == n_tot and 0 not in semi:
                    continue
                out.append(dict(sessione=nome, ingresso=k, replica=rep, n=n, n_tot=n_tot, seme=j, percorso=str(p),
                                stimatori=list(stimatori)))
    return sorted(out, key=lambda x: -x["n"] * np.load(x["percorso"], mmap_mode="r").shape[1])


def chiave(r, stim):
    return (r["sessione"], r["ingresso"], r["replica"], int(r["n"]), int(r["seme"]), stim)


def fatti():
    if not STIME.exists():
        return {}
    out = {}
    for riga in STIME.read_text().splitlines():
        r = json.loads(riga)
        out[chiave(r, r["stimatore"])] = r
    return out


def esegui(jobs, gia):
    todo = []
    for jb in jobs:
        manca = [s for s in jb["stimatori"] if chiave(jb, s) not in gia]
        if manca:
            todo.append({**jb, "stimatori": manca})
    if not todo:
        return 0.0
    t = time.time()
    with ProcessPoolExecutor(max_workers=N_PROC) as ex, open(STIME, "a") as f:
        fut = {ex.submit(soglia2.stime_job, jb["percorso"], jb["n"], jb["seme"], tuple(jb["stimatori"])): jb
               for jb in todo}
        for i, fu in enumerate(as_completed(fut), 1):
            jb = fut[fu]
            for stim, v, sec in fu.result():
                r = {k: jb[k] for k in ("sessione", "ingresso", "replica", "n", "n_tot", "seme")}
                r.update(stimatore=stim, stima=v, secondi=sec)
                f.write(json.dumps(r) + "\n")
                f.flush()
                gia[chiave(r, stim)] = r
            if i % 50 == 0 or i == len(todo):
                log(f"  {i}/{len(todo)} lavori finiti")
    return time.time() - t


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    if not INIZIO.exists():
        INIZIO.write_text(json.dumps({"inizio": time.time()}))
    inizio = json.loads(INIZIO.read_text())["inizio"]
    ing = prepara()
    gia = fatti()
    log(f"ingressi: {len(ing)}; stime già fatte: {len(gia)}")

    # 1 · stimatori veloci
    dt = esegui(lavori(ing, VELOCI, range(10)), gia)
    log(f"stimatori veloci: {dt / 60:.1f} min")
    # 2 · DANCo, estrazioni 0-4 (e tutti i punti)
    dt = esegui(lavori(ing, ("DANCo",), range(5)), gia)
    log(f"DANCo, estrazioni 0-4: {dt / 60:.1f} min")
    # 3 · DANCo, estrazioni 5-9 se il blocco resta sotto 2 ore (P7)
    resto = lavori(ing, ("DANCo",), range(5, 10))
    sec = {}
    for r in gia.values():
        if r["stimatore"] == "DANCo":
            sec.setdefault((r["ingresso"], r["n"], r["n_tot"]), []).append(r["secondi"])
    costo = sum(np.mean(sec.get((jb["ingresso"], jb["n"], jb["n_tot"]), [60])) for jb in resto
                if chiave(jb, "DANCo") not in gia)
    previsto = (time.time() - inizio) + costo / N_PROC
    estrazioni_danco = 10
    if previsto > LIMITE_S:
        estrazioni_danco = 5
        log(f"DANCo: tempo previsto del blocco {previsto / 60:.0f} min > 120: mi fermo a 5 estrazioni (P7)")
    else:
        log(f"DANCo: tempo previsto del blocco {previsto / 60:.0f} min: faccio le estrazioni 5-9")
        dt = esegui(resto, gia)
        log(f"DANCo, estrazioni 5-9: {dt / 60:.1f} min")
    durata_blocco = time.time() - inizio

    # 4 · riassunti e criteri
    st = pd.DataFrame(list(gia.values()))
    st = st[~((st.stimatore == "DANCo") & (st.seme >= estrazioni_danco))]
    st.sort_values(["sessione", "ingresso", "replica", "stimatore", "n", "seme"]).to_csv(OUT / "step9_stime.csv",
                                                                                         index=False)
    rias = (st.groupby(["sessione", "ingresso", "replica", "stimatore", "n", "n_tot"]).stima
            .agg(mediana="median", q25=lambda v: np.percentile(v, 25), q75=lambda v: np.percentile(v, 75),
                 minimo="min", massimo="max", n_estr="count").reset_index())
    rias.to_csv(OUT / "step9_iddim.csv", index=False)
    stimatori = list(soglia2.STIMATORI)

    def per_n(nome, k, rep, stim):
        g = st[(st.sessione == nome) & (st.ingresso == k) & (st.replica == rep) & (st.stimatore == stim)]
        return {int(n): v.stima.to_numpy() for n, v in g.groupby("n")}

    crit = []
    for nome in soglia.SESSIONI:
        for stim in stimatori:
            pa, pb, pc = (per_n(nome, k, 0, stim) for k in "abc")
            if not (pa and pb and pc):
                continue
            sa, sb, sc = soglia2.stabilita(pa, 1000), soglia2.stabilita(pb, 1000), soglia2.stabilita(pc, 500)
            ga = [per_n(nome, "d", g, stim) for g in range(N_GEM)]
            ge = [per_n(nome, "e", g, stim) for g in range(N_GEM)]
            ta = [float(x[max(x)][0]) for x in ga]
            te = [float(x[max(x)][0]) for x in ge if x]
            va, vc = float(pa[max(pa)][0]), float(pc[max(pc)][0])
            da = soglia2.distinguibile(va, ta)
            dc = soglia2.distinguibile(vc, te) if te else np.nan
            prev = soglia2.previsione_altan(sa["stabile"], da, sb["stabile"], sc["stabile"])
            crit.append(dict(sessione=nome, stimatore=stim, a_tutti=va, a_cambio=sa["cambio"], a_iqr_max=sa["iqr_max"],
                             a_stabile=sa["stabile"], gemelli_min=min(ta), gemelli_max=max(ta), a_distinguibile=da,
                             gemelli_stabili=sum(soglia2.stabilita(x, 1000)["stabile"] for x in ga),
                             b_tutti=float(pb[max(pb)][0]), b_cambio=sb["cambio"], b_iqr_max=sb["iqr_max"],
                             b_stabile=sb["stabile"], c_tutti=vc, c_cambio=sc["cambio"], c_iqr_max=sc["iqr_max"],
                             c_stabile=sc["stabile"], tme_min=min(te) if te else np.nan,
                             tme_max=max(te) if te else np.nan, c_distinguibile_tme=dc, previsione_altan=prev,
                             estrazioni=estrazioni_danco if stim == "DANCo" else 10))
    cr = pd.DataFrame(crit)
    cr.to_csv(OUT / "step9_criteri.csv", index=False)
    replica = bool(cr.previsione_altan.all())
    verdetto = "previsione P2 confermata" if replica else "previsione P2 non confermata"
    log(f"R9: {verdetto} ({int(cr.previsione_altan.sum())} celle su {len(cr)})")

    # registro: una riga per (sessione, ingresso, stimatore) e una per i criteri
    for nome in soglia.SESSIONI:
        for stim in stimatori:
            for k in "abcde":
                g = rias[(rias.sessione == nome) & (rias.ingresso == k) & (rias.stimatore == stim)]
                if g.empty:
                    continue
                m = {}
                for rep, gg in g.groupby("replica"):
                    suff = f"_r{rep}" if k in "de" else ""
                    for _, r in gg.iterrows():
                        tag = "tutti" if r.n == r.n_tot else f"n{int(r.n)}"
                        m[f"mediana_{tag}{suff}"] = float(r.mediana)
                        if r.n_estr > 1:
                            m[f"iqr_{tag}{suff}"] = float(r.q75 - r.q25)
                m["n_tot"] = float(g.n_tot.iloc[0])
                dim = np.load(ing[(nome, k, 0)], mmap_mode="r").shape[1]
                results.log_run(m, method=stim, latent_dim=int(dim), session=soglia.CHIAVI[nome],
                                condition=f"9_iddim_{k}", seed=None, **KEYS)
    for r in cr.to_dict("records"):
        results.log_run({k: float(v) for k, v in r.items() if k not in ("sessione", "stimatore")},
                        method=r["stimatore"], latent_dim=None, session=soglia.CHIAVI[r["sessione"]],
                        condition="9_iddim_criteri", seed=None, **KEYS)
    results.log_run({"R9_replica_altan": float(replica), "celle_ok": float(cr.previsione_altan.sum()),
                     "celle": float(len(cr)), "estrazioni_danco": float(estrazioni_danco),
                     "minuti_blocco": durata_blocco / 60},
                    method=None, latent_dim=None, session=None, condition="9_iddim_R9", seed=None, **KEYS)

    # 5 · figura: righe = stimatori, colonne = ingressi (a), (b), (c); colore = sessione
    COLS = dict(zip(soglia.SESSIONI, palette.CAT[:3]))
    fig, axs = plt.subplots(len(stimatori), 3, figsize=(13, 2.6 * len(stimatori)), sharex="col")
    for i, stim in enumerate(stimatori):
        for j, k in enumerate("abc"):
            ax = axs[i, j]
            palette.style_axes(ax)
            for nome in soglia.SESSIONI:
                rif = {"a": "d", "c": "e"}.get(k)
                if rif:
                    for g in range(N_GEM):
                        gg = rias[(rias.sessione == nome) & (rias.ingresso == rif) & (rias.replica == g)
                                  & (rias.stimatore == stim)].sort_values("n")
                        ax.plot(gg.n, gg.mediana, color=palette.NEUTRAL, lw=0.8, alpha=0.8, zorder=1)
                gg = rias[(rias.sessione == nome) & (rias.ingresso == k) & (rias.stimatore == stim)].sort_values("n")
                if gg.empty:
                    continue
                ax.fill_between(gg.n, gg.q25, gg.q75, color=COLS[nome], alpha=0.25, lw=0, zorder=2)
                ax.plot(gg.n, gg.mediana, "o-", color=COLS[nome], ms=3, lw=1.5, zorder=3,
                        label=nome if (i == 0 and j == 0) else None)
            ax.set_xscale("log")
            c = cr[cr.stimatore == stim]
            if not c.empty:
                flag = c[f"{k}_stabile"].map({True: "sì", False: "no"}).tolist()
                txt = "stabile: " + " · ".join(f"{s} {f}" for s, f in zip(c.sessione, flag))
                if k == "a":
                    txt += "\ndistinguibile: " + " · ".join(
                        f"{s} {'sì' if f else 'no'}" for s, f in zip(c.sessione, c.a_distinguibile))
                ax.text(0.02, 0.97, txt, transform=ax.transAxes, fontsize=6.8, va="top", color=palette.INK2)
            if i == 0:
                ax.set_title(NOMI_ING[k] + (" — in grigio i 5 gemelli" if k == "a" else
                                            " — in grigio 5 surrogati TME" if k == "c" else ""),
                             fontsize=9, color=palette.INK)
            if j == 0:
                ax.set_ylabel(f"{stim}\nstima", fontsize=9, color=palette.INK2)
            if i == len(stimatori) - 1:
                ax.set_xlabel("punti n (scala log)", fontsize=8.5, color=palette.INK2)
    axs[0, 0].legend(fontsize=7.5, frameon=False, loc="lower right", title="sessione (colore)", title_fontsize=7.5)
    fig.suptitle(f"R9 · Dimensione intrinseca contro numero di punti (mediana e intervallo interquartile su 10 "
                 f"estrazioni{'; DANCo 5' if estrazioni_danco == 5 else ''}) — {verdetto}", fontsize=10.5,
                 color=palette.INK)
    fig.tight_layout()
    fig.savefig(OUT / "step9_iddim.png", dpi=200, bbox_inches="tight")
    log("figura salvata")

    # 6 · md
    md = ["# Fase 2 · R9 · Stimatori di dimensione intrinseca (alla Altan 2021)", "",
          f"Commit {results.code_version()[0]}. Regole: docs/soglia/regole_decisione.md (commit 1aa7c5d), precisazioni "
          f"P1, P2, P6, P7. skdim 0.5.0. Durata del blocco: {durata_blocco / 60:.0f} min; DANCo con "
          f"{estrazioni_danco} estrazioni per n" + (" (riduzione P7)." if estrazioni_danco == 5 else "."), "",
          "Valori con tutti i punti; tra parentesi il cambio della mediana da n_min a tutti i punti e l'IQR massimo "
          "relativo (criterio: entrambi sotto il 20%).", "",
          "| Sessione | Stimatore | (a) dati | gemelli [min, max] | (a) stabile | (a) distinguibile | (b) GPFA | "
          "(b) stabile | (c) medie | (c) stabile | TME [min, max] | previsione di Altan |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    sn = {True: "sì", False: "no"}
    for r in crit:
        md.append(f"| {r['sessione']} | {r['stimatore']} | {virgola(r['a_tutti'])} ({virgola(100 * r['a_cambio'], 0)}%, "
                  f"{virgola(100 * r['a_iqr_max'], 0)}%) | [{virgola(r['gemelli_min'])}, {virgola(r['gemelli_max'])}] | "
                  f"{sn[r['a_stabile']]} | {sn[r['a_distinguibile']]} | {virgola(r['b_tutti'])} "
                  f"({virgola(100 * r['b_cambio'], 0)}%, {virgola(100 * r['b_iqr_max'], 0)}%) | {sn[r['b_stabile']]} | "
                  f"{virgola(r['c_tutti'])} ({virgola(100 * r['c_cambio'], 0)}%, {virgola(100 * r['c_iqr_max'], 0)}%) | "
                  f"{sn[r['c_stabile']]} | [{virgola(r['tme_min'])}, {virgola(r['tme_max'])}] | "
                  f"{'torna' if r['previsione_altan'] else 'non torna'} |")
    md += ["", f"**R9**: {verdetto} (torna in {int(cr.previsione_altan.sum())} celle su {len(cr)}: "
           f"{cr.stimatore.nunique()} stimatori × {cr.sessione.nunique()} sessioni; la griglia è nostra, non di Altan)."]
    if not replica:
        no = cr[~cr.previsione_altan]
        md += ["", "Dove non torna:", ""]
        for r in no.to_dict("records"):
            motivi = []
            if r["a_stabile"]:
                motivi.append("(a) stabile")
            if r["a_distinguibile"]:
                motivi.append("(a) distinguibile dai gemelli")
            if not r["b_stabile"]:
                motivi.append("(b) instabile")
            if not r["c_stabile"]:
                motivi.append("(c) instabile")
            md.append(f"- {r['sessione']}, {r['stimatore']}: " + ", ".join(motivi))
    (OUT / "step9_iddim.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    log("fine")

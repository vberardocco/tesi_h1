"""Fase 2, R9b (soglia), ANALISI A POSTERIORI: R9 con la finestra di Theiler.

Chiesta da Valerio il 5/11 dopo aver visto R9 (previsione P2 non confermata), per controllare la lettura scritta nella sintesi: le
stime di R9 dipendono molto da n, probabilmente perché con più punti i vicini più prossimi diventano bin consecutivi
della stessa traiettoria (la "catena del tempo" del notebook 03). Non cambia il verdetto di R9 e non ha un verdetto.

Stessi ingressi, stesse estrazioni (semi 0-9) e stessi n di R9 (file .npy in ~/tesi_h1_work/soglia_cache/fase2/).
Finestra di Theiler (Theiler 1986; notebook 03, par. 5.3): tra i vicini di un punto non si contano i punti dello stesso
trial (per (c) ed (e): della stessa condizione) a distanza nel tempo ≤ w; w = 0, 100, 200, 500 ms. Stimatori: TwoNN,
MLE (k = 10, 20), correlation dimension (soglia2.stime_theiler, stesse formule di skdim 0.5.0). DANCo non c'è: skdim
non accetta distanze precalcolate e il suo tempo (~1 h 40 per 5 estrazioni) non vale per un controllo.
Controllo: con w = 0 le stime devono coincidere con quelle di R9 (step9_stime.csv); se no lo script si ferma senza
registrare. Soglia: TwoNN e MLE errore relativo < 1e-10, CorrInt < 1e-3. La prima versione (commit f66fa99) usava 1e-4
per tutti e si è fermata: TwoNN e MLE coincidevano a 1e-15, CorrInt differiva in 26 stime su 1059 (al massimo 3,6e-4)
perché il raggio r1 = mediana delle distanze dal 10° vicino coincide spesso con la distanza di una coppia, e se quella
coppia si conta (d < r1) dipende dall'ultima cifra binaria (verificato sul caso peggiore). La soglia per stimatore è
stata scelta DOPO aver visto il controllo fallire (a posteriori).
Criteri come in R9 (P1, P2), per ogni finestra, solo descrittivi.

Uscite: ~/tesi_h1_work/results/soglia/step9b_theiler_stime.csv, step9b_theiler.csv, step9b_theiler_criteri.csv,
step9b_theiler.md, step9b_theiler.png; righe nel registro (condition 9b_theiler_*).
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue PYTHONPATH=~/tesi_h1_git/src \
     python scripts/soglia_step9b.py
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                # noqa: E402
import numpy as np                                                             # noqa: E402
import pandas as pd                                                            # noqa: E402

from tesi_h1 import palette, results, soglia, soglia2                          # noqa: E402

OUT = results.RESULTS / "soglia"
CACHE = results.WORK / "soglia_cache" / "fase2"
STIME = CACHE / "step9b_stime.jsonl"
N_PROC = 6
N_GEM = 5
FIN = {ms: ms // 20 for ms in soglia2.FINESTRE_MS}          # ms -> bin
KEYS = dict(esperimento="soglia", decoder=None, bins="falcon", split="sessione", fold=None, k_shot=None, H_ms=None)
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def virgola(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def meta():
    """Gruppo e tempo (bin) di ogni punto: trial e indice del bin per (a), (b), (d); condizione e bin nella finestra
    per (c), (e). Restituisce {(sessione, ingresso): percorso del .npy 2 × n_tot}."""
    out = {}
    for nome in soglia.SESSIONI:
        s = soglia.carica(nome, controlla_rep=False)
        mov = np.isin(s.fase, soglia.FASI_MOVIMENTO)
        p = CACHE / f"{nome}_meta_mov.npy"
        np.save(p, np.stack([np.asarray(s.trial)[mov], np.flatnonzero(mov)]).astype(np.int64))
        n_a = len(np.load(CACHE / f"{nome}_a.npy", mmap_mode="r"))
        if n_a != int(mov.sum()):
            raise ValueError(f"{nome}: {n_a} punti in (a) e {int(mov.sum())} bin di movimento")
        T, C = 50, 16
        pc = CACHE / f"{nome}_meta_c.npy"
        np.save(pc, np.stack([np.repeat(np.arange(C), T), np.tile(np.arange(T), C)]).astype(np.int64))
        for k in "abd":
            out[(nome, k)] = p
        for k in "ce":
            out[(nome, k)] = pc
    return out


def ingressi():
    ing = {}
    for nome in soglia.SESSIONI:
        for k in ["a", "b", "c"] + [f"d{g}" for g in range(N_GEM)] + [f"e{g}" for g in range(N_GEM)]:
            p = CACHE / f"{nome}_{k}.npy"
            if p.exists():
                ing[(nome, k[0], int(k[1:]) if len(k) > 1 else 0)] = p
    return ing


def chiave(r):
    return (r["sessione"], r["ingresso"], int(r["replica"]), int(r["n"]), int(r["seme"]), int(r["finestra_ms"]),
            r["stimatore"])


if __name__ == "__main__":
    mt = meta()
    ing = ingressi()
    gia = {}
    if STIME.exists():
        for riga in STIME.read_text().splitlines():
            r = json.loads(riga)
            gia[chiave(r)] = r
    jobs = []
    for (nome, k, rep), p in ing.items():
        n_tot = len(np.load(p, mmap_mode="r"))
        for n in soglia2.valori_n(n_tot):
            for j in ([0] if n == n_tot else range(10)):
                fatto = all(chiave(dict(sessione=nome, ingresso=k, replica=rep, n=n, seme=j, finestra_ms=ms,
                                        stimatore=s)) in gia for ms in FIN for s in soglia2.STIMATORI_THEILER)
                if not fatto:
                    jobs.append(dict(sessione=nome, ingresso=k, replica=rep, n=n, n_tot=n_tot, seme=j, percorso=str(p),
                                     meta=str(mt[(nome, k)])))
    jobs.sort(key=lambda x: -x["n"])
    log(f"ingressi {len(ing)}, lavori da fare {len(jobs)}, stime già fatte {len(gia)}")
    with ProcessPoolExecutor(max_workers=N_PROC) as ex, open(STIME, "a") as f:
        fut = {ex.submit(soglia2.stime_job_theiler, jb["percorso"], jb["meta"], jb["n"], jb["seme"],
                         tuple(FIN.values())): jb for jb in jobs}
        for i, fu in enumerate(as_completed(fut), 1):
            jb = fut[fu]
            for w, s, v, sec in fu.result():
                ms = {b: m for m, b in FIN.items()}[w]
                r = {k: jb[k] for k in ("sessione", "ingresso", "replica", "n", "n_tot", "seme")}
                r.update(finestra_ms=ms, stimatore=s, stima=v, secondi=sec)
                f.write(json.dumps(r) + "\n")
                f.flush()
                gia[chiave(r)] = r
            if i % 100 == 0 or i == len(jobs):
                log(f"  {i}/{len(jobs)} lavori finiti")

    st = pd.DataFrame(list(gia.values()))
    st.sort_values(["sessione", "ingresso", "replica", "finestra_ms", "stimatore", "n", "seme"]).to_csv(
        OUT / "step9b_theiler_stime.csv", index=False)

    # controllo: w = 0 contro R9
    r9 = pd.read_csv(OUT / "step9_stime.csv")
    k9 = ["sessione", "ingresso", "replica", "stimatore", "n", "seme"]
    m = st[st.finestra_ms == 0].merge(r9[k9 + ["stima"]], on=k9, suffixes=("", "_r9"))
    m["err"] = np.abs(m.stima - m.stima_r9) / np.abs(m.stima_r9)
    err_s = m.groupby("stimatore").err.max().to_dict()
    err = float(m.err.max())
    soglie = {s: (1e-3 if s == "CorrInt" else 1e-10) for s in soglia2.STIMATORI_THEILER}
    attese = len(r9[r9.stimatore.isin(soglia2.STIMATORI_THEILER)])
    log(f"controllo w = 0 contro R9: {len(m)} stime su {attese}, errore relativo massimo per stimatore "
        + ", ".join(f"{s} {e:.1e}" for s, e in err_s.items()))
    if len(m) != attese or any(err_s[s] > soglie[s] for s in soglie):
        msg = f"controllo fallito ({len(m)} stime su {attese}, errori {err_s}): mi fermo senza registrare"
        (OUT / "step9b_controllo_fallito.md").write_text(msg + "\n")
        sys.exit(msg)

    rias = (st.groupby(["finestra_ms", "sessione", "ingresso", "replica", "stimatore", "n", "n_tot"]).stima
            .agg(mediana="median", q25=lambda v: np.percentile(v, 25), q75=lambda v: np.percentile(v, 75),
                 n_estr="count").reset_index())
    rias.to_csv(OUT / "step9b_theiler.csv", index=False)

    def per_n(ms, nome, k, rep, stim):
        g = st[(st.finestra_ms == ms) & (st.sessione == nome) & (st.ingresso == k) & (st.replica == rep)
               & (st.stimatore == stim)]
        return {int(n): v.stima.to_numpy() for n, v in g.groupby("n")}

    crit = []
    for ms in FIN:
        for nome in soglia.SESSIONI:
            for stim in soglia2.STIMATORI_THEILER:
                pa, pb, pc = (per_n(ms, nome, k, 0, stim) for k in "abc")
                sa, sb, sc = soglia2.stabilita(pa, 1000), soglia2.stabilita(pb, 1000), soglia2.stabilita(pc, 500)
                ga = [per_n(ms, nome, "d", g, stim) for g in range(N_GEM)]
                ge = [per_n(ms, nome, "e", g, stim) for g in range(N_GEM)]
                ta = [float(x[max(x)][0]) for x in ga]
                te = [float(x[max(x)][0]) for x in ge]
                va, vc = float(pa[max(pa)][0]), float(pc[max(pc)][0])
                da = soglia2.distinguibile(va, ta)
                crit.append(dict(finestra_ms=ms, sessione=nome, stimatore=stim, a_n500=float(np.median(pa[500])),
                                 a_tutti=va, a_cambio=sa["cambio"], a_stabile=sa["stabile"], gemelli_min=min(ta),
                                 gemelli_max=max(ta), a_distinguibile=da, b_n500=float(np.median(pb[500])),
                                 b_tutti=float(pb[max(pb)][0]), b_cambio=sb["cambio"], b_stabile=sb["stabile"],
                                 c_n500=float(np.median(pc[500])), c_tutti=vc, c_cambio=sc["cambio"],
                                 c_stabile=sc["stabile"], tme_min=min(te), tme_max=max(te),
                                 c_distinguibile_tme=soglia2.distinguibile(vc, te),
                                 previsione_altan=soglia2.previsione_altan(sa["stabile"], da, sb["stabile"],
                                                                           sc["stabile"])))
    cr = pd.DataFrame(crit)
    cr.to_csv(OUT / "step9b_theiler_criteri.csv", index=False)
    for r in crit:
        results.log_run({k: float(v) for k, v in r.items() if k not in ("finestra_ms", "sessione", "stimatore")},
                        method=r["stimatore"], latent_dim=None, session=soglia.CHIAVI[r["sessione"]],
                        condition=f"9b_theiler_w{r['finestra_ms']}", seed=None, **KEYS)
    results.log_run({"errore_max_w0": err, **{f"errore_max_w0_{s}": float(e) for s, e in err_s.items()},
                     "corrint_stime_diverse_1e6": float((m[m.stimatore == "CorrInt"].err > 1e-6).sum()),
                     "stime_confrontate": float(len(m))}, method=None, latent_dim=None,
                    session=None, condition="9b_theiler_controllo", seed=None, **KEYS)

    # figura: S1; righe = stimatori, colonne = (a), (b), (c); colore = finestra; bande = gemelli o TME (min-max)
    COLS = dict(zip(FIN, (palette.NEUTRAL, palette.CAT[0], palette.CAT[1], palette.CAT[2])))
    fig, axs = plt.subplots(4, 3, figsize=(13, 10.5), sharex="col")
    for i, stim in enumerate(soglia2.STIMATORI_THEILER):
        for j, k in enumerate("abc"):
            ax = axs[i, j]
            palette.style_axes(ax)
            for ms in FIN:
                sel = (rias.finestra_ms == ms) & (rias.sessione == "S1") & (rias.stimatore == stim)
                rif = {"a": "d", "c": "e"}.get(k)
                if rif:
                    gg = rias[sel & (rias.ingresso == rif)].groupby("n").mediana.agg(["min", "max"]).reset_index()
                    ax.fill_between(gg.n, gg["min"], gg["max"], color=COLS[ms], alpha=0.15, lw=0)
                g = rias[sel & (rias.ingresso == k)].sort_values("n")
                ax.plot(g.n, g.mediana, "o-", color=COLS[ms], ms=3, lw=1.6,
                        label=f"finestra {ms} ms" + (" (= R9)" if ms == 0 else "") if (i == 0 and j == 0) else None)
            ax.set_xscale("log")
            if i == 0:
                ax.set_title({"a": "(a) singolo trial — bande: 5 gemelli", "b": "(b) latenti GPFA",
                              "c": "(c) medie per condizione — bande: 5 TME"}[k], fontsize=9, color=palette.INK)
            if j == 0:
                ax.set_ylabel(f"{stim}\nstima", fontsize=9, color=palette.INK2)
            if i == 3:
                ax.set_xlabel("punti n (scala log)", fontsize=8.5, color=palette.INK2)
    axs[0, 0].legend(fontsize=7.5, frameon=False, loc="best")
    fig.suptitle("R9b (a posteriori) · S1: dimensione intrinseca contro n con la finestra di Theiler "
                 "(mediana su 10 estrazioni; S2 e S5 nella tabella)", fontsize=10.5, color=palette.INK)
    fig.tight_layout()
    fig.savefig(OUT / "step9b_theiler.png", dpi=200, bbox_inches="tight")
    log("figura salvata")

    # md
    sn = {True: "sì", False: "no"}
    md = ["# Fase 2 · R9b · A POSTERIORI: R9 con la finestra di Theiler", "",
          f"Commit {results.code_version()[0]}. Chiesta dopo aver visto R9; non cambia il verdetto di R9 (previsione P2 non confermata) "
          "e non ha un verdetto. Stessi ingressi, estrazioni e n di R9; DANCo escluso.", "",
          f"Controllo con la finestra 0 contro R9 ({len(m)} stime): errore relativo massimo "
          + ", ".join(f"{s} {e:.1e}" for s, e in err_s.items())
          + f". CorrInt differisce in {int((m[m.stimatore == 'CorrInt'].err > 1e-6).sum())} stime su "
          f"{int((m.stimatore == 'CorrInt').sum())} per pareggi di arrotondamento al raggio r1 (una coppia a distanza "
          "uguale al raggio, contata o no a seconda dell'ultima cifra binaria). La prima versione del controllo (soglia "
          "1e-4 per tutti) si è fermata per questo; la soglia per stimatore (1e-10, CorrInt 1e-3) è stata fissata dopo "
          "(a posteriori).", "",
          "## Quanto cambia la stima da n = 500 a tutti i punti (mediane; S1 / S2 / S5)", "",
          "| Stimatore | finestra | (a) singolo trial | (b) GPFA | (c) medie |", "| --- | --- | --- | --- | --- |"]
    for stim in soglia2.STIMATORI_THEILER:
        for ms in FIN:
            c = cr[(cr.stimatore == stim) & (cr.finestra_ms == ms)].set_index("sessione").loc[list(soglia.SESSIONI)]
            md.append(f"| {stim} | {ms} ms | " + " | ".join(
                " / ".join(f"{virgola(a)} → {virgola(b)}" for a, b in zip(c[f"{k}_n500"], c[f"{k}_tutti"]))
                for k in "abc") + " |")
    md += ["", "## Criteri di R9 per finestra (celle stimatore × sessione su 12; DANCo escluso)", "",
           "| finestra | (a) stabile | (a) distinguibile dai gemelli | (b) stabile | (c) stabile | previsione di Altan |",
           "| --- | --- | --- | --- | --- | --- |"]
    for ms in FIN:
        c = cr[cr.finestra_ms == ms]
        md.append(f"| {ms} ms | {int(c.a_stabile.sum())} | {int(c.a_distinguibile.sum())} | {int(c.b_stabile.sum())} | "
                  f"{int(c.c_stabile.sum())} | {int(c.previsione_altan.sum())} |")
    md += ["", "## Valori con tutti i punti, per finestra (S1 / S2 / S5)", "",
           "| Stimatore | finestra | (a) dati | gemelli [min-max] | (b) GPFA | (c) medie | TME [min-max] |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for stim in soglia2.STIMATORI_THEILER:
        for ms in FIN:
            c = cr[(cr.stimatore == stim) & (cr.finestra_ms == ms)].set_index("sessione").loc[list(soglia.SESSIONI)]
            md.append(f"| {stim} | {ms} ms | {' / '.join(virgola(x) for x in c.a_tutti)} | "
                      f"{' / '.join(f'{virgola(a)}-{virgola(b)}' for a, b in zip(c.gemelli_min, c.gemelli_max))} | "
                      f"{' / '.join(virgola(x) for x in c.b_tutti)} | {' / '.join(virgola(x) for x in c.c_tutti)} | "
                      f"{' / '.join(f'{virgola(a)}-{virgola(b)}' for a, b in zip(c.tme_min, c.tme_max))} |")
    (OUT / "step9b_theiler.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    log("fine")

"""Slide 10, variante causale: orologio + GPFA con i latenti inferiti solo dai bin passati.

Il test della slide 10 (soglia, Step 3, regola R7) usa i latenti F_GP12[k] del notebook 04: per ogni blocco k la GPFA
(25 latenti, radice dei conteggi dei canali attivi, stimata sui 12 trial di training) è applicata a pezzi da 30 bin
(600 ms) sovrapposti di 10, con l'inferenza esatta di elephant (media a posteriori su tutto il pezzo, quindi anche
sui bin futuri del pezzo), ortonormalizzata (SVD di C) e ricucita con le rampe di AutoLFADS. Qui:

  controllo  gpfa_smooth (clock_gpfa_online.py) con la stessa catena (radice, pezzi, ortonormalizzazione, ricucitura)
             deve riprodurre F_GP12[k] su 3 trial per sessione, per tutti e 5 i blocchi: max |diff| < 1e-5, oppure
             correlazione > 0,999. Se no, lo script si ferma con errore.
  online     gpfa_online con gli stessi parametri GP12[k] (nessun refit) sulla sessione intera come segmento unico
             (la registrazione è continua: passo fisso di 20 ms, i bin tra i trial ci sono), finestra
             W = default_window(params); latenti ortonormalizzati con la stessa trasformazione dell'offline.
  test       il test della slide 10 identico (soglia.orologio_neuroni: 8 fasi, 10 vicini, 5 blocchi, orologio,
             accuratezza bilanciata, 200 permutazioni con seme 0) per offline e online, più il p esatto:
             tutti i 6^5 = 7776 scambi dei 3 trial di test dentro i blocchi, identità compresa,
             p = #{nullo >= osservato} / 7776.

Uscite: results/slide10_online/ (controllo, finestre e tau, tabella); latenti online in ~/tesi_h1_work/slide10_online/.
Ingressi (estratti da ~/tesi_h1_work/rep/<sid>/04_rep.pkl): ~/tesi_h1_work/slide10_online/<S>.npz e <S>_gp.pkl.
Il registro h1_runs.csv non si tocca.

Uso (dalla radice del repo):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/slide10_online.py --fase controllo|online|test
"""
import argparse
import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                       # clock_gpfa_online.py sta nella radice del repo
import clock_gpfa_online as cg                      # noqa: E402
from tesi_h1 import soglia                          # noqa: E402

WORK = Path.home() / "tesi_h1_work" / "slide10_online"
OUT = ROOT / "results" / "slide10_online"
SESSIONI = ("S1", "S2", "S5")
BLOCCHI = range(5)
BIN_MS = 20.0
SEG_LEN, SEG_OVL = 30, 10                           # come nel notebook 04 (pezzi da 600 ms, sovrapposti di 200 ms)
REGISTRATI = {"S1": (50.111235, 71.309121, 0.009950), "S2": (47.175785, 73.491612, 0.009950),
              "S5": (63.765542, 75.368497, 0.009950)}   # (a), (c), p del registro (soglia/3_orologio, commit 5ee65a3)
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)


def carica(nome):
    z = np.load(WORK / f"{nome}.npz", allow_pickle=True)
    g = pickle.load(open(WORK / f"{nome}_gp.pkl", "rb"))
    return z, g


# --------------------------------------------------------------------------------------------
# Catena offline del notebook 04 (pezzi + ricucitura), con gpfa_smooth al posto di elephant
# --------------------------------------------------------------------------------------------
def pesi_pezzi(n_seg):
    x = (np.arange(SEG_OVL) + 0.5) / SEG_OVL
    W = np.ones((n_seg, SEG_LEN))
    W[1:, :SEG_OVL] = x ** 2                        # rampa in salita all'inizio di ogni pezzo tranne il primo
    W[:-1, -SEG_OVL:] = 1 - x ** 2                  # rampa in discesa alla fine di ogni pezzo tranne l'ultimo
    return W


def offline_trial(Ysqrt, params, starts, span):
    """Latenti ortonormalizzati di un trial come nel notebook 04: gpfa_smooth su ogni pezzo, poi ricucitura."""
    a0, a1 = span
    num, den = np.zeros((a1 - a0, params["C"].shape[1])), np.zeros((a1 - a0, 1))
    for a, w in zip(starts, pesi_pezzi(len(starts))):
        x = cg.orthonormalize(cg.gpfa_smooth(Ysqrt[a:a + SEG_LEN], params), params["C"])
        num[a - a0:a - a0 + SEG_LEN] += w[:, None] * x
        den[a - a0:a - a0 + SEG_LEN] += w[:, None]
    return num / den


def fase_controllo():
    righe = []
    for nome in SESSIONI:
        z, g = carica(nome)
        Y = np.sqrt(z["COUNTS"].astype(float))
        trials = sorted(g["TRIAL_SPAN"])
        scelti = [trials[0], trials[len(trials) // 2], trials[-1]]
        for k in BLOCCHI:
            for t in scelti:
                a0, a1 = g["TRIAL_SPAN"][t]
                rif = z[f"F_GP12_{k}"][a0:a1]
                mio = offline_trial(Y, g["GP12"][k], g["SEG_START"][t], (a0, a1))
                corr = [np.corrcoef(rif[:, i], mio[:, i])[0, 1] for i in range(rif.shape[1])]
                righe.append(dict(sessione=nome, blocco=k, trial=t, n_bin=a1 - a0, max_abs_diff=np.abs(rif - mio).max(),
                                  max_abs_latente=np.abs(rif).max(), corr_min=min(corr)))
        log(f"{nome}: max |diff| {max(r['max_abs_diff'] for r in righe if r['sessione'] == nome):.2e}")
    df = pd.DataFrame(righe)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "controllo.csv", index=False)
    ok = bool((df.max_abs_diff < 1e-5).all() or (df.corr_min > 0.999).all())
    md = ["# Controllo di convenzione: gpfa_smooth contro i latenti offline del test (F_GP12)", "",
          "Catena del notebook 04 rifatta con `clock_gpfa_online.gpfa_smooth`: radice dei conteggi, pezzi da 30 bin "
          "sovrapposti di 10 (SEG_START del notebook), media a posteriori esatta su ogni pezzo, ortonormalizzazione "
          "con la SVD di C, ricucitura con le rampe. Parametri GP12[k] del notebook, senza conversioni (gamma di elephant "
          "= (bin / tau)², la stessa convenzione del modulo). 3 trial per sessione (primo, centrale, ultimo) × 5 blocchi.", "",
          "| Sessione | trial | max \\|diff\\| (su 5 blocchi) | max \\|latente\\| | correlazione minima |", "| --- | --- | --- | --- | --- |"]
    for (s, t), r in df.groupby(["sessione", "trial"], sort=False):
        md.append(f"| {s} | {t} | {r.max_abs_diff.max():.1e} | {r.max_abs_latente.max():.2f} | {r.corr_min.min():.9f} |")
    md += ["", f"**Esito**: {'coincidono' if ok else 'NON coincidono'} (soglia: max |diff| < 1e-5 oppure correlazione > 0,999)."]
    (OUT / "controllo.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if not ok:
        sys.exit("Controllo di convenzione fallito: mi fermo.")


# --------------------------------------------------------------------------------------------
# Latenti online (causali)
# --------------------------------------------------------------------------------------------
def fase_online():
    from joblib import Parallel, delayed
    righe = sum(Parallel(n_jobs=3)(delayed(_online_sessione)(nome) for nome in SESSIONI), [])
    df = pd.DataFrame(righe)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "finestre_tau.csv", index=False)
    print(df.groupby("sessione").agg(W_bin=("W_bin", "unique"), tau_min_ms=("tau_ms", "min"),
                                     tau_mediana_ms=("tau_ms", "median"), tau_max_ms=("tau_ms", "max")))


def _online_sessione(nome):
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    z, g = carica(nome)
    Y = np.sqrt(z["COUNTS"].astype(float))
    out, righe = {}, []
    for k in BLOCCHI:
        p = g["GP12"][k]
        W = cg.default_window(p)
        filtri = cg.causal_gpfa_filters(p, W)
        X = cg.orthonormalize(cg.gpfa_online(Y, p, filters=filtri), p["C"])   # un solo segmento: la sessione è continua
        out[f"online_{k}"] = X
        off = z[f"F_GP12_{k}"]
        corr = np.array([np.corrcoef(off[:, i], X[:, i])[0, 1] for i in range(X.shape[1])])
        tau = cg.tau_from_gamma(p["gamma"], BIN_MS)
        righe += [dict(sessione=nome, blocco=k, latente=i, W_bin=W, W_3tau_senza_tetto=int(np.ceil(3 * tau.max() / BIN_MS)),
                       tau_ms=float(tau[i]), corr_online_offline=float(corr[i])) for i in range(len(tau))]
        print(f"{nome} blocco {k}: W = {W} bin, tau {tau.min():.0f}-{tau.max():.0f} ms, corr online-offline mediana "
              f"{np.median(corr):.3f}", flush=True)
    np.savez(WORK / f"{nome}_online.npz", **out)
    return righe


# --------------------------------------------------------------------------------------------
# Test della slide 10: 200 permutazioni (codice esistente) + p esatto su 6^5 scambi
# --------------------------------------------------------------------------------------------
def modelli_c(clock, lat_blocco, phase, trial):
    """La parte di soglia.orologio_neuroni che allena (c): stessi punti, blocchi, peso e classificatori."""
    phase = np.asarray(phase).astype(str)
    b = soglia.punti_fase(phase)
    folds = soglia.blocchi_trial(b, trial)
    fits = []
    for k, (trn, tst) in enumerate(folds):
        lat, btr, bte = lat_blocco[k], b[trn], b[tst]
        w = soglia.scegli_peso(clock, lat, phase, trial, btr)
        clf = soglia._knn().fit(soglia.combina(clock, lat, btr, w)[btr], phase[btr])
        fits.append(dict(btr=btr, bte=bte, tst=tst, w=w, clf=clf, tt=np.unique(trial[bte])))
    return phase, b, folds, fits


def nullo_esatto(clock, lat_blocco, phase, trial):
    """Accuratezza bilanciata di (c) per tutti i 6^5 scambi (identità compresa) e indici delle 200 estrazioni del seme 0."""
    phase, b, folds, fits = modelli_c(clock, lat_blocco, phase, trial)
    y = phase[b]
    classi = np.unique(y)
    n_classe = np.array([(y == c).sum() for c in classi])
    perms, giusti = [], []                          # per blocco: le 6 permutazioni e i corretti per classe di ognuna
    for k, f in enumerate(fits):
        P = list(itertools.permutations(f["tt"]))
        G = np.zeros((len(P), len(classi)))
        for j, pm in enumerate(P):
            latp = soglia.latenti_permutati(lat_blocco[k], trial, clock, dict(zip(f["tt"], pm)))
            pred = f["clf"].predict(soglia.combina(clock, latp, f["btr"], f["w"])[f["bte"]])
            vero = phase[f["bte"]]
            G[j] = [((pred == c) & (vero == c)).sum() for c in classi]
        perms.append(P)
        giusti.append(G)
    combo = np.array(list(itertools.product(*[range(len(P)) for P in perms])))      # 7776 × 5
    tot = sum(giusti[k][combo[:, k]] for k in range(len(fits)))                      # corretti per classe, per scambio
    acc = (tot / n_classe).mean(1) * 100
    ident = [P.index(tuple(f["tt"])) for P, f in zip(perms, fits)]
    i_id = int(np.flatnonzero((combo == ident).all(1))[0])
    rng = np.random.default_rng(0)                  # le 200 estrazioni di soglia.orologio_neuroni (seme 0)
    idx200 = []
    for _ in range(200):
        sel = [P.index(tuple(rng.permutation(f["tt"]))) for P, f in zip(perms, fits)]
        idx200.append(int(np.flatnonzero((combo == sel).all(1))[0]))
    return acc, i_id, np.array(idx200), [f["w"] for f in fits]


def fase_test():
    righe, nulli = [], {}
    for nome in SESSIONI:
        z, _ = carica(nome)
        on = np.load(WORK / f"{nome}_online.npz")
        clock, phase, trial = z["clock"], z["phase"], z["trial"]
        r = dict(sessione=nome, canali=int(z["COUNTS"].shape[1]))
        for ver, lat in (("offline", {k: z[f"F_GP12_{k}"] for k in BLOCCHI}), ("online", {k: on[f"online_{k}"] for k in BLOCCHI})):
            o = soglia.orologio_neuroni(clock, lat, phase, trial, n_perm=200, seme=0)
            acc, i_id, idx200, pesi = nullo_esatto(clock, lat, phase, trial)
            oss = o["acc_c"]
            # controlli: l'identità è l'osservato; le 200 estrazioni ricostruite danno gli stessi numeri del codice esistente
            assert abs(acc[i_id] - oss) < 1e-9, (nome, ver, acc[i_id], oss)
            v200 = acc[idx200]
            p200 = (1 + (v200 >= oss - 1e-9).sum()) / 201
            assert abs(p200 - o["p"]) < 1e-12 and abs(np.median(v200) - o["nullo_c_mediana"]) < 1e-9 \
                and abs(np.percentile(v200, 95) - o["nullo_c_p95"]) < 1e-9, (nome, ver)
            if ver == "offline":
                ra, rc, rp = REGISTRATI[nome]
                assert abs(o["acc_a"] - ra) < 1e-5 and abs(oss - rc) < 1e-5 and abs(o["p"] - rp) < 1e-5, (nome, o)
            p_es = float((acc >= oss - 1e-9).sum() / len(acc))
            nulli[f"{nome}_{ver}"] = acc
            r.update({"orologio": o["acc_a"], f"gpfa_{ver}": o["acc_b"], f"orologio_gpfa_{ver}": oss,
                      f"diff_{ver}": oss - o["acc_a"], f"nullo_mediana_{ver}": float(np.median(acc)),
                      f"nullo_p95_{ver}": float(np.percentile(acc, 95)), f"nullo_max_non_identita_{ver}": float(np.delete(acc, i_id).max()),
                      f"nullo200_mediana_{ver}": o["nullo_c_mediana"], f"nullo200_p95_{ver}": o["nullo_c_p95"],
                      f"p200_{ver}": o["p"], f"p_esatto_{ver}": p_es, f"n_ge_{ver}": int((acc >= oss - 1e-9).sum()),
                      f"n_scambi_{ver}": len(acc), f"pesi_{ver}": " ".join(f"{w:g}" for w in pesi)})
            log(f"{nome} {ver}: (a) {o['acc_a']:.2f}, (b) {o['acc_b']:.2f}, (c) {oss:.2f}, (c)-(a) {oss - o['acc_a']:+.2f}, "
                f"p200 {o['p']:.5f}, p esatto {p_es:.6f} ({r[f'n_ge_{ver}']}/{len(acc)}), pesi {pesi}")
        r["perdita_online"] = r["orologio_gpfa_online"] - r["orologio_gpfa_offline"]
        righe.append(r)
    df = pd.DataFrame(righe)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "tabella.csv", index=False)
    np.savez(OUT / "nulli_esatti.npz", **nulli)
    r7 = {v: bool(((df[f"diff_{v}"] > 0) & (df[f"p_esatto_{v}"] < 0.05) & (df[f"p200_{v}"] < 0.05)).all())
          for v in ("offline", "online")}
    md = ["# Slide 10, variante causale: orologio + GPFA con latenti online", "",
          "Accuratezza bilanciata (%) del classificatore a 10 vicini sulle 8 fasi di movimento, 5 blocchi da 3 trial, caso "
          "12,5%. Offline: latenti F_GP12 del notebook 04 (pezzi da 600 ms, anche bin futuri). Online: stessi parametri "
          "GPFA, media a posteriori dai soli 100 bin passati (2 s), sessione come segmento unico. Nullo: latenti scambiati "
          "tra i 3 trial di test di ogni blocco; mediana e 95° percentile sui 7776 scambi; p200 = (1 + #{nullo ≥ oss.}) / 201 "
          "con il seme 0; p esatto = #{nullo ≥ oss.} / 7776, identità compresa (minimo 1/7776 = 0,00013).", "",
          "| Sessione | canali | orologio | + GPFA offline | + GPFA online | diff. offline | diff. online | online − offline | "
          "nullo offline: mediana [95°] | nullo online: mediana [95°] | p200 offline | p200 online | p esatto offline | p esatto online |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in righe:
        md.append(f"| {r['sessione']} | {r['canali']} | {r['orologio']:.1f} | {r['orologio_gpfa_offline']:.1f} | "
                  f"{r['orologio_gpfa_online']:.1f} | {r['diff_offline']:+.1f} | {r['diff_online']:+.1f} | {r['perdita_online']:+.1f} | "
                  f"{r['nullo_mediana_offline']:.1f} [{r['nullo_p95_offline']:.1f}] | {r['nullo_mediana_online']:.1f} "
                  f"[{r['nullo_p95_online']:.1f}] | {r['p200_offline']:.4f} | {r['p200_online']:.4f} | "
                  f"{r['p_esatto_offline']:.5f} ({r['n_ge_offline']}/7776) | {r['p_esatto_online']:.5f} ({r['n_ge_online']}/7776) |")
    md += ["", "GPFA da sola (b): " + "; ".join(f"{r['sessione']} {r['gpfa_offline']:.1f} offline, {r['gpfa_online']:.1f} online"
                                                for r in righe) + ".",
           "Peso dell'orologio per blocco (offline | online): " + "; ".join(f"{r['sessione']} {r['pesi_offline']} | {r['pesi_online']}"
                                                                        for r in righe) + ".", "",
           f"**R7** (differenza > 0 e p < 0,05 in tutte e tre le sessioni, sia p200 sia p esatto): offline "
           f"{'sì' if r7['offline'] else 'no'}, online {'sì' if r7['online'] else 'no'}."]
    (OUT / "tabella.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", choices=("controllo", "online", "test"), required=True)
    {"controllo": fase_controllo, "online": fase_online, "test": fase_test}[ap.parse_args().fase]()

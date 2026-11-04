"""Step 5a (soglia, opzionale, approvata allo STOP 3): CCA alla Gallego 2020 tra S1, S2 e S5.

Per ogni sessione: conteggi in bin da 30 ms ribinnati dagli istanti degli spike (canali attivi ≥ 0,5 Hz), radice
quadrata, gaussiana σ = 50 ms; PCA a 10 dimensioni senza z-score, stimata sulle finestre della sessione.
Finestre: 33 bin (0,99 s) dall'inizio di ogni fase di movimento; 16 condizioni = fase × trial dispari/pari (par. 8
del notebook 02). Per ogni estrazione (semi 0-19), in ogni sessione e condizione si mescolano le ripetizioni e se
ne prendono due metà disgiunte da 3 (A e B):
- stesso giorno: CCA tra la metà A e la metà B della stessa sessione (riferimento per la normalizzazione);
- tra sessioni: CCA tra la metà A di una sessione e la metà A dell'altra, stesse condizioni nello stesso ordine;
- controllo: tra sessioni con le condizioni della seconda scambiate (permutazione senza punti fissi).
Misure: media delle 10 correlazioni canoniche (allineate) e media delle |correlazioni| tra la PC i di una sessione
e la PC i dell'altra (non allineate); normalizzate = tra sessioni / media dei due valori dentro lo stesso giorno.
Si confrontano con 0,93 ± 0,03 (allineate, normalizzate) e 0,38 ± 0,14 (non allineate) di Gallego 2020: il
confronto è qualitativo (altri dati, finestre e condizioni).

Uscite: ~/tesi_h1_work/results/soglia/step5a_cca.csv e step5a_cca.md; righe nel registro.
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step5a.py
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from tesi_h1 import io, results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
BIN, N_BIN, D, N_REP = 0.03, 33, 10, 3
SEMI = range(20)
GIORNI = {"S1": 8, "S2": 13, "S5": 20}                       # gennaio 1925 (date anonimizzate del DANDI)
CONDS = [(f, v) for f in soglia.FASI_MOVIMENTO for v in ("dispari", "pari")]
T0 = time.time()
KEYS = dict(esperimento="soglia", method="PCA", latent_dim=D, decoder=None, bins="falcon", split="finestre_1s",
            fold=None, k_shot=None, H_ms=None)


def log(msg):
    print(f"[{(time.time() - T0) / 60:4.1f} min] {msg}", flush=True)


dati = {}
for nome, sid in soglia.SESSIONI.items():
    s = soglia.carica(nome)
    ses = io.load_session(soglia.DATA / "sub-HumanPitt-held-in-calib" / f"sub-HumanPitt-held-in-calib_ses-{sid}.nwb",
                          bins="falcon")
    c30, bordi, completo = soglia.ribinna(s.spike_times, s.t0, s.t1, BIN)
    n_tot = int(completo.sum())
    Y = soglia.liscia(np.sqrt(c30[:n_tot]), 50, bin_s=BIN)
    W = soglia.finestre_fase(ses.epochs, lambda t: ses.trial_num[min(io.time_to_bin(ses, t), ses.n_bins - 1)],
                             s.t0, BIN, N_BIN, n_tot)
    rip = {c: [i for i, w in enumerate([w for w in W if w["cond"] == c])] for c in CONDS}
    pca = PCA(D).fit(np.concatenate([Y[w["start"]:w["stop"]] for w in W]))
    L = pca.transform(Y)
    dati[nome] = dict(L=L, W=W, n_rip={c: len(v) for c, v in rip.items()}, var10=100 * pca.explained_variance_ratio_.sum())
    log(f"{nome}: {Y.shape[1]} canali, {len(W)} finestre, ripetizioni per condizione "
        f"{min(dati[nome]['n_rip'].values())}-{max(dati[nome]['n_rip'].values())}, varianza dei 10 PC "
        f"{dati[nome]['var10']:.1f}%")
assert min(min(d["n_rip"].values()) for d in dati.values()) >= 2 * N_REP

righe = []
for seme in SEMI:
    rng = np.random.default_rng(seme)
    meta = {}
    for nome, d in dati.items():
        A, B = {}, {}
        for c in CONDS:
            p = rng.permutation(d["n_rip"][c])
            A[c], B[c] = list(p[:N_REP]), list(p[N_REP:2 * N_REP])
        meta[nome] = (soglia.blocco_condizioni(d["L"], d["W"], A), soglia.blocco_condizioni(d["L"], d["W"], B), A)
        cc = soglia.correlazioni_canoniche(meta[nome][0], meta[nome][1])
        nc = soglia.correlazioni_non_allineate(meta[nome][0], meta[nome][1])
        righe.append(dict(seme=seme, tipo="stesso giorno", coppia=nome, giorni=0, allineate=cc.mean(),
                          non_allineate=nc.mean(), **{f"cc{i + 1}": v for i, v in enumerate(cc)}))
    for x, y in itertools.combinations(dati, 2):
        Ax, Ay = meta[x][0], meta[y][0]
        cc = soglia.correlazioni_canoniche(Ax, Ay)
        nc = soglia.correlazioni_non_allineate(Ax, Ay)
        while True:                                                   # condizioni scambiate, nessuna al suo posto
            perm = rng.permutation(len(CONDS))
            if (perm != np.arange(len(CONDS))).all():
                break
        scambiate = {CONDS[j]: meta[y][2][CONDS[j]] for j in perm}
        cs = soglia.correlazioni_canoniche(Ax, soglia.blocco_condizioni(dati[y]["L"], dati[y]["W"], scambiate))
        rif = [r for r in righe if r["seme"] == seme and r["tipo"] == "stesso giorno" and r["coppia"] in (x, y)]
        rif_a = np.mean([r["allineate"] for r in rif])
        rif_n = np.mean([r["non_allineate"] for r in rif])
        righe.append(dict(seme=seme, tipo="tra sessioni", coppia=f"{x}-{y}", giorni=GIORNI[y] - GIORNI[x],
                          allineate=cc.mean(), non_allineate=nc.mean(), allineate_norm=cc.mean() / rif_a,
                          non_allineate_norm=nc.mean() / rif_n, condizioni_scambiate=cs.mean(),
                          **{f"cc{i + 1}": v for i, v in enumerate(cc)}))
df = pd.DataFrame(righe)
df.to_csv(OUT / "step5a_cca.csv", index=False)
METR = ["allineate", "non_allineate", "allineate_norm", "non_allineate_norm", "condizioni_scambiate", "giorni"] + \
       [f"cc{i + 1}" for i in range(D)]
for coppia, g in df.groupby("coppia", sort=False):
    rec = g.drop(columns=["tipo", "coppia"]).to_dict("records")
    stesso = g.tipo.iloc[0] == "stesso giorno"
    soglia.registra(rec, [m for m in METR if m in g and g[m].notna().all()],
                    session=soglia.CHIAVI[coppia] if stesso else None,
                    condition="5a_cca_stesso_giorno" if stesso else f"5a_cca_{coppia.replace('-', '_')}", **KEYS)


def mmm(v, f="{:.2f}"):
    med, lo, hi = soglia.riassunto(v)
    return f"{f.format(med)} [{f.format(lo)}-{f.format(hi)}]"


md = ["# Step 5a · CCA alla Gallego 2020 (opzionale)", "",
      f"Commit {results.code_version()[0]}. Radice quadrata, bin 30 ms, gaussiana σ 50 ms, PCA a 10 dimensioni per "
      f"sessione; finestre di 0,99 s dall'inizio delle fasi di movimento, 16 condizioni, {N_REP} ripetizioni per "
      "condizione e per metà; 20 estrazioni (mediana [min-max]). Normalizzate = tra sessioni / media dei due valori "
      "dentro lo stesso giorno.", "",
      "| Confronto | giorni | allineate (CCA) | non allineate | allineate, normalizzate | non allineate, "
      "normalizzate | condizioni scambiate (controllo) |", "| --- | --- | --- | --- | --- | --- | --- |"]
for coppia, g in df.groupby("coppia", sort=False):
    if g.tipo.iloc[0] == "stesso giorno":
        md.append(f"| {coppia}, stesso giorno | 0 | {mmm(g.allineate)} | {mmm(g.non_allineate)} | — | — | — |")
    else:
        md.append(f"| {coppia} | {int(g.giorni.iloc[0])} | {mmm(g.allineate)} | {mmm(g.non_allineate)} | "
                  f"{mmm(g.allineate_norm)} | {mmm(g.non_allineate_norm)} | {mmm(g.condizioni_scambiate)} |")
md += ["", "Correlazioni canoniche per componente (mediana sulle estrazioni):", "",
       "| Confronto | " + " | ".join(f"CC{i + 1}" for i in range(D)) + " |", "| --- | " + " | ".join("---" for _ in range(D)) + " |"]
for coppia, g in df.groupby("coppia", sort=False):
    md.append(f"| {coppia} | " + " | ".join(f"{g[f'cc{i + 1}'].median():.2f}" for i in range(D)) + " |")
md += ["", "Gallego 2020 (scimmia CL, fino a ~750 giorni, M1 a 10 dimensioni): \"the normalized similarity of the "
       "latent dynamics after alignment with CCA was 0.93 ± 0.03\", contro 0,38 ± 0,14 senza allineamento. Il "
       "confronto con H1 è qualitativo: altri dati, condizioni (target contro fasi) e finestre.",
       "Varianza spiegata dai 10 PC sulle finestre: " + ", ".join(f"{n} {d['var10']:.1f}%" for n, d in dati.items()) + "."]
(OUT / "step5a_cca.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

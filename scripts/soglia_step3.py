"""Step 3 (soglia): orologio + neuroni, regola R7.

Stessi trial, blocchi e classificatore del riconoscimento delle fasi nella replica con i bin di FALCON
(notebook 04, par. 1.2 e 12.2): punti = bin delle 8 fasi di movimento con indice multiplo di 5; 5 blocchi da 3
trial (GroupKFold); 10 vicini; accuratezza bilanciata; caso = 1 / 8 classi = 12,5%.
Ingressi: (a) solo l'orologio (s dall'inizio del trial); (b) i 25 latenti GPFA del blocco (F_GP12[k], come nella
replica); (c) orologio + 25 latenti: orologio standardizzato × w, latenti standardizzati / √25 (statistiche dei
punti di training), con w scelto per cross-validation interna sui soli trial di training (griglia
0, 0,25, 0,5, 1, 2, 4, 8, ∞; a parità vince il peso più alto). Varianti di (c) con peso fisso (w = 1: orologio e
latenti con la stessa varianza totale; w = 0,2: z-score di tutte le 26 colonne), senza verdetto.
Nullo per (c) − (a): nei trial di test di ogni blocco i latenti si permutano tra trial interi (permutazione
uniforme dei 3 trial, identità compresa), allo stesso istante dall'inizio del trial, orologio fermo, 200 volte
(seme 0); p = (1 + #{nullo ≥ osservato}) / 201.
R7: (c) − (a) > 0 in 3 sessioni su 3, con p < 0,05 in ciascuna. Facoltativo: accuratezza dentro i decili
dell'orologio.
Controllo: (a) e (b) devono coincidere con ACC e ACC12 della replica; se no lo script si ferma senza registrare.

Uscite: ~/tesi_h1_work/results/soglia/step3_orologio.csv e step3_orologio.md; righe nel registro.
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step3.py
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd

from tesi_h1 import results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
KEYS = dict(esperimento="soglia", method="GPFA", latent_dim=25, decoder="knn10", bins="falcon", split="cv5_trial",
            condition="3_orologio", fold=None, k_shot=None, H_ms=None, seed=0)

righe = []
for nome, sid in soglia.SESSIONI.items():
    d = pickle.load(open(soglia.REP / sid / "04_rep.pkl", "rb"))
    a, D = d["arrays"], d["dicts"]
    clock, phase, trial = a["clock"], a["phase"], a["trial"]
    F = {k: D["F_GP12"][k] for k in range(5)}
    rif_a = float(D["ACC"]["l'orologio da solo (1 numero)"])
    rif_b = float(D["ACC12"][("GPFA alla pari", "tetto: tutti i 25 fattori")][0])
    del d, a, D
    out = soglia.orologio_neuroni(clock, F, phase, trial, n_perm=200, seme=0)
    print(f"[{(time.time() - T0) / 60:4.1f} min] {nome}: (a) {out['acc_a']:.2f} (replica {rif_a:.2f}), (b) "
          f"{out['acc_b']:.2f} (replica {rif_b:.2f}), (c) {out['acc_c']:.2f}, (c) - (a) {out['diff_c_a']:+.2f}, "
          f"p {out['p']:.3f}; pesi {[out[f'peso_blocco{k}'] for k in range(5)]}", flush=True)
    if abs(out["acc_a"] - rif_a) > 0.01 or abs(out["acc_b"] - rif_b) > 0.01:
        sys.exit(f"{nome}: (a) o (b) diversi dalla replica: mi fermo senza registrare")
    out.update(rif_replica_a=rif_a, rif_replica_b=rif_b)
    results.log_run({k: v for k, v in out.items()}, session=soglia.CHIAVI[nome], **KEYS)
    righe.append(dict(sessione=nome, **out))

df = pd.DataFrame(righe)
df.to_csv(OUT / "step3_orologio.csv", index=False)
r7 = bool(((df.diff_c_a > 0) & (df.p < 0.05)).all())
results.log_run({"R7_si": float(r7), "n_sessioni_ok": float(((df.diff_c_a > 0) & (df.p < 0.05)).sum())},
                **{**KEYS, "condition": "3_orologio_R7", "session": None, "seed": None})

md = ["# Step 3 · Orologio + neuroni (R7)", "",
      f"Commit {results.code_version()[0]}. Stessi punti, blocchi e classificatore della replica (8 fasi di "
      "movimento, un punto ogni 100 ms, 5 blocchi da 3 trial, 10 vicini, accuratezza bilanciata, caso "
      f"{df.caso.iloc[0]:.1f}%). (c): peso dell'orologio scelto per cross-validation sui soli trial di training. "
      "Nullo: latenti permutati tra trial interi di test (allo stesso istante dall'inizio del trial), orologio "
      "fermo, 200 volte.", "",
      "| Sessione | punti | (a) orologio | (b) GPFA 25 | (c) orologio + GPFA | (c) − (a) | nullo di (c): mediana [95°] | p | "
      "peso dell'orologio per blocco |",
      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for r in righe:
    pesi = ", ".join("∞" if np.isinf(r[f"peso_blocco{k}"]) else f"{r[f'peso_blocco{k}']:g}" for k in range(5))
    md.append(f"| {r['sessione']} | {r['n_punti']} | {r['acc_a']:.1f} | {r['acc_b']:.1f} | {r['acc_c']:.1f} | "
              f"{r['diff_c_a']:+.1f} | {r['nullo_c_mediana']:.1f} [{r['nullo_c_p95']:.1f}] | {r['p']:.3f} | {pesi} |")
md += ["", f"**R7**: {'sì' if r7 else 'no'} ((c) − (a) > 0 con p < 0,05 in "
       f"{int(((df.diff_c_a > 0) & (df.p < 0.05)).sum())} sessioni su 3).", "",
       "Varianti di (c) con peso fisso (senza verdetto):", "",
       "| Sessione | (c), w = 1 | − (a) | p | (c), z-score di tutte le colonne (w = 0,2) | − (a) | p |",
       "| --- | --- | --- | --- | --- | --- | --- |"]
for r in righe:
    md.append(f"| {r['sessione']} | {r['acc_c_w1']:.1f} | {r['diff_c_a_w1']:+.1f} | {r['p_w1']:.3f} | "
              f"{r['acc_c_w0.2']:.1f} | {r['diff_c_a_w0.2']:+.1f} | {r['p_w0.2']:.3f} |")
md += ["", "Facoltativo: accuratezza bilanciata dentro i decili del tempo dall'inizio del trial "
       "((a) / (b) / (c)):", "", "| Decile | " + " | ".join(r["sessione"] for r in righe) + " |",
       "| --- | " + " | ".join("---" for _ in righe) + " |"]
for i in range(1, 11):
    md.append(f"| {i} | " + " | ".join(f"{r[f'decile{i}_a']:.0f} / {r[f'decile{i}_b']:.0f} / {r[f'decile{i}_c']:.0f}"
                                     for r in righe) + " |")
(OUT / "step3_orologio.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

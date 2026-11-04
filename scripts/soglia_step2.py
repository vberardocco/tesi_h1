"""Step 2 (soglia): Parallel Analysis su S1, S2 e S5, regola R5.

Pipeline, tutti i canali attivi:
- 02:      conteggi a 20 ms, gaussiana σ = 50 ms, z-score; tutti i bin della sessione (come il notebook 02);
- gallego: radice quadrata, gaussiana σ = 50 ms, senza z-score; bin dei trial (senza Intertrial e bin vuoto).
Nulli, 200 surrogati ciascuno, su tutta la sessione:
- shift:   circular shift indipendente per canale, spostamento uniforme tra 2 s e T − 2 s, esclusi ±2 s attorno
           ai multipli della durata mediana del trial della sessione (nullo principale, seme 0);
- shuffle: permutazione indipendente dei bin di ogni canale (Altan 2021, seme 1).
k_PA = autovalori dei dati sopra il 95° percentile dell'autovalore dello stesso rango nei surrogati:
k_seq conta i primi consecutivi (ci si ferma al primo sotto soglia, definizione principale), k_tutti tutti i
ranghi sopra soglia. R5: "sì" se k_seq >= 1 con il circular shift in tutte le sessioni e in entrambe le pipeline.

Uscite: ~/tesi_h1_work/results/soglia/step2_pa.csv, step2_pa.md, step2_spettri.csv; righe nel registro.
Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step2.py
"""
import time

import numpy as np
import pandas as pd

from tesi_h1 import results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
N_SURR = 200
T0 = time.time()
PIPE = {"02": (soglia.pipeline_02, True, False), "gallego": (soglia.pipeline_gallego, False, True)}

righe, spettri = [], []
for nome in soglia.SESSIONI:
    s = soglia.carica(nome)
    D = s.durata_trial
    ammessi, escl = soglia.spostamenti_ammessi(len(s.counts), D)
    for pipe, (f, z, solo_trial) in PIPE.items():
        Y = f(s.counts)
        m = s.maschera if solo_trial else np.ones(len(Y), bool)
        for nullo, seme in (("shift", 0), ("shuffle", 1)):
            rng = np.random.default_rng(seme)
            ev, sur = soglia.spettri(Y, m, z, rng, ammessi, N_SURR, nullo)
            k_seq, k_tutti, soglie = soglia.parallel_analysis(ev, sur)
            N = Y.shape[1]
            r = dict(sessione=nome, pipeline=pipe, nullo=nullo, N=N, n_bin=int(m.sum()), k_seq=k_seq,
                     k_seq_su_N=k_seq / N, k_tutti=k_tutti, k_tutti_su_N=k_tutti / N, durata_trial_s=D * soglia.BIN_S,
                     frazione_esclusi=escl if nullo == "shift" else np.nan, n_surr=N_SURR, seme=seme)
            righe.append(r)
            spettri += [dict(sessione=nome, pipeline=pipe, nullo=nullo, rango=i + 1, dati=ev[i], soglia95=soglie[i],
                             nullo_mediana=float(np.median(sur[:, i]))) for i in range(N)]
            results.log_run({k: v for k, v in r.items() if k not in ("sessione", "pipeline", "nullo", "seme")
                             and np.isfinite(v)},
                            esperimento="soglia", method="PCA", latent_dim=None, decoder=None, session=s.chiave,
                            bins="falcon", split="sessione", condition=f"2_pa_{pipe}_{nullo}", fold=None,
                            k_shot=None, H_ms=None, seed=seme)
            print(f"[{(time.time() - T0) / 60:4.1f} min] {nome} {pipe:8s} {nullo:8s} N {N}: k_seq {k_seq:3d} "
                  f"({k_seq / N:.1%}), k_tutti {k_tutti:3d}", flush=True)

df = pd.DataFrame(righe)
df.to_csv(OUT / "step2_pa.csv", index=False)
pd.DataFrame(spettri).to_csv(OUT / "step2_spettri.csv", index=False)

shift = df[df.nullo == "shift"]
r5 = bool((shift.k_seq >= 1).all())
results.log_run({"R5_si": float(r5), "k_seq_min": float(shift.k_seq.min())},
                esperimento="soglia", method="PCA", latent_dim=None, decoder=None, session=None, bins="falcon",
                split="sessione", condition="2_pa_R5", fold=None, k_shot=None, H_ms=None, seed=None)

righe_md = ["# Step 2 · Parallel Analysis", "",
            f"Commit {results.code_version()[0]}. 200 surrogati per nullo; soglia = 95° percentile dello stesso rango.",
            "k_seq = primi autovalori consecutivi sopra soglia (definizione principale); k_tutti = tutti i ranghi "
            "sopra soglia.", "",
            "| Sessione | Pipeline | Nullo | N | bin | k_seq | k_seq/N | k_tutti | k_tutti/N | durata trial (s) | "
            "spostamenti esclusi |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for r in righe:
    escl = f"{r['frazione_esclusi']:.1%}" if r["nullo"] == "shift" else "—"
    righe_md.append(f"| {r['sessione']} | {r['pipeline']} | {r['nullo']} | {r['N']} | {r['n_bin']} | {r['k_seq']} | "
                    f"{r['k_seq_su_N']:.1%} | {r['k_tutti']} | {r['k_tutti_su_N']:.1%} | {r['durata_trial_s']:.2f} | "
                    f"{escl} |")
diff = df.pivot_table(index=["sessione", "pipeline"], columns="nullo", values="k_seq")
righe_md += ["", "Differenza shuffle − circular shift (k_seq): " +
             "; ".join(f"{s} {p}: {int(v['shuffle'] - v['shift']):+d}" for (s, p), v in diff.iterrows()), "",
             f"**R5**: {'sì' if r5 else 'no'} (k_seq ≥ 1 con il circular shift in tutte e tre le sessioni e in "
             f"entrambe le pipeline; minimo {int(shift.k_seq.min())}). Soglia minima: si riportano k_PA e k_PA/N."]
(OUT / "step2_pa.md").write_text("\n".join(righe_md) + "\n")
print("\n".join(righe_md[-3:]))
print(f"[{(time.time() - T0) / 60:4.1f} min] salvato {OUT / 'step2_pa.csv'}, step2_pa.md, step2_spettri.csv")

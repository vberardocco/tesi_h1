"""Step 1a, 1b e 1e (soglia): Gallego 2018, Silvernagel 2026 e PC per il 60%, con il nullo a circular shift.

Per S1, S2 e S5, bin dei trial (senza Intertrial e senza il bin con etichetta vuota):
- 1a: radice quadrata, gaussiana σ = 50 ms, PCA senza z-score su 66 canali (20 estrazioni, semi 0-19):
      varianza dei primi 12 PC (R1). Anche con lo z-score, e con tutti i canali attivi (con e senza z-score).
- 1b: conteggi, gaussiana σ = 30 ms, PCA senza z-score su 96 canali: componenti per l'80% (R2). Anche con
      lo z-score e con tutti i canali attivi.
- 1e (a posteriori): componenti per il 60% con le stesse pipeline ed estrazioni, e con tutti i canali.
Nullo: per ogni estrazione 20 surrogati a circular shift degli stessi canali (criteri dello Step 2, durata
mediana del trial della sessione); si riporta la mediana dei surrogati e la differenza dati − nullo.

Uscite: ~/tesi_h1_work/results/soglia/step1ab_estrazioni.csv, righe nel registro (esperimento "soglia").
Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step1ab.py
"""
import time

import pandas as pd

from tesi_h1 import results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
SEMI, N_SURR = range(20), 20
METRICHE = [f"{m}{s}" for m in soglia.MISURE for s in ("", "_nullo", "_diff", "_nullo_min", "_nullo_max")] \
    + ["n_canali"]
T0 = time.time()

ANALISI = [  # (condizione, pipeline, canali per estrazione, z-score)
    ("1a_gallego", soglia.pipeline_gallego, 66, False),
    ("1a_gallego_z", soglia.pipeline_gallego, 66, True),
    ("1a_gallego_tutti", soglia.pipeline_gallego, None, False),
    ("1a_gallego_tutti_z", soglia.pipeline_gallego, None, True),
    ("1b_silvernagel", soglia.pipeline_silvernagel, 96, False),
    ("1b_silvernagel_z", soglia.pipeline_silvernagel, 96, True),
    ("1b_silvernagel_tutti", soglia.pipeline_silvernagel, None, False),
    ("1b_silvernagel_tutti_z", soglia.pipeline_silvernagel, None, True),
]

righe = []
for nome in soglia.SESSIONI:
    s = soglia.carica(nome)
    m, D = s.maschera, s.durata_trial
    _, escl = soglia.spostamenti_ammessi(len(s.counts), D)
    print(f"[{(time.time() - T0) / 60:4.1f} min] {nome}: {s.counts.shape[1]} canali, {m.sum()} bin dei trial "
          f"su {len(m)}, durata mediana del trial {D * soglia.BIN_S:.2f} s, spostamenti esclusi {escl:.1%}",
          flush=True)
    Y = {}
    for cond, pipe, n, z in ANALISI:
        if pipe not in Y:
            Y[pipe] = pipe(s.counts)
        recs = soglia.estrazioni_con_nullo(Y[pipe], m, n, SEMI if n else [0], D, zscore=z, n_surr=N_SURR)
        for r in recs:
            r.update(sessione=nome, condizione=cond, zscore=z, durata_trial_s=D * soglia.BIN_S,
                     frazione_esclusi=escl, n_bin=int(m.sum()))
        righe += recs
        summ = soglia.registra(recs, METRICHE + ["durata_trial_s", "frazione_esclusi", "n_bin"],
                               esperimento="soglia", method="PCA", latent_dim=None, decoder=None,
                               session=s.chiave, bins="falcon", split="sessione", condition=cond, fold=None,
                               k_shot=None, H_ms=None)
        print(f"   {cond:24s} var12 {summ['var12_mediana']:5.1f} (nullo {summ['var12_nullo_mediana']:5.1f}, "
              f"diff {summ['var12_diff_mediana']:+5.1f})  n80 {summ['n80_mediana']:5.1f} "
              f"(nullo {summ['n80_nullo_mediana']:5.1f})  n60 {summ['n60_mediana']:5.1f} "
              f"(nullo {summ['n60_nullo_mediana']:5.1f})", flush=True)

cols = ["sessione", "condizione", "zscore", "seme", "n_canali", "n_bin", "durata_trial_s", "frazione_esclusi"]
df = pd.DataFrame(righe)
df = df[cols + [c for c in df.columns if c not in cols]]
df.to_csv(OUT / "step1ab_estrazioni.csv", index=False)
print(f"[{(time.time() - T0) / 60:4.1f} min] salvato {OUT / 'step1ab_estrazioni.csv'} ({len(df)} righe)")

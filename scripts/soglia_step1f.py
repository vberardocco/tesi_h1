"""Step 1f (soglia, esplorativa, aggiunta il 3/11 dopo aver visto i risultati): due gruppi di canali.

Ipotesi di lavoro, non un fatto: il taglio a 88 (indice originale < 88 contro ≥ 88) potrebbe separare i due
array, ma i file NWB non hanno una tabella degli elettrodi. Il verdetto R1 resta quello di 1a, su tutti i canali
attivi: nessun gruppo si sceglie per raggiungere la soglia.

Per S1, S2, S5 e per ogni gruppo (sotto88, da88, tutti): pipeline 1a (radice quadrata, gaussiana σ = 50 ms,
bin dei trial), 66 canali, 20 estrazioni (semi 0-19), nullo a circular shift con 20 surrogati per estrazione.
- frequenza mediana dei canali del gruppo (Hz); quota della varianza nei 5 canali più variabili del gruppo, e
  mediana sulle estrazioni della stessa quota tra i 66 estratti;
- R1 (varianza dei primi 12 PC) su dati e nullo, differenza per estrazione: senza z-score, con z-score, e senza
  i 10 canali più variabili del gruppo (estrazioni dai canali rimasti, senza z-score).

Uscite: ~/tesi_h1_work/results/soglia/step1f.csv e step1f.md; righe nel registro.
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step1f.py
"""
import time

import numpy as np
import pandas as pd

from tesi_h1 import results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
SEMI, N_SURR, N = range(20), 20, 66
T0 = time.time()
VARIANTI = {"noz": (False, False), "z": (True, False), "senza10": (False, True)}

righe, sintesi = [], []
for nome in soglia.SESSIONI:
    s = soglia.carica(nome)
    m, D = s.maschera, s.durata_trial
    Y = soglia.pipeline_gallego(s.counts)
    var = Y[m].var(0, ddof=1)
    hz = s.rate_hz
    gruppi = {"sotto88": np.flatnonzero(s.attivi < 88), "da88": np.flatnonzero(s.attivi >= 88),
              "tutti": np.arange(len(s.attivi))}
    for g, col in gruppi.items():
        base = dict(sessione=nome, gruppo=g, n_canali_gruppo=len(col), freq_mediana_hz=float(np.median(hz[col])),
                    quota5_gruppo=100 * soglia.quota_piu_variabili(var[col], 5))
        for v, (z, senza10) in VARIANTI.items():
            c = col[np.argsort(var[col])[:-10]] if senza10 else col
            c = np.sort(c)
            recs = soglia.estrazioni_con_nullo(Y[:, c], m, N, SEMI, D, zscore=z, n_surr=N_SURR,
                                               misure={"var12": soglia.MISURE["var12"]})
            for r in recs:
                sel = c[soglia.estrai(len(c), N, np.random.default_rng(r["seme"]))]
                r.update(quota5_estrazione=100 * soglia.quota_piu_variabili(var[sel], 5), variante=v, **base)
            righe += recs
            summ = soglia.registra(recs, ["var12", "var12_nullo", "var12_diff", "quota5_estrazione",
                                          "freq_mediana_hz", "quota5_gruppo", "n_canali_gruppo"],
                                   esperimento="soglia", method="PCA", latent_dim=None, decoder=None,
                                   session=s.chiave, bins="falcon", split="sessione", condition=f"1f_{g}_{v}",
                                   fold=None, k_shot=None, H_ms=None)
            sintesi.append(dict(**base, variante=v, **summ))
            print(f"[{(time.time() - T0) / 60:4.1f} min] {nome} {g:8s} {v:8s} ({len(c)} canali): R1 "
                  f"{summ['var12_mediana']:5.1f}, nullo {summ['var12_nullo_mediana']:5.1f}, diff "
                  f"{summ['var12_diff_mediana']:+5.1f}; freq {base['freq_mediana_hz']:.1f} Hz, "
                  f"quota5 {base['quota5_gruppo']:.1f}%", flush=True)

pd.DataFrame(righe).to_csv(OUT / "step1f.csv", index=False)
S = pd.DataFrame(sintesi)


def mmm(r, k, fmt="{:.1f}"):
    return f"{fmt.format(r[k + '_mediana'])} [{fmt.format(r[k + '_min'])}-{fmt.format(r[k + '_max'])}]"


md = ["# Step 1f · Due gruppi di canali (esplorativa, a posteriori)", "",
      f"Commit {results.code_version()[0]}. Analisi aggiunta il 3/11 dopo aver visto i risultati: non cambia il "
      "verdetto R1, che resta calcolato su tutti i canali attivi (1a). Il taglio a 88 è un'ipotesi: i file NWB non "
      "hanno una tabella degli elettrodi, quindi i gruppi non vanno chiamati 'i due array'.", "",
      "Pipeline 1a, 66 canali, 20 estrazioni, nullo a circular shift (20 surrogati per estrazione). Valori: mediana "
      "[min-max] sulle estrazioni; la differenza è dati − nullo, estrazione per estrazione.", "",
      "| Sessione | Gruppo | canali | freq. mediana (Hz) | quota 5 più variabili (%) | variante | R1 dati (%) | "
      "R1 nullo (%) | dati − nullo (punti) |",
      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for _, r in S.iterrows():
    md.append(f"| {r.sessione} | {r.gruppo} | {r.n_canali_gruppo} | {r.freq_mediana_hz:.1f} | {r.quota5_gruppo:.1f} | "
              f"{r.variante} | {mmm(r, 'var12')} | {mmm(r, 'var12_nullo')} | {mmm(r, 'var12_diff', '{:+.1f}')} |")
md += ["", "Varianti: noz = senza z-score; z = con z-score; senza10 = senza i 10 canali più variabili del gruppo "
       "(senza z-score)."]
(OUT / "step1f.md").write_text("\n".join(md) + "\n")
print(f"salvato {OUT / 'step1f.csv'} e step1f.md")

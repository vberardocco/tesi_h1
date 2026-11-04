"""Step 1g (soglia, esplorativa, aggiunta il 3/11 dopo aver visto i risultati): Truffatore e Frankenstein.

Non cambia nessun verdetto R1-R7 e non è nelle regole committate. Pipeline 1a (radice quadrata, gaussiana
σ = 50 ms) su S1, S2 e S5, senza Intertrial e senza il bin con etichetta vuota, tutti i bin dei trial; nullo a
circular shift con 20 surrogati per estrazione e la durata mediana del trial di ogni sessione.

- Truffatore: canali scelti solo dalla varianza (A: 12 più variabili + 54 meno variabili; B: 66 contigui in
  ordine di varianza con il rapporto max/min più piccolo). Quota della varianza nei 12 più variabili del gruppo,
  R1 sui dati e sul nullo; r² tra quella quota e R1 su 200 estrazioni casuali di 66 canali. A e B non sono
  valori di H1: mostrano solo quanto R1 dipende dalle differenze di varianza.
- Frankenstein (20 estrazioni, semi 0-19): segmenti di fase dentro ogni trial (scartato il primo se è Release),
  chiave = fase (Presentation con la fase successiva) + occorrenza nel trial. Dati veri, fasi da trial diversi
  (per canale e segmento, la stessa chiave da un altro trial) e Frankenstein (66 indici distinti tra i canali
  attivi in tutte e tre le sessioni, 22 per sessione, sulla struttura dei trial di S1). R1 con e senza z-score;
  quota = (fasi da trial diversi − nullo) / (dati − nullo), non lineare. Dati, mescolati e nullo usano i bin dei
  segmenti (i bin dei trial senza il Release iniziale di ogni trial).
- Controllo: per canale cov(media dei trial pari, media dei dispari) / varianza del singolo trial, mediana tra
  canali, con l'allineamento fase per fase e dal solo inizio del trial.

Uscite: ~/tesi_h1_work/results/soglia/step1g.csv e step1g.md; righe nel registro.
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_step1g.py
"""
import time

import numpy as np
import pandas as pd

from tesi_h1 import results, soglia

OUT = results.RESULTS / "soglia"
OUT.mkdir(parents=True, exist_ok=True)
SEMI, N_SURR = range(20), 20
T0 = time.time()
KEYS = dict(esperimento="soglia", method="PCA", latent_dim=None, decoder=None, bins="falcon", split="sessione",
            fold=None, k_shot=None, H_ms=None)


def log(msg):
    print(f"[{(time.time() - T0) / 60:4.1f} min] {msg}", flush=True)


sess, chiavi, trucchi, controlli = {}, {}, {}, {}
for nome in soglia.SESSIONI:
    s = soglia.carica(nome)
    d = soglia.Dati1g(Y=soglia.pipeline_gallego(s.counts), fase=s.fase, trial=s.trial, attivi=s.attivi,
                      maschera=s.maschera)
    sess[nome], chiavi[nome] = d, s.chiave
    t = soglia.truffatore(d.Y, d.maschera, d.durata, n_surr=N_SURR, n_casuali=200)
    trucchi[nome] = t
    results.log_run(t, condition="1g_truffatore", session=s.chiave, seed=None, **KEYS)
    c = {"controllo_fase": float(np.median(soglia.controllo_pari_dispari(d.Y, d.segs, "fase"))),
         "controllo_inizio": float(np.median(soglia.controllo_pari_dispari(d.Y, d.segs, "inizio"))),
         "n_segmenti": len(d.segs), "n_bin_segmenti": len(d.righe), "durata_trial_s": d.durata * soglia.BIN_S}
    controlli[nome] = c
    results.log_run(c, condition="1g_controllo", session=s.chiave, seed=None, **KEYS)
    log(f"{nome}: {len(d.segs)} segmenti, {len(d.righe)} bin; Truffatore A {t['A_dati']:.1f}/{t['A_nullo']:.1f}, "
        f"B {t['B_dati']:.1f}/{t['B_nullo']:.1f}, r² {t['r2']:.2f}; controllo fase {c['controllo_fase']:.3f}, "
        f"inizio {c['controllo_inizio']:.3f}")

recs = []
for seme in SEMI:
    recs.append(soglia.frankenstein_1g(sess, seme, n_canali=66, n_surr=N_SURR, struttura="S1"))
    if seme in (0, 9, 19):
        log(f"Frankenstein, estrazione {seme} fatta")
df = pd.DataFrame(recs)
for z in ("", "_z"):                                                   # differenze per estrazione
    for nome in sess:
        df[f"{nome}_dati_meno_nullo{z}"] = df[f"{nome}_dati{z}"] - df[f"{nome}_nullo{z}"]
        df[f"{nome}_mescolati_meno_nullo{z}"] = df[f"{nome}_mescolati{z}"] - df[f"{nome}_nullo{z}"]
    df[f"frank_meno_nullo{z}"] = df[f"frank{z}"] - df[f"frank_nullo{z}"]
df.to_csv(OUT / "step1g.csv", index=False)
for nome in sess:
    cols = [c for c in df.columns if c.startswith(nome + "_")]
    soglia.registra(df[["seme"] + cols].rename(columns=lambda c: c.replace(nome + "_", "")).to_dict("records"),
                    [c.replace(nome + "_", "") for c in cols], condition="1g_frankenstein_sessione",
                    session=chiavi[nome], **KEYS)
fcols = [c for c in df.columns if c.startswith("frank")]
soglia.registra(df[["seme"] + fcols].to_dict("records"), fcols, condition="1g_frankenstein", session=None, **KEYS)


def mmm(v, fmt="{:.1f}"):
    med, lo, hi = soglia.riassunto(v)
    return f"{fmt.format(med)} [{fmt.format(lo)}-{fmt.format(hi)}]"


md = ["# Step 1g · Truffatore e Frankenstein (esplorativa, a posteriori)", "",
      f"Commit {results.code_version()[0]}. Aggiunta il 3/11 dopo aver visto i risultati: non cambia nessun "
      "verdetto R1-R7 e non è nelle regole committate. Pipeline 1a; nullo a circular shift, 20 surrogati per "
      "estrazione; valori in % della varianza (R1 = primi 12 PC).", "",
      "## Truffatore (canali scelti solo dalla varianza; non sono valori di H1)", "",
      "| Sessione | Gruppo | quota dei 12 più variabili (%) | max/min varianza | R1 dati | R1 nullo | dati − nullo |",
      "| --- | --- | --- | --- | --- | --- | --- |"]
for nome, t in trucchi.items():
    for g in ("A", "B"):
        md.append(f"| {nome} | {g} | {t[g + '_quota12']:.1f} | {t[g + '_rapporto_var']:.1f} | {t[g + '_dati']:.1f} | "
                  f"{t[g + '_nullo']:.1f} | {t[g + '_dati'] - t[g + '_nullo']:+.1f} |")
md += ["", "Estrazioni casuali di 66 canali (200): r² tra la quota dei 12 più variabili e R1 sui dati: " +
       "; ".join(f"{n} {t['r2']:.2f} (mediane: quota {t['casuali_quota12_mediana']:.1f}%, R1 "
                 f"{t['casuali_dati_mediana']:.1f}%)" for n, t in trucchi.items()), "",
       "## Frankenstein (66 canali, 20 estrazioni; mediana [min-max])", ""]
for z, titolo in (("", "senza z-score"), ("_z", "con z-score")):
    md += [f"### R1 {titolo}", "",
           "| Sessione | dati | fasi da trial diversi | nullo | dati − nullo | mescolati − nullo | quota |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for nome in sess:
        md.append(f"| {nome} | {mmm(df[f'{nome}_dati{z}'])} | {mmm(df[f'{nome}_mescolati{z}'])} | "
                  f"{mmm(df[f'{nome}_nullo{z}'])} | {mmm(df[f'{nome}_dati_meno_nullo{z}'], '{:+.1f}')} | "
                  f"{mmm(df[f'{nome}_mescolati_meno_nullo{z}'], '{:+.1f}')} | "
                  f"{mmm(100 * df[f'{nome}_quota{z}'], '{:.0f}%')} |")
    md += ["", f"Frankenstein (22 canali da ciascuna sessione, struttura di S1): {mmm(df[f'frank{z}'])}; suo nullo "
           f"{mmm(df[f'frank_nullo{z}'])}; differenza {mmm(df[f'frank_meno_nullo{z}'], '{:+.1f}')}.", ""]
casi = {nome: {k: int(df[f"{nome}_casi_{k}"].sum()) for k in ("chiave", "fase", "stesso")} for nome in sess}
fc = {k: int(df[f"frank_casi_{k}"].sum()) for k in ("chiave", "fase", "media")}
md += ["Casi (canale × segmento, somma sulle 20 estrazioni). Fasi da trial diversi: " +
       "; ".join(f"{n} stessa chiave {c['chiave']}, stessa fase {c['fase']}, trial stesso {c['stesso']}"
                 for n, c in casi.items()) +
       f". Frankenstein: stessa chiave {fc['chiave']}, stessa fase {fc['fase']}, media del canale {fc['media']}.", "",
       "La quota non è lineare: nel collaudo uno scenario a metà tra compito e struttura interna dà circa il 30%. "
       "Le dimensioni sopra il nullo non si contano nelle versioni mescolate (canali che pescano lo stesso trial "
       "conservano una piccola correlazione). Mescolando i trial si perde la parte che richiede la registrazione "
       "simultanea, ma anche il segnale specifico di ogni condizione; la deriva lenta comune e il rumore comune "
       "tra canali restano possibili.", "",
       "## Controllo: cov(media pari, media dispari) / varianza del singolo trial (mediana tra canali)", "",
       "| Sessione | fase per fase | dal solo inizio del trial |", "| --- | --- | --- |"]
for nome, c in controlli.items():
    md.append(f"| {nome} | {100 * c['controllo_fase']:.1f}% | {100 * c['controllo_inizio']:.1f}% |")
md += ["", "L'allineamento dal solo inizio del trial non si usa per il Frankenstein."]
(OUT / "step1g.md").write_text("\n".join(md) + "\n")
log(f"salvato {OUT / 'step1g.csv'} e step1g.md")

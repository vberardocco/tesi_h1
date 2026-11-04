"""Step 1-2 (soglia): tabella dei confronti con la letteratura e verdetti R1-R6, solo dal registro.

Legge ~/tesi_h1_work/results/h1_runs.csv (esperimento "soglia", righe di riassunto con seed vuoto) e scrive
~/tesi_h1_work/results/soglia/step1_confronti.csv e step1_confronti.md. I verdetti seguono
docs/soglia/regole_decisione.md (commit 7cde125) e si registrano come numeri (condizione "1_verdetti").
Il nullo accanto a 1a e 1b è una colonna in più, non è nelle regole committate. 1e è a posteriori.
Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_tabelle.py
"""
import numpy as np
import pandas as pd

from tesi_h1 import results, soglia

OUT = results.RESULTS / "soglia"
NOMI = list(soglia.SESSIONI)
R = results.load_runs()
R = R[(R.esperimento == "soglia") & R.seed.isna()]


def val(cond, nome, metrica):
    d = R[(R.condition == cond) & (R.session == soglia.CHIAVI[nome]) & (R.metrica == metrica)]
    if len(d) != 1:
        raise KeyError(f"{cond} {nome} {metrica}: {len(d)} righe")
    return float(d.valore.iloc[0])


def mmm(cond, nome, m):
    return tuple(val(cond, nome, f"{m}_{s}") for s in ("mediana", "min", "max"))


def fmt(t, f="{:.1f}"):
    return f"{f.format(t[0])} [{f.format(t[1])}-{f.format(t[2])}]"


def v_r1(x):
    return "in linea" if x >= 60 else "sotto"


def v_r2(x):
    return "in linea" if 31 <= x <= 38 else ("più alta" if x > 38 else "più bassa")


def v_r3(x, lo, hi):
    return "in linea" if lo <= x <= hi else ("più alta" if x > hi else "più bassa")


righe = []
# (regola, fonte, criterio, valore fonte, condizione, misura, ha_nullo, verdetto, scala %)
SPEC = [
    ("R1", "Gallego 2018", "varianza dei primi 12 PC, 66 canali, radice, σ 50 ms, senza z-score (%)",
     "≥ 60 (media 73,4 ± 6,5)", "1a_gallego", "var12", True, v_r1),
    ("R2", "Silvernagel 2026", "componenti per l'80%, 96 canali, σ 30 ms, senza z-score", "31-38",
     "1b_silvernagel", "n80", True, v_r2),
    ("R3", "Oby 2019", "dimensioni FA per il 95% condiviso, 90 canali, 45 ms, K*", "5-11 (media 8,4)",
     "1c_oby", "dim95_Kstar", False, lambda x: v_r3(x, 5, 11)),
    ("R3", "Degenhart 2020", "dimensioni FA per il 95% condiviso, 75 canali, 45 ms, K*", "4-8",
     "1c_degenhart", "dim95_Kstar", False, lambda x: v_r3(x, 4, 8)),
    ("R4", "Degenhart 2020", "quota condivisa di popolazione, 75 canali, 45 ms, K*, senza z-score", "32%",
     "1c_degenhart", "quota_pop", False, None),
    # varianti e analisi a posteriori (nessun verdetto)
    ("—", "variante 1a", "come R1 con z-score", "—", "1a_gallego_z", "var12", True, None),
    ("—", "variante 1a", "come R1 con tutti i canali attivi", "—", "1a_gallego_tutti", "var12", True, None),
    ("—", "variante 1a", "come R1 con tutti i canali attivi e z-score", "—", "1a_gallego_tutti_z", "var12", True, None),
    ("—", "variante 1b", "come R2 con z-score", "—", "1b_silvernagel_z", "n80", True, None),
    ("—", "variante 1b", "come R2 con tutti i canali attivi", "—", "1b_silvernagel_tutti", "n80", True, None),
    ("—", "variante 1b", "come R2 con tutti i canali attivi e z-score", "—", "1b_silvernagel_tutti_z", "n80", True,
     None),
    ("—", "variante 1c", "Oby con K = 10", "—", "1c_oby", "dim95_K10", False, None),
    ("—", "variante 1c", "Oby con K = 20", "—", "1c_oby", "dim95_K20", False, None),
    ("—", "variante 1c", "Oby con K*, senza z-score", "—", "1c_oby", "dim95_Kstar_noz", False, None),
    ("—", "variante 1c", "Degenhart con K = 10", "—", "1c_degenhart", "dim95_K10", False, None),
    ("—", "variante 1c", "Degenhart con K = 20", "—", "1c_degenhart", "dim95_K20", False, None),
    ("—", "variante 1c", "Degenhart con K*, senza z-score", "—", "1c_degenhart", "dim95_Kstar_noz", False, None),
    ("—", "variante 1c", "quota condivisa di popolazione, 90 canali", "—", "1c_oby", "quota_pop", False, None),
    ("—", "variante 1c", "quota condivisa per canale, mediana, 75 canali", "—", "1c_degenhart",
     "quota_canali_mediana", False, None),
    ("1e*", "Gallego 2018 / Silvernagel 2026", "PC per il 60%, pipeline 1a, 66 canali",
     "m = 12 (Gallego); 16 e 13 (Silvernagel)", "1a_gallego", "n60", True, None),
    ("1e*", "Silvernagel 2026", "PC per il 60%, pipeline 1b, 96 canali", "16 e 13", "1b_silvernagel", "n60", True,
     None),
    ("1e*", "—", "PC per il 60%, pipeline 1a, tutti i canali attivi", "—", "1a_gallego_tutti", "n60", True, None),
    ("1e*", "—", "PC per il 60%, pipeline 1b, tutti i canali attivi", "—", "1b_silvernagel_tutti", "n60", True, None),
]

verdetti = {n: {} for n in NOMI}
for regola, fonte, criterio, vf, cond, m, nullo, vfun in SPEC:
    for nome in NOMI:
        x = mmm(cond, nome, m)
        r = dict(regola=regola, fonte=fonte, criterio=criterio, valore_fonte=vf, sessione=nome, condizione=cond,
                 misura=m, mediana=x[0], min=x[1], max=x[2])
        if nullo:
            tutti = cond.endswith("tutti") or cond.endswith("tutti_z")
            if tutti:                                                     # un solo valore: nullo = 20 surrogati
                r.update(nullo_mediana=val(cond, nome, f"{m}_nullo_mediana"),
                         nullo_min=val(cond, nome, f"{m}_nullo_min_mediana"),
                         nullo_max=val(cond, nome, f"{m}_nullo_max_mediana"))
            else:
                r.update(zip(("nullo_mediana", "nullo_min", "nullo_max"), mmm(cond, nome, f"{m}_nullo")))
            r.update(zip(("diff_mediana", "diff_min", "diff_max"), mmm(cond, nome, f"{m}_diff")))
        if cond.startswith("1c"):
            r["K_star"] = int(val(cond, nome, "K_star_mediana"))
        if vfun:
            r["verdetto"] = vfun(x[0])
            verdetti[nome][f"{regola}_{fonte}"] = r["verdetto"]
        if regola == "R1":
            r["in_73_4_pm_2sd"] = bool(60.4 <= x[0] <= 86.4)
        righe.append(r)
df = pd.DataFrame(righe)
df.to_csv(OUT / "step1_confronti.csv", index=False)

for nome in NOMI:                                                       # verdetti nel registro, come numeri
    v = verdetti[nome]
    cod = {"più bassa": -1.0, "sotto": -1.0, "in linea": 0.0, "più alta": 1.0}
    results.log_run({"R1_gallego": cod[v["R1_Gallego 2018"]], "R2_silvernagel": cod[v["R2_Silvernagel 2026"]],
                     "R3_oby": cod[v["R3_Oby 2019"]], "R3_degenhart": cod[v["R3_Degenhart 2020"]],
                     "R3_entrambe_in_linea": float(v["R3_Oby 2019"] == "in linea" and v["R3_Degenhart 2020"] == "in linea"),
                     "R1_in_73_4_pm_2sd": float(60.4 <= val("1a_gallego", nome, "var12_mediana") <= 86.4)},
                    esperimento="soglia", method=None, latent_dim=None, decoder=None, session=soglia.CHIAVI[nome],
                    bins="falcon", split="sessione", condition="1_verdetti", fold=None, k_shot=None, H_ms=None,
                    seed=None)

# Markdown
pa = pd.read_csv(OUT / "step2_pa.csv")
sat = R[R.condition.str.startswith("1d_saturazione_") & ~R.condition.str.contains("_N")]


def cella(r, k="", f="{:.1f}"):
    return fmt((r[f"{k}mediana"], r[f"{k}min"], r[f"{k}max"]), f)


md = ["# Step 1 · Confronti di dimensionalità alla pari", "",
      f"Commit {results.code_version()[0]}. Bin di FALCON (replica rep/19250108T110520 e sessioni S2, S5), canali "
      "attivi ≥ 0,5 Hz, bin dei trial senza Intertrial e senza il bin con etichetta vuota. Valori: mediana "
      "[min-max] su 20 estrazioni di canali (semi 0-19); con 'tutti i canali' un solo valore. Nullo: circular "
      "shift indipendente per canale (criteri dello Step 2), 20 surrogati per estrazione; si riporta la mediana "
      "sulle estrazioni della mediana dei surrogati e la differenza dati − nullo calcolata estrazione per "
      "estrazione. Il nullo è una colonna in più: non è nelle regole committate (7cde125) e non cambia i verdetti.",
      "", "## Regole R1-R4", "",
      "| Regola | Fonte | Criterio | Valore della fonte | S1 | S2 | S5 | nullo S1 / S2 / S5 | dati − nullo S1 / S2 / S5 "
      "| Verdetto S1 / S2 / S5 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for (regola, fonte, criterio, vf, cond, m, nullo, vfun) in SPEC:
    if regola not in ("R1", "R2", "R3", "R4"):
        continue
    d = df[(df.condizione == cond) & (df.misura == m)].set_index("sessione")
    f = "{:.1%}" if m.startswith("quota") else "{:.1f}"
    nul = " / ".join(f.format(d.loc[n, "nullo_mediana"]) for n in NOMI) if nullo else "—"
    dif = " / ".join(fmt((d.loc[n, "diff_mediana"], d.loc[n, "diff_min"], d.loc[n, "diff_max"]), "{:+.1f}")
                     for n in NOMI) if nullo else "—"
    ver = " / ".join(d.loc[n, "verdetto"] for n in NOMI) if vfun else "nessun verdetto (R4)"
    extra = f" (K* = {', '.join(str(int(d.loc[n, 'K_star'])) for n in NOMI)})" if cond.startswith("1c") else ""
    md.append(f"| {regola} | {fonte} | {criterio}{extra} | {vf} | " +
              " | ".join(cella(d.loc[n], "", f) for n in NOMI) + f" | {nul} | {dif} | {ver} |")
d = df[(df.condizione == "1a_gallego") & (df.misura == "var12")].set_index("sessione")
r3 = {n: verdetti[n]["R3_Oby 2019"] == "in linea" and verdetti[n]["R3_Degenhart 2020"] == "in linea" for n in NOMI}
md += ["", "R3 richiede entrambe le condizioni (Oby 5-11 a 90 canali e Degenhart 4-8 a 75 canali): " + ", ".join(
    f"{n} {'in linea' if r3[n] else 'non in linea'}" for n in NOMI) + ". K* è il massimo della curva di "
    "cross-validation media su 5 estrazioni (semi 0-4); i K* delle singole estrazioni sono in step1c_cv.csv."]
md += ["", "R1, banda 73,4 ± 2 × 6,5% (60,4-86,4%): " + ", ".join(
    f"{n} {'dentro' if d.loc[n, 'in_73_4_pm_2sd'] else 'fuori'}" for n in NOMI) + ".", "",
    "## Varianti (senza verdetto)", "",
    "| Fonte | Criterio | S1 | S2 | S5 | nullo S1 / S2 / S5 | dati − nullo S1 / S2 / S5 |",
    "| --- | --- | --- | --- | --- | --- | --- |"]
for (regola, fonte, criterio, vf, cond, m, nullo, vfun) in SPEC:
    if regola != "—":
        continue
    d = df[(df.condizione == cond) & (df.misura == m) & (df.criterio == criterio)].set_index("sessione")
    f = "{:.1%}" if m.startswith("quota") else "{:.1f}"
    nul = " / ".join(f.format(d.loc[n, "nullo_mediana"]) for n in NOMI) if nullo else "—"
    dif = " / ".join(f"{d.loc[n, 'diff_mediana']:+.1f}" for n in NOMI) if nullo else "—"
    md.append(f"| {fonte} | {criterio} | " + " | ".join(cella(d.loc[n], "", f) for n in NOMI) + f" | {nul} | {dif} |")
md += ["", "## 1e · PC per il 60% (analisi a posteriori, non sostituisce R1)", "",
       "Gallego 2018 sceglie m = 12 perché garantisce \"at least 60%\" in tutti i dataset, con una media del "
       "73,4%: molti loro dataset arrivano al 60% con meno di 12 PC. Silvernagel 2026 (p. 7): 16 e 13 per le "
       "scimmie O e U con la soglia al 60%.", "",
       "| Criterio | Valore della fonte | S1 | S2 | S5 | nullo S1 / S2 / S5 [min-max] | dati − nullo S1 / S2 / S5 |",
       "| --- | --- | --- | --- | --- | --- | --- |"]
for (regola, fonte, criterio, vf, cond, m, nullo, vfun) in SPEC:
    if regola != "1e*":
        continue
    d = df[(df.condizione == cond) & (df.misura == m)].set_index("sessione")
    nul = " / ".join(fmt((d.loc[n, "nullo_mediana"], d.loc[n, "nullo_min"], d.loc[n, "nullo_max"])) for n in NOMI)
    dif = " / ".join(fmt((d.loc[n, "diff_mediana"], d.loc[n, "diff_min"], d.loc[n, "diff_max"]), "{:+.1f}")
                     for n in NOMI)
    md.append(f"| {criterio} | {vf} | " + " | ".join(cella(d.loc[n]) for n in NOMI) + f" | {nul} | {dif} |")
md += ["", "Con tutti i canali il nullo è su 20 surrogati: mediana [min-max] dei surrogati.", "",
       "## R5 · Parallel Analysis (Step 2)", "",
       "| Sessione | Pipeline | N | k_PA (circular shift) | k_PA/N | k_PA (shuffle di Altan) |",
       "| --- | --- | --- | --- | --- | --- |"]
for (n, p), g in pa.groupby(["sessione", "pipeline"], sort=False):
    sh, su = g[g.nullo == "shift"].iloc[0], g[g.nullo == "shuffle"].iloc[0]
    md.append(f"| {n} | {p} | {sh.N} | {sh.k_seq} | {sh.k_seq_su_N:.1%} | {su.k_seq} |")
r5 = (pa[pa.nullo == "shift"].k_seq >= 1).all()
md += ["", f"R5: {'sì' if r5 else 'no'} (soglia minima k_PA ≥ 1 in tutte le sessioni e pipeline). Dettagli in "
       "step2_pa.md.", "", "## R6 · Saturazione (1d, solo S1, N = 20-160)", "",
       "| Misura | AIC lineare | AIC potenza | AIC plateau | Verdetto |", "| --- | --- | --- | --- | --- |"]
for cond in sorted(sat.condition.unique()):
    g = sat[sat.condition == cond].set_index("metrica").valore
    md.append(f"| {cond.replace('1d_saturazione_', '')} | {g['aic_lineare']:.2f} | {g['aic_potenza']:.2f} | "
              f"{g['aic_plateau']:.2f} | {'satura' if g['R6_satura'] else 'non satura nel range osservato'} |")
md += ["", "Figura: step1_saturazione.png."]
(OUT / "step1_confronti.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

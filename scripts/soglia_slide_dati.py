"""Step 7 (soglia): i numeri e le citazioni delle slide, ognuno con la sua fonte.

Scrive ~/tesi_h1_work/results/soglia/slide/slide_dati.json (letto da scripts/soglia_slide.js) e
~/tesi_h1_work/results/soglia/tracciabilita.md. Nessun numero delle slide è scritto a mano nello script delle slide:
viene da qui, e qui ogni valore è letto da un file. Fonti, in ordine di preferenza:
- il registro results/h1_runs.csv (esperimento "soglia" e gli altri run registrati);
- tabelle in results/ o in rep/tabelle/ (repliche con i bin di FALCON);
- uscite dei notebook già eseguiti (notebooks/*.ipynb, rep/*/02_rep.out.ipynb), con l'etichetta dei bin;
- per i valori della letteratura, docs/soglia/prompt.md (citazioni già verificate sui PDF).
Le citazioni sono brevi estratti, identici a docs/soglia/prompt.md: lo script si ferma se uno non c'è.

Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_slide_dati.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from tesi_h1 import results

GIT = Path.home() / "tesi_h1_git"
WORK = Path.home() / "tesi_h1_work"
OUT = results.RESULTS / "soglia" / "slide"
OUT.mkdir(parents=True, exist_ok=True)
CHIAVI = {"S1": "S1_set_1", "S2": "S2_set_1", "S5": "S5_set_1"}
SESS = list(CHIAVI)
V, CIT = {}, []


def it(x, nd=1, segno=False):
    """Numero all'italiana: virgola decimale, meno tipografico; None = valore mancante."""
    if x is None:
        return "—"
    s = f"{abs(x):.{nd}f}".replace(".", ",")
    return ("−" if x < 0 and float(s.replace(",", ".")) != 0 else ("+" if segno and x > 0 else "")) + s


def put(key, v, nd, slide, fonte, registro, nota="", segno=False, testo=None):
    if key in V:
        raise KeyError(f"chiave doppia: {key}")
    if isinstance(v, (list, tuple)):
        t = [it(x, nd, segno) for x in v]
    else:
        t = it(v, nd, segno) if testo is None else testo
    V[key] = dict(v=v, t=t if testo is None else testo, slide=slide, fonte=fonte, registro=registro, nota=nota)


# --------------------------------------------------------------------------------------------
# Lettori
# --------------------------------------------------------------------------------------------
R = results.load_runs()
RS = R[R.esperimento == "soglia"]


def reg(cond, sess, metrica, seed="na"):
    d = RS[(RS.condition == cond) & (RS.metrica == metrica)]
    d = d[d.session.isna()] if sess is None else d[d.session == CHIAVI.get(sess, sess)]
    d = d[d.seed.isna()] if seed == "na" else d[d.seed == seed]
    if len(d) != 1:
        raise KeyError(f"registro: {cond} {sess} {metrica} seed={seed}: {len(d)} righe")
    return float(d.valore.iloc[0])


def reg3(cond, metrica, seed="na"):
    return [reg(cond, s, metrica, seed) for s in SESS]


CONF = pd.read_csv(GIT / "rep/tabelle/confronto.csv")


def conf(sezione, misura):
    d = CONF[CONF.sezione.str.startswith(sezione) & (CONF.misura == misura)]
    if len(d) != 1:
        raise KeyError(f"confronto.csv: {sezione} / {misura}: {len(d)} righe")
    return [float(re.match(r"-?[\d.]+", str(d.iloc[0][c])).group()) for c in ("rif. S1", "S2", "S5")]


def nb_out(path, *marcatori):
    nb = json.load(open(path))
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            t = "".join(o.get("text", "")) if "text" in o else "".join(o.get("data", {}).get("text/plain", ""))
            if all(m in t for m in marcatori):
                return t
    raise KeyError(f"{path}: nessuna uscita con {marcatori}")


def cerca(testo, regex, fonte, n=1):
    m = re.search(regex, testo, re.S)
    if not m:
        raise KeyError(f"{fonte}: non trovo {regex!r}")
    return [float(m.group(i)) for i in range(1, n + 1)] if n > 1 else float(m.group(1))


PROMPT = (GIT / "docs/soglia/prompt.md").read_text().replace("\\~", "~").replace("\\[", "[").replace("\\]", "]").replace("\\*", "*")


def lett(regex, n=1):
    return cerca(PROMPT, regex, "docs/soglia/prompt.md", n)


def cit(key, testo, autore, dove, slide):
    if testo not in PROMPT:
        sys.exit(f"citazione {key} non identica a docs/soglia/prompt.md: {testo!r}")
    if len(testo.split()) >= 15:
        sys.exit(f"citazione {key} troppo lunga ({len(testo.split())} parole)")
    CIT.append(dict(key=key, testo=testo, autore=autore, dove=dove, slide=slide))


# --------------------------------------------------------------------------------------------
# Slide 3 · Dataset
# --------------------------------------------------------------------------------------------
readme = (GIT / "README.md").read_text()
put("unita", cerca(readme, r"(\d+) unità multi-unit", "README.md"), 0, [3], "README.md (dati: 176 unità multi-unit)", False)
put("unita_falcon", lett(r"Il paper FALCON riporta (\d+) canali"), 0, [3], "docs/soglia/prompt.md (paper FALCON)", False)
io_doc = (GIT / "src/tesi_h1/io.py").read_text()
put("array_n", cerca(io_doc, r"registrata da (\d+) array", "io.py"), 0, [3], "src/tesi_h1/io.py (descrizione del dataset)", False)
put("dof", cerca(io_doc, r"Human (\d+)DoF", "io.py"), 0, [3, 11], "src/tesi_h1/io.py (descrizione del dataset)", False)
put("fasi", reg("3_orologio", "S1", "n_classi", seed=0), 0, [3, 9], "registro: soglia / 3_orologio / n_classi", True)
put("caso", reg("3_orologio", "S1", "caso", seed=0), 1, [9], "registro: soglia / 3_orologio / caso", True)
step4 = (results.RESULTS / "soglia/step4_robustezza.md").read_text()
put("condizioni", cerca(step4, r"\((\d+) condizioni", "results/soglia/step4_robustezza.md"), 0, [3], "results/soglia/step4_robustezza.md", False)
ses = pd.read_csv(results.RESULTS / "sessions.csv")
put("held_in", int((ses.gruppo == "held_in").sum()), 0, [3], "results/sessions.csv (gruppo held_in)", False)
put("held_out", int((ses.gruppo == "held_out").sum()), 0, [3], "results/sessions.csv (gruppo held_out)", False)
ho = ses[ses.gruppo == "held_out"].giorni_da_held_in
put("giorni_min", int(ho.min()), 0, [3], "results/sessions.csv (giorni_da_held_in)", False)
put("giorni_max", int(ho.max()), 0, [3], "results/sessions.csv (giorni_da_held_in)", False)
put("durata_trial", reg("1a_gallego", "S1", "durata_trial_s_mediana"), 1, [3], "registro: soglia / 1a_gallego / durata_trial_s", True)
put("trial_sessione", lett(r"S5 12\.078, (\d+) trial ciascuna"), 0, [3], "docs/soglia/prompt.md (dal notebook 01)", False)
put("canali", conf("Dati", "canali attivi (≥ 0,5 Hz)"), 0, [3, 5], "rep/tabelle/confronto.csv (canali attivi)", False)

# --------------------------------------------------------------------------------------------
# Slide 5 · Il segnale è distribuito
# --------------------------------------------------------------------------------------------
put("pr", reg("controllo", "S1", "PR"), 1, [5, 14], "registro: soglia / controllo / PR", True)
t = nb_out(GIT / "rep/19250108T110520/02_rep.out.ipynb", "finestre allineate alle fasi", "finestre casuali")
put("pr_rip", [1, 2, 4, 7], 0, [5], "rep/19250108T110520/02_rep.out.ipynb (par. 8)", False)
put("pr_allineate", cerca(t, r"finestre allineate alle fasi\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", "02_rep", 4), 1, [5],
    "rep/19250108T110520/02_rep.out.ipynb (par. 8, bin FALCON)", False)
put("pr_casuali", cerca(t, r"finestre casuali \(controllo\)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", "02_rep", 4), 1, [5],
    "rep/19250108T110520/02_rep.out.ipynb (par. 8, bin FALCON)", False)
put("dim95_fa", conf("FA (conteggi", "dimensioni condivise per il 95%"), 0, [5], "rep/tabelle/confronto.csv (FA, K* = 15)", False)
t = nb_out(GIT / "notebooks/02_new.ipynb", "FA: quota condivisa mediana (%)", "sigma (ms)")
q = cerca(t, r"\n0\s+([\d.]+)\s+[\d.]+\s*\n20\s+([\d.]+)\s+[\d.]+\s*\n50\s+([\d.]+)\s+[\d.]+", "02_new", 3)
put("quota_conteggi", q[0], 1, [5], "notebooks/02_new.ipynb (par. 9.5)", False, nota="bin legacy")
put("quota_sigma50", q[2], 1, [5], "notebooks/02_new.ipynb (par. 9.5)", False, nota="bin legacy")

# --------------------------------------------------------------------------------------------
# Slide 6 · Test contro il caso
# --------------------------------------------------------------------------------------------
put("kpa_02", reg3("2_pa_02_shift", "k_seq", seed=0), 0, [6, 14, 101], "registro: soglia / 2_pa_02_shift / k_seq", True)
put("kpaN_02", [100 * x for x in reg3("2_pa_02_shift", "k_seq_su_N", seed=0)], 1, [6, 101],
    "registro: soglia / 2_pa_02_shift / k_seq_su_N", True)
put("kpa_gal", reg3("2_pa_gallego_shift", "k_seq", seed=0), 0, [6, 101], "registro: soglia / 2_pa_gallego_shift / k_seq", True)
put("kpaN_gal", [100 * x for x in reg3("2_pa_gallego_shift", "k_seq_su_N", seed=0)], 1, [101],
    "registro: soglia / 2_pa_gallego_shift / k_seq_su_N", True)
put("kpa_02_shuffle", reg3("2_pa_02_shuffle", "k_seq", seed=1), 0, [101], "registro: soglia / 2_pa_02_shuffle / k_seq", True)
put("kpa_gal_shuffle", reg3("2_pa_gallego_shuffle", "k_seq", seed=1), 0, [101], "registro: soglia / 2_pa_gallego_shuffle / k_seq", True)
put("durata_trial_3", reg3("1a_gallego", "durata_trial_s_mediana"), 1, [101], "registro: soglia / 1a_gallego / durata_trial_s", True)
put("esclusi_3", [100 * x for x in reg3("2_pa_02_shift", "frazione_esclusi", seed=0)], 1, [101],
    "registro: soglia / 2_pa_02_shift / frazione_esclusi", True)
conf_md = (GIT / "rep/tabelle/confronto.md").read_text()
a = cerca(conf_md, r"Sotto il 5° percentile: (\d+) angoli su\s+(\d+) con il caso delle medie per condizione", "confronto.md", 2)
put("angoli_sotto", a[0], 0, [6, 14], "rep/tabelle/confronto.md (par. 4)", False)
put("angoli_tot", a[1], 0, [6, 14], "rep/tabelle/confronto.md (par. 4)", False)
rep_st = (results.RESULTS / "crosssession/stability/report.md").read_text()
s = cerca(rep_st, r"\| 15 \| ([\d.]+) \[[\d., ]+\] \| allbins ([\d.]+), cond ([\d.]+), unif ([\d.]+) \|", "stability/report.md", 4)
put("indice_stesso", s[0], 2, [6, 13], "results/crosssession/stability/report.md (stessa sessione, k = 15)", False)
put("indice_caso_min", min(s[1:]), 2, [6, 13], "results/crosssession/stability/report.md (95° percentile del caso)", False)
put("indice_caso_max", max(s[1:]), 2, [6, 13], "results/crosssession/stability/report.md (95° percentile del caso)", False)
gem = conf("Fase riconosciuta", "CEBRA-Time 3D sui gemelli") + conf("§13: gemelli", "LFADS sul gemello, fase con tutti i fattori (%)")
put("gemelli_min", min(gem), 1, [6], "rep/tabelle/confronto.csv (CEBRA-Time 3D e LFADS sui gemelli)", False)
put("gemelli_max", max(gem), 1, [6], "rep/tabelle/confronto.csv (CEBRA-Time 3D e LFADS sui gemelli)", False)
sp = pd.read_csv(results.RESULTS / "soglia/step2_spettri.csv")
d = sp[(sp.sessione == "S1") & (sp.pipeline == "02") & (sp.rango <= 30)]
put("pa_ranghi", list(d[d.nullo == "shift"].rango.astype(int)), 0, [6], "results/soglia/step2_spettri.csv", False)
put("pa_dati", list(d[d.nullo == "shift"].dati), 2, [6], "results/soglia/step2_spettri.csv (S1, pipeline 02)", False)
put("pa_soglia_shift", list(d[d.nullo == "shift"].soglia95), 2, [6], "results/soglia/step2_spettri.csv (95° percentile, circular shift)", False)
put("pa_soglia_shuffle", list(d[d.nullo == "shuffle"].soglia95), 2, [6], "results/soglia/step2_spettri.csv (95° percentile, shuffle)", False)

# --------------------------------------------------------------------------------------------
# Slide 7 · Rispetto alla letteratura (regole R1-R3, 1e, R6)
# --------------------------------------------------------------------------------------------
put("r1", reg3("1a_gallego", "var12_mediana"), 1, [7, 14, 100], "registro: soglia / 1a_gallego / var12", True)
put("r1_nullo", reg3("1a_gallego", "var12_nullo_mediana"), 1, [7], "registro: soglia / 1a_gallego / var12_nullo", True)
put("r2", reg3("1b_silvernagel", "n80_mediana"), 1, [7, 100], "registro: soglia / 1b_silvernagel / n80", True)
put("r2_nullo", reg3("1b_silvernagel", "n80_nullo_mediana"), 1, [7], "registro: soglia / 1b_silvernagel / n80_nullo", True)
put("r3_oby", reg3("1c_oby", "dim95_Kstar_mediana"), 0, [7, 100], "registro: soglia / 1c_oby / dim95_Kstar", True)
put("r3_deg", reg3("1c_degenhart", "dim95_Kstar_mediana"), 0, [7, 100], "registro: soglia / 1c_degenhart / dim95_Kstar", True)
put("r4", [100 * x for x in reg3("1c_degenhart", "quota_pop_mediana")], 1, [100], "registro: soglia / 1c_degenhart / quota_pop", True)
put("n60", reg3("1a_gallego", "n60_mediana"), 0, [7], "registro: soglia / 1a_gallego / n60", True)
put("n60_nullo", reg3("1a_gallego", "n60_nullo_mediana"), 0, [7], "registro: soglia / 1a_gallego / n60_nullo", True)
put("gallego_soglia", lett(r"\"in linea\" se la mediana delle estrazioni è ≥ (\d+)%"), 0, [7, 100], "docs/soglia/prompt.md (R1)", False)
put("gallego_media", lett(r"accounted for ([\d.]+) ± 6\.5% of the variance"), 1, [7], "docs/soglia/prompt.md (Gallego 2018, p. 3)", False)
put("gallego_m", lett(r"We chose m = (\d+), to account"), 0, [7], "docs/soglia/prompt.md (Gallego 2018, p. 9)", False)
sv = lett(r"\"in linea\" se la mediana cade in (\d+)-(\d+); \"più alta\"", 2)
put("silv_min", sv[0], 0, [7, 100], "docs/soglia/prompt.md (R2)", False)
put("silv_max", sv[1], 0, [7, 100], "docs/soglia/prompt.md (R2)", False)
put("silv_60", lett(r"Monkeys O and U drop to (\d+) and (\d+)", 2), 0, [7], "docs/soglia/prompt.md (Silvernagel 2026, p. 7)", False)
ob = lett(r"\"in linea\" se la mediana cade in (\d+)-(\d+) \(90 canali, Oby\) e in (\d+)-(\d+) \(75 canali", 4)
put("oby_min", ob[0], 0, [7, 100], "docs/soglia/prompt.md (R3)", False)
put("oby_max", ob[1], 0, [7, 100], "docs/soglia/prompt.md (R3)", False)
put("deg_min", ob[2], 0, [7, 100], "docs/soglia/prompt.md (R3)", False)
put("deg_max", ob[3], 0, [7, 100], "docs/soglia/prompt.md (R3)", False)
put("deg_32", lett(r"was equal to (\d+)%, which was the average percent shared variance"), 0, [100], "docs/soglia/prompt.md (Degenhart 2020, suppl. p. 11)", False)
d1 = pd.read_csv(results.RESULTS / "soglia/step1d_estrazioni.csv")
m = d1.groupby("N").n80.agg(["median", "min", "max"])
put("sat_N", list(m.index.astype(int)), 0, [7], "results/soglia/step1d_estrazioni.csv", False)
put("sat_n80", list(m["median"]), 1, [7], "results/soglia/step1d_estrazioni.csv (mediana, 10 estrazioni)", False)
for mis in ("n80", "var12", "dim95"):
    put(f"r6_{mis}", reg(f"1d_saturazione_{mis}", "S1", "R6_satura"), 0, [7, 100], f"registro: soglia / 1d_saturazione_{mis}", True)

# --------------------------------------------------------------------------------------------
# Slide 8 · Senso forte (notebook 03, bin legacy)
# --------------------------------------------------------------------------------------------
t = nb_out(GIT / "notebooks/03_geometric.ipynb", "vantaggio di Isomap, dati veri", "gemelli, massimo")


def riga(testo, nome):
    return [float(x) for ln in testo.splitlines() if ln.strip().startswith(nome) for x in ln.split()[len(nome.split()):]]


iso = riga(t, "vantaggio di Isomap, dati veri")
gem = riga(t, "vantaggio di Isomap, gemelli (media)")
gmax = riga(t, "gemelli, massimo")
put("iso_d", list(range(1, 11)), 0, [8], "notebooks/03_geometric.ipynb", False)
put("iso_dati", [100 * x for x in iso[:10]], 1, [8], "notebooks/03_geometric.ipynb (vantaggio di Isomap, punti)", False, nota="bin legacy")
put("iso_gemelli", [100 * x for x in gem[:10]], 1, [8], "notebooks/03_geometric.ipynb (gemelli, media dei 5)", False, nota="bin legacy")
put("iso3", 100 * iso[2], 1, [8], "notebooks/03_geometric.ipynb (d = 3)", False, nota="bin legacy", segno=True)
put("iso3_gem", 100 * gem[2], 1, [8], "notebooks/03_geometric.ipynb (d = 3, media dei 5 gemelli)", False, nota="bin legacy")
put("iso3_gem_max", 100 * gmax[2], 1, [8], "notebooks/03_geometric.ipynb (d = 3, il gemello migliore)", False, nota="bin legacy")
t = nb_out(GIT / "notebooks/03_geometric.ipynb", "TwoNN, dati veri", "TwoNN, gemello")
coppie = [tuple(map(float, re.findall(r"([\d.]+)\s+([\d.]+)\s*$", ln)[0])) for ln in t.splitlines()
          if re.search(r"\d\s+[\d.]+\s+[\d.]+\s*$", ln)]
put("twonn_min", min(c[0] for c in coppie), 1, [8], "notebooks/03_geometric.ipynb (TwoNN, dati veri)", False, nota="bin legacy")
put("twonn_max", max(c[0] for c in coppie), 1, [8], "notebooks/03_geometric.ipynb (TwoNN, dati veri)", False, nota="bin legacy")
put("twonn_gem_min", min(c[1] for c in coppie), 1, [8], "notebooks/03_geometric.ipynb (TwoNN, gemello)", False, nota="bin legacy")
put("twonn_gem_max", max(c[1] for c in coppie), 1, [8], "notebooks/03_geometric.ipynb (TwoNN, gemello)", False, nota="bin legacy")

# --------------------------------------------------------------------------------------------
# Slide 9 · Fasi e orologio + neuroni
# --------------------------------------------------------------------------------------------
put("fase_gpfa", conf("§12: fase, tetto", "GPFA alla pari"), 1, [9], "rep/tabelle/confronto.csv (par. 12, tetto)", False)
put("fase_lfads", conf("§12: fase, tetto", "LFADS (5 semi)"), 1, [9], "rep/tabelle/confronto.csv (par. 12, tetto, media 5 semi)", False)
put("fase_pc25", conf("§12: fase, tetto", "25 PC smussati (parte A)"), 1, [9], "rep/tabelle/confronto.csv (par. 12)", False)
put("fase_cebra4", conf("Fase riconosciuta", "CEBRA-Time, 4 dimensioni"), 1, [9], "rep/tabelle/confronto.csv (media 5 semi)", False)
put("fase_fa", conf("§12: fase, tetto", "FA"), 1, [9], "rep/tabelle/confronto.csv (par. 12)", False)
put("fase_orologio", reg3("3_orologio", "acc_a", seed=0), 1, [9], "registro: soglia / 3_orologio / acc_a", True)
put("fase_c", reg3("3_orologio", "acc_c", seed=0), 1, [9, 14], "registro: soglia / 3_orologio / acc_c", True)
put("fase_c_diff", reg3("3_orologio", "diff_c_a", seed=0), 1, [9, 14], "registro: soglia / 3_orologio / diff_c_a", True, segno=True)
put("fase_c_p", reg3("3_orologio", "p", seed=0), 3, [9], "registro: soglia / 3_orologio / p", True)
put("fase_c_nullo", reg3("3_orologio", "nullo_c_mediana", seed=0), 1, [9], "registro: soglia / 3_orologio / nullo_c_mediana", True)
put("fase_b_check", reg3("3_orologio", "acc_b", seed=0), 1, [9], "registro: soglia / 3_orologio / acc_b (= GPFA della replica)", True)

# --------------------------------------------------------------------------------------------
# Slide 10 · Co-smoothing e quantità di dati
# --------------------------------------------------------------------------------------------
sez = "§12: bit/spike sui 40 canali nascosti"
put("bps_smooth", conf(sez, "smoothing + GLM (riferimento)"), 4, [10], "rep/tabelle/confronto.csv (par. 12)", False)
put("bps_fa", conf(sez, "FA"), 4, [10], "rep/tabelle/confronto.csv (par. 12)", False)
put("bps_gpfa", conf(sez, "GPFA alla pari"), 4, [10], "rep/tabelle/confronto.csv (par. 12)", False)
put("bps_lfads", conf(sez, "LFADS (5 semi)"), 4, [10], "rep/tabelle/confronto.csv (par. 12, media 5 semi)", False)
nb4 = GIT / "notebooks/04_deep.ipynb"
t = nb_out(nb4, "fase riconosciuta (%), a caso 12.5", "tetto, 12 + 16 trial")
put("l28_fase_gpfa", cerca(t, r"GPFA alla pari\s+[\d.]+\s+([\d.]+)", "04"), 1, [10], "notebooks/04_deep.ipynb (par. 14.8)", False, nota="bin legacy")
put("l28_fase_lfads", cerca(t, r"LFADS \(3 semi\)\s+[\d.]+ \([^)]*\)\s+([\d.]+)", "04"), 1, [10], "notebooks/04_deep.ipynb (par. 14.8)", False, nota="bin legacy")
t = nb_out(nb4, "12 + 16 trial", "bit per spike, 40 nascosti")
b28 = t[t.index("12 + 16 trial"):]
put("l28_bps_lfads", cerca(b28, r"LFADS \(3 semi\)\s+([\d.]+)", "04"), 4, [10], "notebooks/04_deep.ipynb (par. 14.8)", False, nota="bin legacy")
put("l28_bps_gpfa", cerca(b28, r"GPFA alla pari\s+([\d.]+)", "04"), 4, [10], "notebooks/04_deep.ipynb (par. 14.8)", False, nota="bin legacy")
put("l28_bps_smooth", cerca(b28, r"smoothing \+ GLM\s+([\d.]+)", "04"), 4, [10], "notebooks/04_deep.ipynb (par. 14.8)", False, nota="bin legacy")
t = nb_out(nb4, "LFADS con il controller, la sua uscita")
put("ctrl_bps", cerca(t, r"LFADS con il controller, la sua uscita[^\n]*?\s(0\.\d+) \[", "04"), 4, [10], "notebooks/04_deep.ipynb (par. 14b)", False, nota="bin legacy")
t = nb_out(nb4, "LFADS con il controller (§14b)", "VAE per bin")
put("ctrl_fase", cerca(t, r"LFADS con il controller \(§14b\)\s+([\d.]+)", "04"), 1, [10], "notebooks/04_deep.ipynb (par. 14b)", False, nota="bin legacy")
t = nb_out(nb4, "Spettro a 1 ms: picco a")
put("ctrl_hz", cerca(t, r"picco a ([\d.]+) Hz", "04"), 0, [10], "notebooks/04_deep.ipynb (par. 14b, picco dello spettro)", False, nota="bin legacy")
m_ = re.search(r"MC\\?_Maze: GPFA 0,(\d+), smoothing 0,(\d+); MC\\?_Maze-S: 0,(\d+) e 0,(\d+)", PROMPT)
if not m_:
    sys.exit("docs/soglia/prompt.md: non trovo i numeri di NLB'21")
nlbv = [float("0." + m_.group(i)) for i in range(1, 5)]
put("nlb_maze", nlbv[:2], 3, [10], "docs/soglia/prompt.md (NLB'21, MC_Maze: GPFA, smoothing)", False)
put("nlb_maze_s", nlbv[2:], 3, [10], "docs/soglia/prompt.md (NLB'21, MC_Maze-S: GPFA, smoothing)", False)
pd18 = lett(r"average R2 of ([\d.]+) across the dataset, vs\. ([\d.]+), ([\d.]+)", 3)
put("pand18", pd18, 2, [10], "docs/soglia/prompt.md (Pandarinath 2018: LFADS, smoothing, GPFA)", False)
put("pand18_trial", lett(r"Maze \(202 neuroni, ~(\d+) trial\)"), 0, [10], "docs/soglia/prompt.md (Pandarinath 2018)", False)

# --------------------------------------------------------------------------------------------
# Slide 11 · Decoder
# --------------------------------------------------------------------------------------------
r_tb = R[(R.esperimento == "tabella_b") & (R.split == "minival") & (R.metrica == "r2")]
put("dec_storia", int(r_tb[r_tb.method == "counts"].H_ms.iloc[0]), 0, [11], "registro: tabella_b / minival / counts / H_ms", True)
put("falcon_storia", lett(r"We capped history at (\d+)ms"), 0, [11], "docs/soglia/prompt.md (FALCON, p. 33)", False)
assert (r_tb.method == "counts").sum() == 1 and (r_tb.method == "FA").sum() == 1, r_tb
put("dec_ridge", float(r_tb[r_tb.method == "counts"].valore.iloc[-1]), 3, [11], "registro: tabella_b / minival / counts / r2 (results/table_B.md)", True)
put("dec_fa", float(r_tb[r_tb.method == "FA"].valore.iloc[-1]), 3, [11], "registro: tabella_b / minival / FA / r2 (results/table_B.md)", True)
fr = (WORK / "falcon-challenge/README.md").read_text()
put("dec_esempio", cerca(fr, r"Held In Mean of ([\d.]+)", "falcon-challenge/README.md"), 3, [11],
    "~/tesi_h1_work/falcon-challenge/README.md (sklearn_sample) e prova locale del 30/10 (0.1953, non nel registro)", False)
put("wf_heldin", lett(r"\| Wiener filter \| OR \| 0,21 ± 0,04 \| 0,(\d+) \|") / 100, 2, [11],
    "docs/soglia/prompt.md (FALCON, Tabella 1: Wiener filter held-in)", False)

# --------------------------------------------------------------------------------------------
# Slide 12 · Cross-sessione (mediane su 14 sessioni)
# --------------------------------------------------------------------------------------------
tc = pd.read_csv(results.RESULTS / "crosssession/table_conditions.csv")
XS_METODI = [("ridge_channels", "ridge sui canali"), ("PCA", "PCA"), ("LFADS", "LFADS"), ("GPFA", "GPFA"), ("FA", "FA")]
XS_COND = ["zero_shot", "recenter", "align", "fewshot"]
XS_TUTTI = [("ridge_channels", "ridge sui canali"), ("PCA", "PCA"), ("LFADS", "LFADS"), ("GPFA", "GPFA"), ("FA", "FA"),
            ("Isomap", "Isomap"), ("UMAP", "UMAP"), ("CEBRA", "CEBRA")]
put("falcon_wf_zs", lett(r"\| Wiener filter \| ZS \| 0,(\d+) ± 0,03 \|") / 100, 2, [12], "docs/soglia/prompt.md (FALCON, Tabella 1)", False)
put("falcon_cyclegan", lett(r"\| CycleGAN \+ WF \| FSU \| 0,(\d+) ± 0,06 \|") / 100, 2, [12], "docs/soglia/prompt.md (FALCON, Tabella 1)", False)
put("falcon_nomad", lett(r"\| NoMAD \+ WF \| FSU \| 0,(\d+) ± 0,10 \|") / 100, 2, [12], "docs/soglia/prompt.md (FALCON, Tabella 1)", False)
put("deg_trial", lett(r"\"(\d+) trials was the minimum number of trials.*?and (\d+) trials was the number", 2), 0, [12],
    "docs/soglia/prompt.md (Degenhart 2020, suppl. p. 11)", False)

# --------------------------------------------------------------------------------------------
# Slide 13 · Stabilità
# --------------------------------------------------------------------------------------------
put("mantel_rho", cerca(rep_st, r"\| index_k15 \(primary test\) \| (-?[\d.]+) \|", "stability/report.md"), 2, [13],
    "results/crosssession/stability/report.md (Mantel, k = 15)", False)
put("mantel_p", cerca(rep_st, r"\| index_k15 \(primary test\) \| -?[\d.]+ \| ([\d.]+) \|", "stability/report.md"), 4, [13],
    "results/crosssession/stability/report.md (Mantel, k = 15)", False)
concl = (results.RESULTS / "conclusions_crosssession.md").read_text()
gg = cerca(concl, r"median index is ([\d.]+) at 0 days, ([\d.]+) at 1–5,\s+([\d.]+) at 6–10, then ([\d.]+)–([\d.]+) up to 20 days and ([\d.]+) at 31–39",
           "conclusions_crosssession.md", 6)
put("indice_giorni", [gg[0], gg[1], gg[2], gg[5]], 2, [13], "results/conclusions_crosssession.md (par. 7, mediane per distanza)", False)
put("indice_11_20", [gg[3], gg[4]], 2, [13], "results/conclusions_crosssession.md (par. 7)", False)
put("deg_76", lett(r"captured on average (\d+) ± 2%"), 0, [13], "docs/soglia/prompt.md (Degenhart 2020, p. 8)", False)
put("deg_17", lett(r"captured on average only (\d+) ± 1%"), 0, [13], "docs/soglia/prompt.md (Degenhart 2020, p. 8)", False)

# --------------------------------------------------------------------------------------------
# Riserva: 1g e Step 5
# --------------------------------------------------------------------------------------------
put("g_quota", [100 * x for x in reg3("1g_frankenstein_sessione", "quota_mediana")], 0, [104], "registro: soglia / 1g_frankenstein_sessione / quota", True)
put("g_dati", reg3("1g_frankenstein_sessione", "dati_mediana"), 1, [104], "registro: soglia / 1g_frankenstein_sessione / dati", True)
put("g_mesc", reg3("1g_frankenstein_sessione", "mescolati_mediana"), 1, [104], "registro: soglia / 1g_frankenstein_sessione / mescolati", True)
put("g_nullo", reg3("1g_frankenstein_sessione", "nullo_mediana"), 1, [104], "registro: soglia / 1g_frankenstein_sessione / nullo", True)
put("g_frank", reg("1g_frankenstein", None, "frank_mediana"), 1, [104], "registro: soglia / 1g_frankenstein / frank", True)
put("g_frank_nullo", reg("1g_frankenstein", None, "frank_nullo_mediana"), 1, [104], "registro: soglia / 1g_frankenstein / frank_nullo", True)
put("g_r2", reg3("1g_truffatore", "r2"), 2, [104], "registro: soglia / 1g_truffatore / r2", True)
put("g_A", reg3("1g_truffatore", "A_dati"), 1, [104], "registro: soglia / 1g_truffatore / A_dati", True)
put("g_A_nullo", reg3("1g_truffatore", "A_nullo"), 1, [104], "registro: soglia / 1g_truffatore / A_nullo", True)
put("g_ctrl_fase", [100 * x for x in reg3("1g_controllo", "controllo_fase")], 1, [104], "registro: soglia / 1g_controllo / controllo_fase", True)
put("g_ctrl_inizio", [100 * x for x in reg3("1g_controllo", "controllo_inizio")], 1, [104], "registro: soglia / 1g_controllo / controllo_inizio", True)
cca = {c: reg(f"5a_cca_{c}", None, "allineate_norm_mediana") for c in ("S1_S2", "S1_S5", "S2_S5")}
put("cca_norm", list(cca.values()), 2, [105], "registro: soglia / 5a_cca_* / allineate_norm", True)
put("cca_non_norm", [reg(f"5a_cca_{c}", None, "non_allineate_norm_mediana") for c in cca], 2, [105],
    "registro: soglia / 5a_cca_* / non_allineate_norm", True)
put("cca_gallego", lett(r"after alignment with CCA was ([\d.]+) ± 0\.03"), 2, [105], "docs/soglia/prompt.md (Gallego 2020)", False)
put("cca_gallego_non", lett(r"contro 0,(\d+) ± 0,14 senza allineamento") / 100, 2, [105], "docs/soglia/prompt.md (Gallego 2020)", False)
put("gp61", [reg("5d_gpfa_61canali", "S1", f"d_scelto_{k}") for k in ("min", "max")], 0, [105],
    "registro: soglia / 5d_gpfa_61canali / d_scelto", True)
put("yu_p", lett(r"effective dimensionality of the recorded population activity to be p\* = (\d+)"), 0, [105], "docs/soglia/prompt.md (Yu 2009, p. 626)", False)

# --------------------------------------------------------------------------------------------
# Citazioni (brevi estratti, identici a docs/soglia/prompt.md)
# --------------------------------------------------------------------------------------------
cit("yu_rumore", "PCA has the worst performance because it has no explicit noise model", "Yu et al. 2009", "p. 624", [5])
cit("cy_angoli", "the assessment of orthogonality should be performed relative to the chance distribution of angles",
    "Cunningham & Yu 2014", "p. 1507", [6])
cit("perich", "merely applying these methods does not necessarily imply the existence of a neural manifold",
    "Perich, Narain & Gallego 2025", "Box 1", [6])
cit("cy_soglia", "the cutoff value is often arbitrary", "Cunningham & Yu 2014", "p. 1506", [7])
cit("gallego_arb", "the somewhat arbitrary choice of manifold dimensionality", "Gallego et al. 2018", "p. 9", [7])
cit("altan", "impossible to estimate the dimensionality of neural data when it is above ~20", "Altan et al. 2021", "", [8])
cit("yu_gpfa", "GPFA (dashed black) outperformed LDS and the two-stage methods", "Yu et al. 2009", "p. 624", [9])
cit("falcon_storia", "For M1 and H1, performance continued to rise with increased history", "Karpowicz, Ye et al. 2024 (FALCON)",
    "p. 33", [11])
cit("abdulla_var", "Despite only capturing 3-7% of total variance", "Abdulla et al. 2026", "p. 1", [11])
cit("jarosiewicz", "mitigated by updating our estimate of the baseline rate of each channel", "Jarosiewicz et al. 2015", "", [12])
cit("abdulla_drift", "is the dominant source of drift in motor cortex", "Abdulla et al. 2026", "abstract", [13])
cit("cy_relative", "it is safer to make relative, rather than absolute, statements about dimensionality",
    "Cunningham & Yu 2014", "p. 1506-1507", [14])

# --------------------------------------------------------------------------------------------
# Tabelle complete (cross-sessione), salvate come serie
# --------------------------------------------------------------------------------------------
def xs_med(metodo, cond):
    d = tc[(tc.method == metodo) & (tc.condition == cond)]
    if len(d) > 1:
        raise KeyError(f"table_conditions.csv: {metodo} {cond}: {len(d)} righe")
    return float(d["median"].iloc[0]) if len(d) else None


xs = {nome: [xs_med(k, c) for c in XS_COND] for k, nome in XS_TUTTI}
for nome, vals in xs.items():
    key = "xs_" + re.sub(r"\W", "", nome.split()[0].lower())
    put(key, vals, 3, [12, 102] if nome in dict(XS_METODI).values() else [102],
        f"results/crosssession/table_conditions.csv ({nome}; mediana su 14 sessioni)", False)
put("xs_shots", 2, 0, [12, 15], "results/h1_runs.csv (crosssession, k_shot = 2)", True)
assert ((R.esperimento == "crosssession") & (R.k_shot == 2)).any()

# --------------------------------------------------------------------------------------------
# Scrittura
# --------------------------------------------------------------------------------------------
dati = dict(valori=V, citazioni=CIT, xs_metodi=[n for _, n in XS_METODI], xs_tutti=[n for _, n in XS_TUTTI], xs_cond=XS_COND,
            commit=results.code_version()[0])
(OUT / "slide_dati.json").write_text(json.dumps(dati, ensure_ascii=False, indent=1, allow_nan=False))
righe = ["# Tracciabilità dei numeri delle slide (Step 7)", "",
         f"Generato da `scripts/soglia_slide_dati.py` (commit {dati['commit']}). Ogni numero delle slide passa da "
         "`results/soglia/slide/slide_dati.json`; qui ogni valore ha la sua fonte. Colonna \"registro\": sì = la riga è "
         "in `results/h1_runs.csv`. I valori segnati \"bin legacy\" vengono dai notebook con i vecchi bin (prima del "
         "30/10) e vanno etichettati così in slide. Slide 100-105 = slide di riserva.", "",
         "| chiave | valore (come in slide) | slide | fonte | registro | nota |", "| --- | --- | --- | --- | --- | --- |"]
for k, d in V.items():
    t = d["t"] if isinstance(d["t"], str) else " / ".join(d["t"]) if len(d["t"]) <= 12 else f"{len(d['t'])} valori"
    righe.append(f"| `{k}` | {t} | {', '.join(map(str, d['slide']))} | {d['fonte']} | {'sì' if d['registro'] else 'no'} | {d['nota']} |")
righe += ["", "## Citazioni", "", "Brevi estratti, controllati carattere per carattere contro `docs/soglia/prompt.md`.", "",
          "| chiave | testo | autore | dove | slide |", "| --- | --- | --- | --- | --- |"]
for c in CIT:
    righe.append(f"| `{c['key']}` | \"{c['testo']}\" | {c['autore']} | {c['dove']} | {', '.join(map(str, c['slide']))} |")
(results.RESULTS / "soglia/tracciabilita.md").write_text("\n".join(righe) + "\n")
print(f"{len(V)} valori, {len(CIT)} citazioni -> {OUT / 'slide_dati.json'}, results/soglia/tracciabilita.md")

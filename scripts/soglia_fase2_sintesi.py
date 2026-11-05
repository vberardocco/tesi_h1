"""Fase 2 (soglia): sintesi per le slide, results/soglia/fase2_sintesi.md.

Legge solo i file scritti dagli script della fase 2 e dello Step 3 (nessun calcolo nuovo):
step8_sigma.csv, step8_quota.csv, step3_orologio.csv, step10_tme.csv, step10_singolo.csv, step9_criteri.csv,
step9_iddim.csv, slide/slide_dati.json (i valori oggi nelle slide). Numeri nel formato S1 / S2 / S5, virgola decimale.
Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_fase2_sintesi.py
"""
import json

import numpy as np
import pandas as pd

from tesi_h1 import results

R = results.RESULTS / "soglia"
SESS = ["S1", "S2", "S5"]
F8, FQ, F3 = "results/soglia/step8_sigma.csv", "results/soglia/step8_quota.csv", "results/soglia/step3_orologio.csv"
F10, F10S = "results/soglia/step10_tme.csv", "results/soglia/step10_singolo.csv"
F9, F9N = "results/soglia/step9_criteri.csv", "results/soglia/step9_iddim.csv"


def v(x, nd=1, segno=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:+.{nd}f}" if segno else f"{x:.{nd}f}"
    return s.replace(".", ",").replace("-", "−")


def tre(valori, nd=1, segno=False):
    return " / ".join(v(x, nd, segno) for x in valori)


s8 = pd.read_csv(R / "step8_sigma.csv")
q8 = pd.read_csv(R / "step8_quota.csv")
o3 = pd.read_csv(R / "step3_orologio.csv").set_index("sessione").loc[SESS]
t10 = pd.read_csv(R / "step10_tme.csv").set_index("sessione").loc[SESS]
s10 = pd.read_csv(R / "step10_singolo.csv")
c9 = pd.read_csv(R / "step9_criteri.csv")
n9 = pd.read_csv(R / "step9_iddim.csv")
slide = json.loads((R / "slide" / "slide_dati.json").read_text())["valori"]
md5 = (R / "step9_iddim.md").read_text()

# R8
robusta = bool((s8.k_pa >= 1).all())
g8 = s8.groupby("sessione").agg(k_min=("k_pa", "min"), k_max=("k_pa", "max"), kn_min=("k_pa_su_N", "min"),
                                kn_max=("k_pa_su_N", "max"), N=("N", "first")).loc[SESS]
pz = s8[s8.pipeline == "02"]
pg = s8[s8.pipeline == "gallego"]
r8_02 = pz.groupby("sessione").k_pa.agg(["min", "max"]).loc[SESS]
r8_g = pg.groupby("sessione").k_pa.agg(["min", "max"]).loc[SESS]


def kpa(comb):
    return s8[s8.combinazione == comb].set_index("sessione").loc[SESS]


ctrl = kpa("02_s50_z").k_pa.tolist() == [19, 17, 15] and kpa("gallego_s50").k_pa.tolist() == [11, 9, 11]

# quota (slide 5)
qf = q8[q8.bins == "falcon"]
quota = {s: qf[qf.sigma_ms == s].set_index("sessione").loc[SESS] for s in (0, 20, 50, 100)}
ql = q8[q8.bins == "legacy"].set_index("sigma_ms")

# R10
valide = bool(t10.valida.all())
if not valide:
    v10 = "inapplicabile"
else:
    k = int((t10.p < 0.05).sum())
    v10 = {3: "struttura non lineare oltre le marginali", 0: "spiegata dalle marginali"}.get(k, "misto")
d3 = s10[s10.d == 3].set_index("sessione").loc[SESS]
gem_cols = [c for c in s10.columns if c.startswith("gemello")]
gem3 = d3[gem_cols]
sotto = [(gem3.loc[s] < d3.loc[s, "dati"]).sum() for s in SESS]

# R9
replica = bool(c9.previsione_altan.all())
v9 = "previsione P2 confermata" if replica else "previsione P2 non confermata"
# frase concordata il 5/11: la griglia stimatore × sessione è nostra, Altan non ha una tabella con queste celle
FRASE9 = (f"La previsione P2, che abbiamo derivato da Altan 2021, "
          + ("è confermata in tutte le" if replica else f"è confermata in {int(c9.previsione_altan.sum())} delle"
             if c9.previsione_altan.any() else "non è confermata in nessuna delle")
          + f" {len(c9)} celle ({c9.stimatore.nunique()} stimatori × {c9.sessione.nunique()} sessioni).")
FRASE_MLE = ("La MLE usa la variante di Levina-Bickel (media delle stime locali, `comb=\"mean\"`), circa il 10% sopra "
             "MacKay-Ghahramani su dati puliti (verifica_id.md).")
danco = int(c9[c9.stimatore == "DANCo"].estrazioni.iloc[0]) if (c9.stimatore == "DANCo").any() else 0


def cr(stim):
    return c9[c9.stimatore == stim].set_index("sessione").loc[SESS]


def twonn_a():
    g = n9[(n9.ingresso == "a") & (n9.replica == 0) & (n9.stimatore == "TwoNN")]
    return g.mediana.min(), g.mediana.max()


def twonn_d():
    g = n9[(n9.ingresso == "d") & (n9.stimatore == "TwoNN")]
    return g.mediana.min(), g.mediana.max()


# ---- risultati contro la tesi, in evidenza
contro = []
if not robusta:
    zero = s8[s8.k_pa < 1]
    contro.append("**R8: esistenza NON robusta.** k_PA = 0 in " + ", ".join(
        f"{r.sessione} {r.combinazione}" for r in zero.itertuples()) + f" ({F8}).")
if v10 == "spiegata dalle marginali":
    contro.append(f"**R10: la struttura non lineare delle medie per condizione è spiegata dalle covarianze marginali** "
                  f"(p = {tre(t10.p, 3)}): il vantaggio di Isomap non supera il nullo TME ({F10}).")
elif v10 == "misto":
    contro.append(f"**R10: misto** (p = {tre(t10.p, 3)}): la struttura non lineare oltre le marginali non c'è in tutte "
                  f"le sessioni ({F10}).")
elif v10 == "inapplicabile":
    contro.append(f"**R10: inapplicabile**: la validazione del TME non è passata ({F10}).")
media_alta = [(s, m) for s in SESS for m in "TNC" if t10.loc[s, f"err_media_{m}"] > 0.05]
if valide and media_alta:
    contro.append("**Validazione del TME e lettura della regola.** Con la precisazione P3 (5% sulle covarianze attese, "
                  "fissata prima dei risultati) il TME è valido: errore " + " / ".join(
                      v(100 * max(t10.loc[s, f'err_atteso_{m}'] for m in 'TNC'), 3) + "%" for s in SESS)
                  + ". Se invece il 5% si applicasse alla media dei 100 surrogati, la validazione fallirebbe sui "
                  "neuroni (" + " / ".join(v(100 * t10.loc[s, "err_media_N"]) + "%" for s in SESS)
                  + ") e R10 sarebbe \"inapplicabile\". L'errore della media viene dal campionamento (100 surrogati), "
                  f"non dall'adattamento ({F10}).")
if any(sv < len(gem_cols) for sv in sotto) or (d3.dati <= 0).any():
    contro.append(f"**Singolo trial, bin di FALCON**: vantaggio di Isomap a d = 3 {tre(d3.dati, segno=True)} contro "
                  f"gemelli {tre(gem3.mean(1), segno=True)}; gemelli sotto i dati {' / '.join(str(int(x)) for x in sotto)} "
                  f"su {len(gem_cols)}. Il numero della slide 8 (+3,6, bin legacy, solo S1) non si ripete uguale in tutte "
                  f"le sessioni ({F10S}).")
stab = [(r.stimatore, k, r.sessione, getattr(r, f"{k}_tutti")) for r in c9.itertuples() for k in "abc"
        if getattr(r, f"{k}_stabile")]
if not stab:
    stabili_txt = "Nessuno stimatore dà una dimensione stabile su nessun ingresso."
else:
    gruppi = {}
    for s_, k_, ses, val in stab:
        gruppi.setdefault((s_, k_), []).append((ses, val))
    stabili_txt = "Stime stabili solo in: " + "; ".join(
        f"{s_} su ({k_}), {', '.join(f'{ses} {v(val)}' for ses, val in g)}" for (s_, k_), g in gruppi.items()) + "."
    if any(k_ == "c" for _, k_, _, _ in stab):
        stabili_txt += " Su (c) lo stesso valore viene dai surrogati TME (tabella sotto)."
if not replica:
    contro.append(f"**R9: {v9}** — {FRASE9} (a) è instabile in {int((~c9.a_stabile).sum())} celle su {len(c9)}, come previsto; ma "
                  f"(b) è instabile in {int((~c9.b_stabile).sum())}, (c) in {int((~c9.c_stabile).sum())}, e (a) è "
                  f"distinguibile dai gemelli in {int(c9.a_distinguibile.sum())} (con TwoNN e CorrInt di 6-9 unità, con "
                  "MLE e DANCo di 0,2 o meno). " + stabili_txt + " La frase \"nessuna dimensione intrinseca netta\" regge, la "
                  "previsione dichiarata no (dettaglio sotto e in results/soglia/step9_iddim.md).")

L = ["# Fase 2 · Sintesi per le slide (R8-R10 e verifica del p di R7)", "",
     f"Generato da scripts/soglia_fase2_sintesi.py (commit {results.code_version()[0]}). Regole e precisazioni P1-P8: "
     "docs/soglia/regole_decisione.md, commit 1aa7c5d (prima dei calcoli). Codice dei calcoli: commit 880a3fc. "
     "Tutti i numeri con i bin di FALCON, salvo dove è scritto \"bin legacy\". Percorsi relativi a ~/tesi_h1_work/ "
     "(copia in ~/tesi_h1_git/).", "",
     "## In evidenza: risultati che vanno contro la tesi", ""]
L += [f"- {x}" for x in contro] if contro else ["- Nessuno: tutte le regole danno l'esito atteso dalla tesi."]
L += ["", "## Verdetti", "",
      "| Regola | Verdetto |", "| --- | --- |",
      f"| R8 · Parallel Analysis e preprocessing | {'esistenza robusta' if robusta else 'esistenza NON robusta'} |",
      f"| R9 · dimensione intrinseca (previsione P2, derivata da Altan) | {v9} |",
      f"| R10 · nullo TME per la struttura non lineare | {v10} |",
      f"| R7 · verifica del p | {int(o3.n_perm.iloc[0])} permutazioni (non 99): nessun rilancio, verdetto invariato (sì) |", ""]

# R8
L += ["## R8 · Parallel Analysis al variare del preprocessing", "",
      f"**Verdetto: {'esistenza robusta' if robusta else 'esistenza NON robusta'}** (k_PA ≥ 1 in "
      f"{int((s8.k_pa >= 1).sum())} combinazioni su {len(s8)}: 9 preprocessing × 3 sessioni).", "",
      f"Controllo: 02 con σ = 50 ms e z-score = {tre(kpa('02_s50_z').k_pa, 0)}; Gallego con σ = 50 ms = "
      f"{tre(kpa('gallego_s50').k_pa, 0)} ({'riprodotti' if ctrl else 'NON riprodotti'}).", "",
      "Numeri per la slide (S1 / S2 / S5):", "",
      f"- k_PA, intervallo min-max sui 9 preprocessing: {' / '.join(f'{int(a)}-{int(b)}' for a, b in zip(g8.k_min, g8.k_max))}",
      f"- k_PA / N: {' / '.join(f'{v(100 * a)}-{v(100 * b)}%' for a, b in zip(g8.kn_min, g8.kn_max))}",
      f"- solo pipeline del notebook 02 (σ 20-100 ms, con e senza z-score): "
      f"{' / '.join(f'{int(a)}-{int(b)}' for a, b in zip(r8_02['min'], r8_02['max']))}",
      f"- solo pipeline di Gallego (σ 20-100 ms): {' / '.join(f'{int(a)}-{int(b)}' for a, b in zip(r8_g['min'], r8_g['max']))}",
      "", "Nullo di riferimento: circular shift indipendente per canale (2 s - T − 2 s, esclusi ±2 s attorno ai multipli "
      "della durata del trial), 200 surrogati, 95° percentile dello stesso rango.", f"Fonte: {F8}; tabella completa in "
      "results/soglia/step8_sigma.md; figura results/soglia/step8_sigma.png.", "",
      "Tabella (k_PA):", "", "| Combinazione | " + " | ".join(SESS) + " |", "| --- | --- | --- | --- |"]
for comb, g in s8.groupby("combinazione", sort=False):
    g = g.set_index("sessione").loc[SESS]
    L.append(f"| {comb} | " + " | ".join(f"{int(r.k_pa)} ({v(100 * r.k_pa_su_N)}%)" for r in g.itertuples()) + " |")

# quota
L += ["", "### Quota condivisa per canale (FA, K per cross-validation): i numeri della slide 5 con i bin di FALCON", "",
      f"- conteggi grezzi: {tre(quota[0].quota_canale_mediana)}% (K* {tre(quota[0].K_star, 0)})",
      f"- σ = 20 ms: {tre(quota[20].quota_canale_mediana)}% (K* {tre(quota[20].K_star, 0)})",
      f"- σ = 50 ms: {tre(quota[50].quota_canale_mediana)}% (K* {tre(quota[50].K_star, 0)})",
      f"- σ = 100 ms: {tre(quota[100].quota_canale_mediana)}% (K* {tre(quota[100].K_star, 0)})",
      f"- controllo con i bin legacy in S1: {v(ql.loc[0, 'quota_canale_mediana'])}% e {v(ql.loc[50, 'quota_canale_mediana'])}% "
      "(notebook 02: 3,8% e 16,7%)", "", f"Senza nullo (descrittivo). Fonte: {FQ}."]

# R9
L += ["", "## R9 · Stimatori di dimensione intrinseca (alla Altan 2021)", "",
      f"**Verdetto: {v9}.** {FRASE9} La previsione: (a) instabile e non distinguibile dai gemelli, (b) e (c) stabili. "
      f"{FRASE_MLE} DANCo: "
      + (f"{danco} estrazioni per n" + (" (riduzione P7)" if danco == 5 else "") if danco else "saltato") + ".", "",
      "Numeri per la slide, con tutti i punti (S1 / S2 / S5):", ""]
for stim in c9.stimatore.unique():
    c = cr(stim)
    L.append(f"- {stim}: (a) {tre(c.a_tutti)} [gemelli {' / '.join(f'{v(a)}-{v(b)}' for a, b in zip(c.gemelli_min, c.gemelli_max))}]; "
             f"(b) GPFA {tre(c.b_tutti)}; (c) medie {tre(c.c_tutti)} [TME {' / '.join(f'{v(a)}-{v(b)}' for a, b in zip(c.tme_min, c.tme_max))}]")
L += ["", "Stabilità (sì/no per S1 / S2 / S5) e distinguibilità di (a):", "",
      "| Stimatore | (a) stabile | (a) distinguibile dai gemelli | (b) stabile | (c) stabile | (c) distinguibile dal TME | previsione |",
      "| --- | --- | --- | --- | --- | --- | --- |"]
sn = {True: "sì", False: "no", 1.0: "sì", 0.0: "no"}
for stim in c9.stimatore.unique():
    c = cr(stim)
    L.append(f"| {stim} | " + " | ".join(" / ".join(sn.get(x, "—") for x in c[col])
                                       for col in ("a_stabile", "a_distinguibile", "b_stabile", "c_stabile",
                                                   "c_distinguibile_tme", "previsione_altan")) + " |")
def scarto(c):
    """Distanza del valore dei dati (tutti i punti) dal gemello più vicino; 0 se cade dentro [min, max]."""
    return [r.a_tutti - r.gemelli_max if r.a_tutti > r.gemelli_max else
            r.a_tutti - r.gemelli_min if r.a_tutti < r.gemelli_min else 0.0 for r in c.itertuples()]


L += ["", "Distanza di (a) dal gemello più vicino, con tutti i punti (0 = dentro l'intervallo dei gemelli):", ""]
for stim in c9.stimatore.unique():
    L.append(f"- {stim}: {tre(scarto(cr(stim)), 3, segno=True)}")


def da_a(k, stim):
    g = n9[(n9.ingresso == k) & (n9.replica == 0) & (n9.stimatore == stim)]
    pr = g.sort_values("n").groupby("sessione").mediana
    return " / ".join(f"{v(pr.first()[s])} → {v(pr.last()[s])}" for s in SESS)


L += ["", "Lettura (non è un'analisi nuova): tutti gli stimatori cambiano molto con n, anche su (b), (c), sui gemelli e "
      "sui surrogati TME. MLE con k = 10 su (a), dal n più piccolo a tutti i punti: " + da_a("a", "MLE10")
      + "; su (b): " + da_a("b", "MLE10") + "; TwoNN su (a): " + da_a("a", "TwoNN")
      + ". Con più punti i vicini più prossimi diventano bin consecutivi della stessa traiettoria liscia (la "
      "\"catena del tempo\" misurata nel notebook 03, par. 2): MLE e DANCo scendono verso 1,6-1,9, cioè vedono una "
      "curva; TwoNN sale perché i due vicini più prossimi (il bin prima e quello dopo) sono quasi alla stessa distanza. "
      "È probabile che le stime misurino questo campionamento più che il manifold"
      + ("; controllato a posteriori con la finestra di Theiler (R9b, sezione \"Analisi a posteriori\")."
         if (R / "step9b_theiler_criteri.csv").exists() else
         "; non è stato verificato con un'analisi a parte (per esempio con la finestra di Theiler).")]
ta, td = twonn_a(), twonn_d()
L += ["", f"TwoNN su (a), mediane da n = 500 a tutti i punti, tutte le sessioni: da {v(ta[0])} a {v(ta[1])}; sui gemelli "
      f"da {v(td[0])} a {v(td[1])}.", "",
      "Nulli di riferimento: per (a) i 5 gemelli lineari e gaussiani (fasi casuali, stessa covarianza e stessa "
      "autocorrelazione); per (c) 5 surrogati TME.",
      f"Fonti: {F9} (criteri), {F9N} (mediane e IQR per n), results/soglia/step9_stime.csv (tutte le stime); figura "
      "results/soglia/step9_iddim.png."]
if not replica:
    L += ["", "Dove la previsione non torna (da results/soglia/step9_iddim.md):", ""]
    L += [x for x in md5.split("Dove non torna:")[-1].strip().splitlines() if x.startswith("- ")]

# R10
L += ["", "## R10 · Nullo TME per la struttura non lineare", "", f"**Verdetto: {v10}.**", "",
      "Validazione (errore relativo di Frobenius delle covarianze marginali attese, tempo / neuroni / condizioni, "
      "per S1 / S2 / S5): " + "; ".join(
          f"{s} " + " / ".join(f"{v(100 * t10.loc[s, f'err_atteso_{m}'], 3)}%" for m in "TNC") for s in SESS)
      + ". Media di 100 surrogati: " + "; ".join(
          f"{s} " + " / ".join(f"{v(100 * t10.loc[s, f'err_media_{m}'])}%" for m in "TNC") for s in SESS)
      + ". Singolo surrogato (mediana): " + "; ".join(
          f"{s} " + " / ".join(f"{v(100 * t10.loc[s, f'err_singolo_{m}'])}%" for m in "TNC") for s in SESS) + ".", "",
      "Numeri per la slide (S1 / S2 / S5):", "",
      f"- medie per condizione, vantaggio Isomap − PCA a d = 3: {tre(t10.stat_dati, segno=True)} punti"]
if valide:
    L += [f"- nullo TME (100 surrogati): mediana {tre(t10.nullo_mediana, segno=True)}, 95° percentile "
          f"{tre(t10.nullo_p95, segno=True)}",
          f"- p = {tre(t10.p, 3)}"]
if valide:
    L += [f"- lettura: i surrogati TME, gaussiani e senza struttura oltre le covarianze marginali, danno già un "
          f"vantaggio di Isomap mediano di {tre(t10.nullo_mediana, segno=True)} punti; i dati non se ne staccano"]
L += [f"- singolo trial (bin di FALCON), d = 3: dati {tre(d3.dati, segno=True)}; gemelli, media "
      f"{tre(gem3.mean(1), segno=True)}; gemello migliore {tre(gem3.max(1), segno=True)}; gemelli sotto i dati "
      f"{' / '.join(str(int(x)) for x in sotto)} su {len(gem_cols)}",
      "", "Nullo di riferimento: TME (Elsayed & Cunningham 2017) con le tre covarianze marginali del tensore 50 × N × 16; "
      "per il singolo trial, 5 gemelli lineari e gaussiani. Il TME conserva la covarianza tra neuroni e quindi lo "
      "spettro PCA: non testa la dimensionalità lineare, solo ciò che va oltre le marginali.",
      f"Fonti: {F10}, results/soglia/step10_nullo.csv, {F10S}; figure results/soglia/step10_tme.png e "
      "results/soglia/step10_isomap_singolo.png."]

# R7
L += ["", "## R7 · Verifica del p", "",
      f"Le permutazioni sono {int(o3.n_perm.iloc[0])} (condizione 3_orologio, {F3}), non 99: per la regola non si "
      f"rilancia e la condizione 7b_orologio_999 non esiste. Il p minimo possibile è 1/{int(o3.n_perm.iloc[0]) + 1} = "
      f"{v(1 / (o3.n_perm.iloc[0] + 1), 3)}; il p osservato è {tre(o3.p, 3)} perché con il seme 0 una delle "
      f"{int(o3.n_perm.iloc[0])} estrazioni lascia i trial al loro posto in tutti e 5 i blocchi (il massimo del nullo "
      f"coincide con il dato: {tre(o3.nullo_c_max)} contro {tre(o3.acc_c)}). Il verdetto di R7 resta \"sì\"."]

# slide
def old(k):
    x = slide.get(k, {}).get("t")
    return " / ".join(x) if isinstance(x, list) else x


L += ["", "## Cosa cambia nelle slide", "",
      "**Slide 5** (oggi i due numeri della quota condivisa sono \"bin legacy\", solo S1):", "",
      f"- quota condivisa per canale sui conteggi: {old('quota_conteggi')}% → {tre(quota[0].quota_canale_mediana)}% "
      f"(S1 / S2 / S5, bin di FALCON; {FQ})",
      f"- quota condivisa con σ = 50 ms: {old('quota_sigma50')}% → {tre(quota[50].quota_canale_mediana)}% ({FQ})",
      "- tolta l'etichetta \"bin legacy\" da questi due numeri.", "",
      "**Slide 6** (k_PA oggi solo con σ = 50 ms):", "",
      f"- restano {old('kpa_02')} (pipeline 02) e {old('kpa_gal')} (Gallego), riprodotti identici;",
      f"- da aggiungere: \"su 9 preprocessing (σ 20-100 ms, con e senza z-score, radice): k_PA "
      f"{' / '.join(f'{int(a)}-{int(b)}' for a, b in zip(g8.k_min, g8.k_max))}\" e il verdetto R8 "
      f"\"{'esistenza robusta' if robusta else 'esistenza NON robusta'}\" ({F8}).", "",
      "**Slide 8** (oggi Isomap e TwoNN sono \"bin legacy\", solo S1):", "",
      f"- Isomap sul singolo trial, d = 3: {old('iso3')} contro {old('iso3_gem')} (gemello migliore "
      f"{old('iso3_gem_max')}) → {tre(d3.dati, segno=True)} contro {tre(gem3.mean(1), segno=True)} (gemello migliore "
      f"{tre(gem3.max(1), segno=True)}), S1 / S2 / S5 ({F10S});",
      f"- curva della figura (d = 1-10, S1): dati {' / '.join(v(x, segno=True) for x in s10[(s10.sessione == 'S1') & (s10.d <= 10)].dati)}; "
      f"gemelli (media) {' / '.join(v(x, segno=True) for x in s10[(s10.sessione == 'S1') & (s10.d <= 10)][gem_cols].mean(1))};",
      f"- TwoNN \"da {old('twonn_min')} a {old('twonn_max')}, uguale sul gemello\" → R9: TwoNN su (a) da {v(ta[0])} a "
      f"{v(ta[1])}, gemelli da {v(td[0])} a {v(td[1])}; verdetto R9 \"{v9}\" ({F9N}, {F9}). Il setup cambia: 160 canali "
      "invece di 25 PC, nessuna finestra di Theiler, estrazioni di n punti;",
      f"- nuovo: medie per condizione contro il nullo TME, Isomap − PCA a d = 3 {tre(t10.stat_dati, segno=True)}"
      + (f", p = {tre(t10.p, 3)}" if valide else "") + f"; verdetto R10 \"{v10}\" ({F10});",
      "- messaggio della slide (\"C'è struttura non lineare, ma modesta\"): sul singolo trial i dati battono i 5 gemelli "
      f"in {sum(int(x) == len(gem_cols) for x in sotto)} sessioni su 3; sulle medie per condizione il vantaggio di "
      f"Isomap è {'spiegato dalle covarianze marginali' if v10 == 'spiegata dalle marginali' else v10} (R10). Il "
      "messaggio va precisato: la struttura non lineare sul singolo trial supera un nullo gaussiano, quella delle "
      "medie per condizione non supera il TME.",
      "", "## Analisi a posteriori", "",
      "Nessuna analisi delle regole R8-R10 è stata rilanciata o modificata dopo aver visto i risultati. Le precisazioni "
      "P1-P8 sono state scritte e committate prima dei calcoli (1aa7c5d)."]
F9B = R / "step9b_theiler_criteri.csv"
if F9B.exists():
    b9 = pd.read_csv(F9B)
    fin = sorted(b9.finestra_ms.unique())

    def riga(stim, k):
        out = []
        for ms in fin:
            c = b9[(b9.stimatore == stim) & (b9.finestra_ms == ms)].set_index("sessione").loc[SESS]
            out.append(f"{ms} ms: " + " / ".join(f"{v(a)} → {v(b)}" for a, b in zip(c[f"{k}_n500"], c[f"{k}_tutti"])))
        return "; ".join(out)

    L += ["", "### R9b · A POSTERIORI: R9 con la finestra di Theiler", "",
          "Chiesta da Valerio dopo aver visto R9, per controllare la lettura sulla \"catena del tempo\". Non ha un "
          "verdetto e non cambia R9 (\"" + v9 + "\"). Tra i vicini di un punto non si contano i punti dello stesso "
          "trial (per le medie: della stessa condizione) entro la finestra; finestre " + ", ".join(f"{m} ms" for m in fin)
          + " (0 = R9: controllo riprodotto). Stessi ingressi, estrazioni e n di R9; DANCo escluso.", "",
          "| finestra | (a) stabile | (a) distinguibile dai gemelli | (b) stabile | (c) stabile | previsione di Altan |",
          "| --- | --- | --- | --- | --- | --- |"]
    for ms in fin:
        c = b9[b9.finestra_ms == ms]
        L.append(f"| {ms} ms | {int(c.a_stabile.sum())}/{len(c)} | {int(c.a_distinguibile.sum())}/{len(c)} | "
                 f"{int(c.b_stabile.sum())}/{len(c)} | {int(c.c_stabile.sum())}/{len(c)} | "
                 f"{int(c.previsione_altan.sum())}/{len(c)} |")
    L += ["", "Mediane da n = 500 a tutti i punti (S1 / S2 / S5):", "",
          "- MLE con k = 10, (a) singolo trial: " + riga("MLE10", "a"),
          "- MLE con k = 10, (b) GPFA: " + riga("MLE10", "b"),
          "- TwoNN, (a) singolo trial: " + riga("TwoNN", "a"),
          "- CorrInt, (a) singolo trial: " + riga("CorrInt", "a"), "",
          "Lettura: cambio relativo mediano (sulle 3 sessioni) da n = 500 a tutti i punti, MLE con k = 10 su (a): "
          + "; ".join(f"{ms} ms {v(100 * b9[(b9.stimatore == 'MLE10') & (b9.finestra_ms == ms)].pipe(lambda c: ((c.a_tutti - c.a_n500) / c.a_n500).median()), 0, True)}%"
                      for ms in fin)
          + ". Senza finestra la stima crolla con n (la catena del tempo); con 100 ms quasi non cambia; con finestre più "
          "larghe torna a salire. Il valore a cui la stima si ferma dipende quindi dalla finestra scelta: anche così "
          "nessuna dimensione intrinseca netta. Con le finestre ≥ 100 ms CorrInt dà sui dati valori più bassi dei "
          "gemelli; MLE con k = 10 più alti con 100 ms e più bassi con 200-500 ms.", "",
          "Fonti: results/soglia/step9b_theiler_criteri.csv, results/soglia/step9b_theiler.csv, "
          "results/soglia/step9b_theiler.md; figura results/soglia/step9b_theiler.png."]
(R / "fase2_sintesi.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

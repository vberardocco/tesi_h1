"""Step 7 (soglia): controlli finali della presentazione.

1. Durata: parole della parte PARLATO delle note di ogni slide, a 130 parole al minuto; il totale delle slide 1-15
   deve stare tra 12 e 15 minuti (le slide di riserva non contano).
2. Numeri: ogni numero scritto nelle slide (testo, tabelle) e nelle note deve essere un valore di slide_dati.json
   (che ha la sua fonte in tracciabilita.md), oppure un parametro delle analisi, un anno, una pagina o un numero di
   slide, elencati qui sotto con la loro origine. Quelli che non rientrano si elencano come "da controllare".
3. Citazioni: ogni testo tra virgolette nelle slide deve essere una delle citazioni di slide_dati.json (già
   controllate parola per parola contro docs/soglia/prompt.md).
Scrive ~/tesi_h1_work/results/soglia/slide/controlli.md e aggiunge il riassunto in fondo a tracciabilita.md.
Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_slide_controlli.py
"""
import json
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

from tesi_h1 import results

DIR = results.RESULTS / "soglia" / "slide"
PPTX = DIR / "presentazione_H1.pptx"
DATI = json.loads((DIR / "slide_dati.json").read_text())
WPM = 130
N_PRINCIPALI = 15

# Parametri delle analisi e riferimenti che non sono risultati (con l'origine)
PARAMETRI = {
    "12": "R1: primi 12 PC (regole_decisione.md); anche 12 trial di LFADS (notebook 04)",
    "66": "R1: 66 canali (regole_decisione.md)", "96": "R2: 96 canali", "90": "R3: 90 canali (Oby)",
    "75": "R3: 75 canali (Degenhart)", "60": "R1: soglia del 60%", "80": "R2: 80% della varianza",
    "95": "R3: 95% della varianza condivisa; 95° percentile", "20": "bin da 20 ms; N = 20-160 (1d); 20 estrazioni",
    "45": "bin da 45 ms (R3)", "30": "σ = 30 ms (R2)", "50": "σ = 50 ms", "200": "200 surrogati (Step 2, Step 3)",
    "5": "5° percentile; 5 blocchi; 5 gemelli; 5 semi", "10": "10 vicini; 10 estrazioni (1d)",
    "25": "25 latenti GPFA / 25 PC / 25 fattori", "15": "K = 15 fattori FA; 15 latenti FA del decoder",
    "3": "3 dimensioni; blocchi da 3 trial; 3 PC", "4": "CEBRA-Time a 4 dimensioni; 4 ripetizioni (slide 5)",
    "1": "1 ripetizione; 1 Hz", "2": "2 trial; 2 PC", "22": "22 canali per sessione nel Frankenstein (1g)",
    "61": "61 canali (5d; Yu 2009)", "28": "28 trial di LFADS (notebook 04, par. 14.8)",
    "16": "16 trial aggiunti (12 + 16, notebook 04)", "40": "40 canali nascosti (co-smoothing)",
    "160": "N fino a 160 canali (1d)", "26": "26 colonne (orologio + 25 latenti)", "0,5": "soglia di 0,5 Hz",
    "0,05": "p < 0,05 (R7)", "100": "pagine/percentuali", "7": "7 ripetizioni; 7 gradi di libertà",
    "6": "6-10 giorni (classe di distanza)", "11": "11-20 giorni", "31": "31-39 giorni", "39": "31-39 giorni",
}
ANNI = {str(a) for a in range(2009, 2027)}
PAGINE = {"624", "626", "1506", "1507", "33", "9"}
DATE = {"3/11", "10 novembre 2026", "30/10"}


def testi_slide(prs):
    out = []
    for i, sl in enumerate(prs.slides, 1):
        pezzi = []
        for sh in sl.shapes:
            if sh.has_text_frame:
                pezzi.append(sh.text_frame.text)
            if sh.has_table:
                for r in sh.table.rows:
                    for c in r.cells:
                        pezzi.append(c.text)
        note = sl.notes_slide.notes_text_frame.text if sl.has_notes_slide else ""
        out.append((i, "\n".join(pezzi), note))
    return out


def numeri(testo):
    t = re.sub(r"\S*/\S*", " ", testo)                                       # percorsi di file
    t = re.sub(r"(?i)notebook 0\d|pipeline 0\d|pipeline del notebook 0\d", " ", t)  # nomi dei notebook
    t = re.sub(r"\b[SRHMKD]\d+\b|\b\d+D\b|k_PA|R²|p\*|\bS1-S\d\b|S\d-S\d", " ", t)   # etichette, non numeri
    for d in DATE:
        t = t.replace(d, " ")
    return re.findall(r"(?<![\w,])[−]?\d+(?:,\d+)?", t)


prs = Presentation(PPTX)
slide = testi_slide(prs)
validi = set()
for k, d in DATI["valori"].items():
    for t in (d["t"] if isinstance(d["t"], list) else [d["t"]]):
        validi.update(numeri(t) + [t])
citazioni = {c["testo"] for c in DATI["citazioni"]}

righe, durata, problemi = [], [], []
for i, testo, note in slide:
    parlato = note.split("NUMERI")[0].replace("PARLATO", "")
    parole = len(parlato.split())
    durata.append((i, parole, parole / WPM * 60))
    for dove, t in (("slide", testo), ("note", note)):
        for n in numeri(t):
            if n in validi:
                tipo = "dato"
            elif n.lstrip("−") in PARAMETRI or n in PARAMETRI:
                tipo = "parametro"
            elif n in ANNI or n in PAGINE:
                tipo = "anno o pagina"
            elif i <= 3 and n in {"8", "13", "9"}:
                tipo = "numero di slide"
            else:
                tipo = "da controllare"
            righe.append((i, dove, n, tipo))
            if tipo == "da controllare":
                problemi.append((i, dove, n, t[max(0, t.find(n) - 40):t.find(n) + 40].replace("\n", " ")))
    for q in re.findall(r"“([^”]+)”", testo):
        if q not in citazioni:
            problemi.append((i, "citazione", q[:40], "non è tra le citazioni controllate"))

tot = sum(sec for i, _, sec in durata if i <= N_PRINCIPALI) / 60
md = ["# Controlli finali della presentazione (Step 7)", "",
      f"Commit {results.code_version()[0]}. File: `{PPTX.name}`, {len(slide)} slide ({N_PRINCIPALI} principali + "
      f"{len(slide) - N_PRINCIPALI} di riserva).", "",
      f"## Durata (parlato delle note, {WPM} parole al minuto)", "",
      "| Slide | parole | secondi |", "| --- | --- | --- |"]
md += [f"| {i} | {p} | {s:.0f} |" for i, p, s in durata if i <= N_PRINCIPALI]
md += ["", f"**Totale slide 1-{N_PRINCIPALI}: {tot:.1f} minuti** (richiesto 12-15). "
       f"{'Nei limiti.' if 12 <= tot <= 15 else 'FUORI DAI LIMITI.'}", "",
       "## Numeri in slide e note", ""]
from collections import Counter
cnt = Counter(t for *_, t in righe)
md += [f"- {k}: {v}" for k, v in sorted(cnt.items())]
md += ["", "Parametri riconosciuti (non risultati):", ""] + [f"- {k}: {v}" for k, v in PARAMETRI.items()]
md += ["", "## Da controllare", ""]
md += [f"- slide {i}, {dove}: `{n}` … {ctx}" for i, dove, n, ctx in problemi] or ["Nessuno."]
(DIR / "controlli.md").write_text("\n".join(md) + "\n")
tr = results.RESULTS / "soglia/tracciabilita.md"
base = tr.read_text().split("\n## Controllo finale")[0].rstrip("\n")
tr.write_text(base + "\n\n## Controllo finale\n\n" +
              f"`scripts/soglia_slide_controlli.py`: {sum(cnt.values())} numeri letti in slide e note; "
              + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) +
              f"; durata del parlato {tot:.1f} minuti. Dettagli in `results/soglia/slide/controlli.md`.\n")
print(f"durata {tot:.1f} min; numeri: {dict(cnt)}; da controllare: {len(problemi)}")
for p in problemi[:40]:
    print("  ", p)
sys.exit(0 if not problemi and 12 <= tot <= 15 else 1)

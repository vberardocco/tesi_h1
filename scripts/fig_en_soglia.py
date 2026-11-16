"""Figure degli script di results/soglia rifatte dai CSV salvati, senza calcoli, con l'aggancio delle figure inglesi.

Per ogni script si eseguono la sua intestazione (import, costanti, funzioni di formato) e il suo blocco della figura,
con le tabelle che il blocco usa lette dai CSV che lo script ha scritto (cartella dei risultati vera, sola lettura).
Le figure si salvano in TESI_RESULTS/soglia (cartella temporanea): i PNG originali e il registro non si toccano.

Uso: TESI_RESULTS=<cartella temporanea> python scripts/fig_en_soglia.py NOME [NOME ...]
NOME: step8 (step8_sigma.png), step9 (step9_iddim.png), step9b (step9b_theiler.png), r9c (r9_curve.png),
slide (slide/fig_s03_trial.png e slide/fig_s07_saturazione.png).
"""
import os
import runpy
import shutil
import sys
import textwrap
from pathlib import Path

GIT = Path.home() / "tesi_h1_git"
sys.path.insert(0, str(GIT / "src"))
if "TESI_RESULTS" not in os.environ:
    sys.exit("TESI_RESULTS non impostata: le figure si rifanno solo con il registro in una cartella temporanea")
from tesi_h1 import fig_en  # noqa: E402

fig_en.install("soglia")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REAL = Path.home() / "tesi_h1_work" / "results" / "soglia"
TMP = Path(os.environ["TESI_RESULTS"]) / "soglia"
TMP.mkdir(parents=True, exist_ok=True)


def lines(name):
    return (GIT / "scripts" / name).read_text(encoding="utf-8").split("\n")


def head(src, stop):
    return "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith(stop))])


def block(src, start, end):
    a = next(i for i, l in enumerate(src) if l.strip().startswith(start))
    b = next(i for i in range(a, len(src)) if src[i].strip().startswith(end))
    return textwrap.dedent("\n".join(src[a:b + 1]))


def run(name, stop, start, end, data):
    src = lines(name)
    ns = {"__name__": "fig_en_soglia"}
    exec(compile(head(src, stop), f"{name}:intestazione", "exec"), ns)
    ns.update(data(ns))
    exec(compile(block(src, start, end), f"{name}:figura", "exec"), ns)


def step8(ns):
    df = pd.read_csv(REAL / "step8_sigma.csv")
    return dict(griglia=ns["soglia2"].griglia_r8(), df=df, robusta=bool((df.k_pa >= 1).all()))


def step9(ns):
    rias = pd.read_csv(REAL / "step9_iddim.csv")
    cr = pd.read_csv(REAL / "step9_criteri.csv")
    replica = bool(cr.previsione_altan.all())
    return dict(rias=rias, cr=cr, stimatori=list(ns["soglia2"].STIMATORI), replica=replica,
                verdetto="previsione P2 confermata" if replica else "previsione P2 non confermata",
                estrazioni_danco=int(rias[rias.stimatore == "DANCo"].n_estr.max()))


def step9b(ns):
    return dict(rias=pd.read_csv(REAL / "step9b_theiler.csv"))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "step8":
            run("soglia_step8.py", "sess = {nome", "# 3 · figura", 'log("figura salvata")', step8)
        elif name == "step9":
            run("soglia_step9.py", "def prepara():", "# 5 · figura", 'log("figura salvata")', step9)
        elif name == "step9b":
            run("soglia_step9b.py", 'if __name__ == "__main__":', "# figura: S1", 'log("figura salvata")', step9b)
        elif name == "r9c":
            ns = runpy.run_path(str(GIT / "scripts" / "soglia_r9c_curve.py"), run_name="fig_en_soglia")
            ns["figura"](pd.read_csv(REAL / "r9_controlli.csv"))
        elif name == "slide":
            shutil.copy(REAL / "step1d_estrazioni.csv", TMP / "step1d_estrazioni.csv")
            runpy.run_path(str(GIT / "scripts" / "soglia_figure_slide.py"), run_name="__main__")
        else:
            raise SystemExit(f"nome sconosciuto: {name}")
        print("fatto:", name)

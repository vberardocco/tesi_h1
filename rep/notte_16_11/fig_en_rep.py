"""Figure di rep/angles, rep/fasi e rep/kin rifatte per le versioni inglesi (notte del 16/11), senza toccare gli originali.

- angles: i dati sono in rep/angles/angles.pkl (RES, COMMON); si eseguono l'intestazione di rep/angles.py (fino al
  caricamento delle sessioni, escluso) e il suo blocco delle figure, con OUT in una cartella temporanea. Bin di
  FALCON (le repliche del 29/10 usavano falcon_patch).
- fasi: i dati sono in rep/fasi/fasi_04.pkl (PRED, y, PH); si esegue il blocco della figura di rep/make_fasi.py
  (matrici di confusione), con FIGS temporanea. Bin vecchi (il controllo fasi gira sul 04 originale).
- kin: rep/kin_check.py non salva le curve della figura, solo la tabella: si riesegue tutto lo script (correlazioni
  sulla cinematica, pochi secondi, nessun registro), con OUT temporanea e io.load_session con i bin vecchi come il
  29/10; la tabella rifatta si confronta con rep/kin/kin_check.csv.

Uso: python fig_en_rep.py CARTELLA_TEMPORANEA angles|fasi|kin [...]
"""
import pickle
import sys
import textwrap
from pathlib import Path

GIT = Path.home() / "tesi_h1_git"
W = Path.home() / "tesi_h1_work"
sys.path.insert(0, str(W / "src"))
from tesi_h1 import fig_en  # noqa: E402

TMP = Path(sys.argv[1])
fig_en.install("rep_varie")
import matplotlib  # noqa: E402
matplotlib.use("Agg")


def src(name):
    return (GIT / "rep" / name).read_text(encoding="utf-8").split("\n")


def between(lines, start, end, include_end=True):
    a = next(i for i, l in enumerate(lines) if l.strip().startswith(start))
    b = next(i for i in range(a + 1, len(lines)) if lines[i].strip().startswith(end))
    return textwrap.dedent("\n".join(lines[a:b + 1 if include_end else b]))


for what in sys.argv[2:]:
    if what == "angles":
        L = src("angles.py")
        head = "\n".join(l for l in L[:next(i for i, l in enumerate(L) if l.startswith("S = {sid: io.load_session"))]
                          if "falcon_patch" not in l)       # superato: con io.py nuovo si ferma; qui i dati vengono dal pickle
        ns = {"__name__": "fig_en_rep"}
        exec(compile(head, "angles.py:intestazione", "exec"), ns)
        ns["OUT"] = TMP / "angles"
        (ns["OUT"] / "figures").mkdir(parents=True, exist_ok=True)
        d = pickle.load(open(W / "rep/angles/angles.pkl", "rb"))
        ns.update(RES=d["RES"], COMMON=d["COMMON"])
        ns["PAIRS"] = [(ns["SIDS"][0], ns["SIDS"][1]), (ns["SIDS"][0], ns["SIDS"][2]), (ns["SIDS"][1], ns["SIDS"][2])]
        exec(compile(between(L, "# --- figure: una per metodo e K", 'log("figure salvate; fine")'), "angles.py:figure", "exec"), ns)
    elif what == "fasi":
        L = src("make_fasi.py")
        code = between(L, "SHOW = [", 'fig.tight_layout(); fig.savefig(FIGS / "fasi_confusione.png"')
        code = code.replace("; plt.show()", "")
        import numpy as np
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        d = pickle.load(open(W / "rep/fasi/fasi_04.pkl", "rb"))
        plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,   # lo stile del notebook (setup del 04)
                             "axes.spines.top": False, "axes.spines.right": False})
        ns = dict(np=np, plt=plt, confusion_matrix=confusion_matrix, PRED=d["PRED"], y=d["y"], PH=d["PH"],
                  K=len(d["PH"]), FIGS=TMP / "fasi" / "figures")
        ns["FIGS"].mkdir(parents=True, exist_ok=True)
        exec(compile(code, "make_fasi.py:figura", "exec"), ns)
    elif what == "kin":
        L = src("kin_check.py")
        text = "\n".join(L)
        old = 'OUT = W / "rep" / "kin"; OUT.mkdir(exist_ok=True)'
        assert old in text
        text = text.replace(old, f'OUT = Path("{TMP / "kin"}"); OUT.mkdir(parents=True, exist_ok=True)')
        old2 = "from tesi_h1 import io"
        text = text.replace(old2, old2 + "\nimport functools as _ft\nio.load_session = _ft.partial(io.load_session, bins=\"legacy\")  # come il 29/10 (io.py di allora)", 1)
        exec(compile(text, "kin_check.py", "exec"), {"__name__": "__main__"})
    else:
        raise SystemExit(what)
    print("fatto:", what)

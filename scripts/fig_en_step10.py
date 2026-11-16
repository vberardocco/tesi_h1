"""Figure di scripts/soglia_step10.py (step10_tme.png, step10_isomap_singolo.png) dai CSV salvati, senza calcoli.

Lo script non ha uno stadio "solo figure": qui si eseguono la sua intestazione (import, costanti, virgola) e il suo
blocco "# figure" (righe tra "# figure" e "# md"), con righe, nulli e singolo letti da step10_tme.csv,
step10_nullo.csv e step10_singolo.csv della cartella dei risultati vera (sola lettura). Le figure si salvano in
TESI_RESULTS/soglia (cartella temporanea), con l'aggancio di fig_en (run "soglia").
Uso: TESI_RESULTS=<cartella temporanea> python scripts/fig_en_step10.py
"""
import os
import sys
from pathlib import Path

GIT = Path.home() / "tesi_h1_git"
sys.path.insert(0, str(GIT / "src"))
if "TESI_RESULTS" not in os.environ:
    sys.exit("TESI_RESULTS non impostata")
from tesi_h1 import fig_en  # noqa: E402

fig_en.install(sys.argv[1] if len(sys.argv) > 1 else "soglia")
import pandas as pd  # noqa: E402

src = (GIT / "scripts" / "soglia_step10.py").read_text(encoding="utf-8").split("\n")
head = "\n".join(src[:next(i for i, l in enumerate(src) if l.startswith("def nwb("))])
a = next(i for i, l in enumerate(src) if l.startswith("# figure"))
b = next(i for i, l in enumerate(src) if l.startswith("# md"))
ns = {"__name__": "fig_en_step10"}
exec(compile(head, "soglia_step10.py:intestazione", "exec"), ns)
REAL = Path.home() / "tesi_h1_work" / "results" / "soglia"
df = pd.read_csv(REAL / "step10_tme.csv")
ns["righe"] = df.to_dict("records")
ns["nulli"] = pd.read_csv(REAL / "step10_nullo.csv").to_dict("records")
ns["singolo"] = pd.read_csv(REAL / "step10_singolo.csv").to_dict("records")
if not df.valida.all():
    ns["verdetto"] = "inapplicabile"
else:
    sotto = int((df.p < 0.05).sum())
    ns["verdetto"] = {3: "struttura non lineare oltre le marginali", 0: "spiegata dalle marginali"}.get(sotto, "misto")
exec(compile("\n".join(src[a:b]), "soglia_step10.py:figure", "exec"), ns)
print("figure in", ns["OUT"])

"""Rifà le figure di uno script con l'aggancio delle figure inglesi (tesi_h1.fig_en), senza rifare i calcoli.

Uso: TESI_RESULTS=<cartella temporanea> python scripts/fig_en_run.py RUN SCRIPT [argomenti dello script]
Esegue SCRIPT (con runpy) dopo fig_en.install(RUN): ogni savefig salva anche pickle e stringhe in
~/tesi_h1_work/fig_en/RUN/. Lo script deve avere uno stadio "solo figure" (es. --solo-figura) che non scrive nel
registro; TESI_RESULTS deve puntare a una cartella temporanea (controllo: si rifiuta di partire altrimenti).
"""
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "tesi_h1_git" / "src"))
if "TESI_RESULTS" not in os.environ:
    sys.exit("TESI_RESULTS non impostata: le figure si rifanno solo con il registro in una cartella temporanea")
from tesi_h1 import fig_en  # noqa: E402

run, script, *args = sys.argv[1:]
print("fig_en:", fig_en.install(run))
sys.argv = [script, *args]
runpy.run_path(script, run_name="__main__")

"""R9 controlli (a posteriori), passo 2: calibrazione del guadagno g del generatore (regole: docs/soglia/regole_r9_controlli.md).
Per ogni quota (0,167; 0,45; 0,65) e σ_lat (5, 10 bin): bisezione su g, seme 0. Scrive soglia_cache/r9c/calibrazione.json.
Uso: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue PYTHONPATH=src python scripts/soglia_r9c_calibra.py
"""
import json
import time
from pathlib import Path

import numpy as np

from tesi_h1 import soglia2

C = Path.home() / "tesi_h1_work/soglia_cache"
fr = np.load(C / "fase2/S1_freq_a.npy")
OUT = C / "r9c/calibrazione.json"
cal = json.loads(OUT.read_text()) if OUT.exists() else {}
for sl in (5, 10):
    for q in soglia2.QUOTE_CONTROLLO:
        k = f"{q}_{sl}"
        if k in cal:
            continue
        t = time.time()
        g, qm, storia = soglia2.calibra_g(fr, q, sl, n_jobs=6)
        cal[k] = dict(quota=q, sigma_lat=sl, g=g, quota_fa=qm, storia=storia, secondi=time.time() - t)
        OUT.write_text(json.dumps(cal, indent=1))
        print(k, round(g, 4), round(qm, 4), f"{time.time() - t:.0f} s", flush=True)

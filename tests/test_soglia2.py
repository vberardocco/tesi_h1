"""Test del generatore dei controlli di R9 (a posteriori; regole in docs/soglia/regole_r9_controlli.md, commit 067e8f5).

T1: la quota FA misurata come nella slide 5 è entro ± 0,02 dal valore richiesto, con il g calibrato.
T2: tassi attesi smussati, senza Poisson, d = 6, un bin ogni 10 e ogni 20: TwoNN e MLE10 tra 4,5 e 7,5.
T3: come T2 con d = 3: tra 2,5 e 4,5, mediana sotto quella di T2.
Modifica a posteriori (opzione 1): T2 e T3 solo al g del livello 0,167, sulle mediane dei 3 semi.
I tassi attesi dipendono da g (exp(g S)): per questo T2 e T3 usano il g calibrato del livello 0,167 (per σ_lat).
Servono le frequenze di S1 (soglia_cache/fase2/S1_freq_a.npy) e la calibrazione (scripts/soglia_r9c_calibra.py).
Uso: NUMBA_THREADING_LAYER=workqueue PYTHONPATH=~/tesi_h1_git/src pytest tests/test_soglia2.py
"""
import json
from pathlib import Path

import numpy as np
import pytest

from tesi_h1 import soglia2

C = Path.home() / "tesi_h1_work/soglia_cache"
F_FREQ, F_CAL = C / "fase2/S1_freq_a.npy", C / "r9c/calibrazione.json"
pytestmark = pytest.mark.skipif(not (F_FREQ.exists() and F_CAL.exists()), reason="manca la calibrazione")
CAL = json.loads(F_CAL.read_text()) if F_CAL.exists() else {}
LIVELLI = sorted(CAL)
SEMI = (0, 1, 2)


def _stime(d, g, sigma_lat, seme, m):
    gen = soglia2.genera_controllo(np.load(F_FREQ), g, seme, d=d, sigma_lat=sigma_lat)
    X = soglia2.preprocessa_a(gen["tassi"])
    return {s: float(np.median(v)) for s, v in soglia2.stime_diradamento(X, m).items()}


def test_lettura_diradamento():
    """Le letture delle regole su casi scritti a mano."""
    assert soglia2.lettura_diradamento(6.0, 7.4, 6) == dict(stabile=True, intorno=True)
    assert soglia2.lettura_diradamento(6.0, 7.6, 6) == dict(stabile=False, intorno=False)
    assert soglia2.lettura_diradamento(20.0, 21.0, 6) == dict(stabile=True, intorno=False)


def test_dirada_sfasamenti():
    X = np.arange(25)[:, None]
    assert [len(soglia2.dirada(X, 10, o)) for o in range(10)] == [3] * 5 + [2] * 5
    assert soglia2.dirada(X, 10, 3)[:, 0].tolist() == [3, 13, 23]


@pytest.mark.parametrize("livello", LIVELLI)
def test_T1_quota_fa(livello):
    c = CAL[livello]
    gen = soglia2.genera_controllo(np.load(F_FREQ), c["g"], 0, sigma_lat=c["sigma_lat"])
    q = soglia2.quota_fa_slide5(gen["conteggi"], n_jobs=6)
    assert abs(q - c["quota"]) <= 0.02, (livello, q)


@pytest.mark.parametrize("livello", [k for k in LIVELLI if k.startswith("0.167_")])
def test_T2_T3_senza_rumore(livello):
    """Modifica a posteriori (opzione 1): solo al g del livello 0,167, sulle mediane dei 3 semi a m = 10 e m = 20."""
    c = CAL[livello]
    for m in (10, 20):
        t2 = [_stime(6, c["g"], c["sigma_lat"], s, m) for s in SEMI]
        t3 = [_stime(3, c["g"], c["sigma_lat"], s, m) for s in SEMI]
        for stim in ("TwoNN", "MLE10"):
            v2, v3 = np.median([r[stim] for r in t2]), np.median([r[stim] for r in t3])
            assert 4.5 <= v2 <= 7.5, ("T2", livello, m, stim, v2)
            assert 2.5 <= v3 <= 4.5, ("T3", livello, m, stim, v3)
            assert v3 < v2, ("T3 mediana", livello, m, stim)

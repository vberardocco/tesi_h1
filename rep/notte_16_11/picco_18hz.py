"""Picco dello spettro della popolazione (la chiave `ctrl_hz` della slide 10), con i bin di FALCON e con quelli vecchi.

Il valore viene dal §11 del 04 ("Un ritmo a 18 Hz nei conteggi", cella 145 della sorgente), che il 04 esteso non
riesegue (il §11 è tra le celle tolte). Qui lo stesso codice: istanti di tutti gli spike dei canali attivi, contati a
1 ms dall'inizio della sessione, spettro di potenza, frequenza con più potenza sopra i 5 Hz. Gli istanti degli spike
non dipendono dai bin; dai bin dipendono solo i canali attivi e l'inizio della griglia a 1 ms (s.times[0]).

Uso: python picco_18hz.py [--registro]   (con --registro scrive la riga nel registro, esperimento replica_04_estesa)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "tesi_h1_work" / "src"))
from tesi_h1 import io  # noqa: E402

SESS = (Path.home() / "tesi_h1_work" / "data/raw/sub-HumanPitt-held-in-calib"
        / "sub-HumanPitt-held-in-calib_ses-19250108T110520.nwb")


def picco(bins):
    s = io.load_session(SESS, bins=bins)
    active = io.active_units(s, min_hz=0.5)
    st_pop = np.concatenate([s.spike_times[u] for u in active])
    h1, _ = np.histogram(st_pop, bins=np.arange(s.times[0], s.times[-1] + io.BIN_S, 0.001))
    f1 = np.fft.rfftfreq(len(h1), d=0.001)
    s1 = np.abs(np.fft.rfft(h1 - h1.mean())) ** 2
    k = np.argmax(s1 * (f1 > 5))
    return float(f1[k]), len(active)


if __name__ == "__main__":
    out = {b: picco(b) for b in ("falcon", "legacy")}
    for b, (f, n) in out.items():
        print(f"bin {b}: {n} canali attivi, picco a {f:.2f} Hz")
    if "--registro" in sys.argv:
        from tesi_h1 import results
        results.log_run({"picco_hz": out["falcon"][0], "canali_attivi": float(out["falcon"][1])},
                        esperimento="replica_04_estesa", method="spettro_popolazione", latent_dim=None, decoder=None,
                        session="S1_set_1", bins="falcon", split=None, condition="11_picco_spettro", fold=None,
                        k_shot=None, H_ms=None, seed=None)
        print("scritto nel registro")

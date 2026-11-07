"""Registra in h1_runs.csv il test della slide 10 (R7) con latenti GPFA offline e online.

I numeri non si ricalcolano: si leggono da results/slide10_online/, prodotti da
`scripts/slide10_online.py --fase test` (commit a308c23, risultati in 465dc73).

Chiavi uguali a soglia_step3.py (esperimento "soglia", GPFA 25, knn10, cv5_trial, seme 0), con condizioni nuove,
così le righe di "3_orologio" restano quelle restituite da load_runs:
- "3_orologio_offline": latenti di 04_rep (smoothing offline a pezzi da 30 bin); stessi valori di "3_orologio",
  più il p esatto sui 6^5 = 7776 scambi;
- "3_orologio_online": latenti causali (clock_gpfa_online.gpfa_online, stessi parametri GPFA, nessun refit);
- "3_orologio_offline_R7", "3_orologio_online_R7": verdetto R7 sulle tre sessioni (diff > 0 e p < 0,05).

    PYTHONPATH=src python scripts/slide10_online_registro.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tesi_h1 import results, soglia                  # noqa: E402

OUT = ROOT / "results" / "slide10_online"
BASE = dict(esperimento="soglia", method="GPFA", latent_dim=25, decoder="knn10", bins="falcon",
            split="cv5_trial", fold=None, k_shot=None, H_ms=None)


def metriche_sessione(r, v: str) -> dict:
    """Le metriche di una sessione per la variante v ("offline" o "online"); nomi come in soglia_step3."""
    m = {
        "n_canali": r["canali"],
        "acc_a": r["orologio"],
        "acc_b": r[f"gpfa_{v}"],
        "acc_c": r[f"orologio_gpfa_{v}"],
        "diff_c_a": r[f"diff_{v}"],
        "caso": 12.5,
        "n_perm": 200,
        "p": r[f"p200_{v}"],
        "nullo_c_mediana": r[f"nullo200_mediana_{v}"],
        "nullo_c_p95": r[f"nullo200_p95_{v}"],
        "p_esatto": r[f"p_esatto_{v}"],
        "n_ge_esatto": r[f"n_ge_{v}"],
        "n_scambi": r[f"n_scambi_{v}"],
        "nullo_esatto_mediana": r[f"nullo_mediana_{v}"],
        "nullo_esatto_p95": r[f"nullo_p95_{v}"],
        "nullo_esatto_max_non_identita": r[f"nullo_max_non_identita_{v}"],
    }
    pesi = [float(x) for x in str(r[f"pesi_{v}"]).split()]
    assert len(pesi) == 5, pesi
    m.update({f"peso_blocco{i}": w for i, w in enumerate(pesi)})
    return m


def metriche_finestra(fin: pd.DataFrame) -> dict:
    """Finestra causale e tau della GPFA (25 latenti × 5 blocchi) di una sessione."""
    return {
        "W_bin_min": fin.W_bin.min(),
        "W_bin_max": fin.W_bin.max(),
        "W_3tau_senza_tetto_min": fin.W_3tau_senza_tetto.min(),
        "W_3tau_senza_tetto_max": fin.W_3tau_senza_tetto.max(),
        "tau_ms_min": fin.tau_ms.min(),
        "tau_ms_mediana": fin.tau_ms.median(),
        "tau_ms_max": fin.tau_ms.max(),
        "corr_online_offline_mediana": fin.corr_online_offline.median(),
    }


def righe():
    tab = pd.read_csv(OUT / "tabella.csv", float_precision="round_trip").set_index("sessione")
    fin = pd.read_csv(OUT / "finestre_tau.csv", float_precision="round_trip")
    assert list(tab.index) == list(soglia.SESSIONI), tab.index
    out = []
    for v in ("offline", "online"):
        ok_200, ok_esatto = [], []
        for nome, r in tab.iterrows():
            m = metriche_sessione(r, v)
            if v == "online":
                m["perdita_online"] = r["perdita_online"]
                m.update(metriche_finestra(fin[fin.sessione == nome]))
            ok_200.append(m["diff_c_a"] > 0 and m["p"] < 0.05)
            ok_esatto.append(m["diff_c_a"] > 0 and m["p_esatto"] < 0.05)
            out.append((m, dict(BASE, session=soglia.CHIAVI[nome], condition=f"3_orologio_{v}", seed=0)))
        r7 = {"R7_si": float(all(ok_200)), "n_sessioni_ok": float(sum(ok_200)),
              "R7_si_esatto": float(all(ok_esatto)), "n_sessioni_ok_esatto": float(sum(ok_esatto))}
        out.append((r7, dict(BASE, session=None, condition=f"3_orologio_{v}_R7", seed=None)))
    return out


if __name__ == "__main__":
    tutte = righe()
    for _, chiavi in tutte:                          # prima controllo tutto, poi scrivo
        results.check_keys(**chiavi)
    for m, chiavi in tutte:
        assert all(np.isfinite(float(x)) for x in m.values()), (chiavi, m)
    for m, chiavi in tutte:
        results.log_run(m, **chiavi)
        print(chiavi["condition"], chiavi["session"], len(m), "metriche")
    print("righe scritte:", sum(len(m) for m, _ in tutte), "in", results.RUNS)

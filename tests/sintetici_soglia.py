"""Dati sintetici per tests/test_soglia.py (sessioni con trial e fasi come in H1)."""
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter1d

from tesi_h1 import soglia

FASI_A = ["Presentation", "Reach", "Presentation", "Orient", "SnapTo", "Presentation", "Shape", "Presentation",
          "Grasp", "Presentation", "Carry", "Presentation", "Orient2", "Presentation", "Release"]
FASI_B = ["Presentation", "Reach", "Orient", "SnapTo", "Presentation", "Shape", "Presentation", "Grasp",
          "Presentation", "Carry", "Orient2", "Presentation", "Release"]
DURATA = {"Presentation": 70, "Reach": 70, "Orient": 60, "SnapTo": 25, "Shape": 30, "Grasp": 40, "Carry": 70,
          "Orient2": 70, "Release": 40}


def _forma(nome, j, u):
    """Latente j durante il segmento `nome`, in funzione del tempo relativo u in [0, 1]: fissa per (nome, j)."""
    r = np.random.default_rng(zlib.crc32(f"{nome}|{j}".encode()))
    a, ph = r.normal(size=3), r.uniform(0, 2 * np.pi, 3)
    return r.normal() + sum(a[m] * np.sin(np.pi * (m + 1) * u + ph[m]) for m in range(3))


def sessione(seme, compito=True, N=100, n_trial=15, profondita=0.15, seme_pesi=123, taglia_ultimo=True):
    """Una sessione sintetica: conteggi di Poisson a 20 ms con 4 latenti.

    compito=True: i latenti dipendono solo dalla fase (con la fase successiva per Presentation) e dal tempo
    relativo dentro il segmento; compito=False: 4 latenti lisci indipendenti dal compito (seme della sessione).
    Pesi dei canali e frequenze di base dipendono solo da seme_pesi; durate (±45%), varianti della sequenza e
    rumore dal seme. Ogni trial dopo il primo comincia con 4 bin di Release; Intertrial all'inizio e alla fine,
    più un primo bin senza etichetta, come in H1. Con taglia_ultimo l'ultimo trial finisce senza Release, come
    in S1 (la chiave "Presentation>fine" c'è in un solo trial). Restituisce (counts, fase, trial)."""
    rp = np.random.default_rng(seme_pesi)
    W = rp.normal(size=(N, 4)) * profondita
    base = rp.uniform(2, 25, N) * soglia.BIN_S
    rng = np.random.default_rng(seme)
    fase, trial, lat = [""], [1], [np.zeros(4)]
    fase += ["Intertrial"] * 10
    trial += [1] * 10
    lat += [np.zeros(4)] * 10
    for t in range(1, n_trial + 1):
        seq = FASI_A if rng.random() < 0.5 else FASI_B
        if taglia_ultimo and t == n_trial:
            seq = seq[:-1]
        if t > 1:
            fase += ["Release"] * 4
            trial += [t] * 4
            lat += [np.zeros(4)] * 4
        for i, f in enumerate(seq):
            L = max(2, int(round(DURATA[f] * (1 + rng.uniform(-0.45, 0.45)))))
            nome = f
            if f == "Presentation":
                nome = "Presentation>" + next((g for g in seq[i + 1:] if g != "Presentation"), "fine")
            u = (np.arange(L) + 0.5) / L
            lat += list(np.stack([_forma(nome, j, u) for j in range(4)], 1))
            fase += [f] * L
            trial += [t] * L
    fase += ["Intertrial"] * 20
    trial += [n_trial] * 20
    lat += [np.zeros(4)] * 20
    lat = np.array(lat)
    if compito:
        lat = (lat - lat.mean(0)) / lat.std(0)
    else:
        lat = gaussian_filter1d(rng.normal(size=lat.shape), 15, axis=0)
        lat = (lat - lat.mean(0)) / lat.std(0)
    rate = base[None, :] * np.exp(lat @ W.T - 0.5 * (W ** 2).sum(1)[None, :])
    return rng.poisson(rate), np.array(fase, dtype=object), np.array(trial)


def sessioni_1g(compito=True, semi=(1, 2, 3), **kw):
    """Tre sessioni sintetiche come soglia.Dati1g (pipeline 1a), tutti i canali 'attivi'."""
    out = {}
    for nome, s in zip(("S1", "S2", "S5"), semi):
        counts, fase, trial = sessione(s, compito=compito, **kw)
        out[nome] = soglia.Dati1g(Y=soglia.pipeline_gallego(counts), fase=fase, trial=trial,
                                  attivi=np.arange(counts.shape[1]))
    return out


SEQ_OROLOGIO = ["Presentation", "Reach", "Presentation", "Orient", "SnapTo", "Presentation", "Shape", "Presentation",
                "Grasp", "Presentation", "Carry", "Presentation", "Orient2", "Presentation", "Release"]


def sessione_orologio(seme, informativi, n_trial=15, d=25, variazione=0.4):
    """Step 3: 15 trial con la sequenza di fasi di H1; restituisce (clock, latenti T × d, fase, trial).

    informativi=False (T7): durate di fase uguali in tutti i trial, quindi la fase è una funzione del solo
    tempo dall'inizio del trial; i latenti sono funzioni lisce dell'orologio (uguali in ogni trial) più rumore.
    informativi=True (T8): durate variabili di ±variazione, quindi l'orologio non basta; ogni fase ha un suo
    vettore medio nei latenti (più rumore liscio), quindi i latenti portano la fase."""
    rng = np.random.default_rng(seme)
    rf = np.random.default_rng(1000)                           # struttura fissa: forme e medie per fase
    freq, fase0 = rf.uniform(0.05, 0.6, d), rf.uniform(0, 2 * np.pi, d)
    medie = {f: rf.normal(size=d) for f in sorted(set(SEQ_OROLOGIO))}   # sorted: l'ordine di un set di stringhe cambia tra processi
    clock, fase, trial = [], [], []
    for t in range(1, n_trial + 1):
        n = 0
        for f in SEQ_OROLOGIO:
            L = DURATA[f] if not informativi else max(3, int(round(DURATA[f] * (1 + rng.uniform(-variazione, variazione)))))
            fase += [f] * L
            trial += [t] * L
            clock += list((n + np.arange(L)) * soglia.BIN_S)
            n += L
    clock, fase, trial = np.array(clock), np.array(fase, dtype=object), np.array(trial)
    rumore = gaussian_filter1d(rng.normal(size=(len(clock), d)), 5, axis=0)
    rumore /= rumore.std(0)
    if informativi:
        lat = np.stack([medie[f] for f in fase]) + 1.5 * rumore
    else:
        lat = np.sin(2 * np.pi * freq[None, :] * clock[:, None] + fase0[None, :]) + 1.0 * rumore
    return clock, lat, fase, trial

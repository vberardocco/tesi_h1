"""Confronti di dimensionalità con le soglie della letteratura (docs/soglia/prompt.md, Step 1 e 2).

Funzioni piccole, ognuna con un test su dati sintetici in tests/test_soglia.py. Convenzioni:

- matrici tempo × canali; conteggi a 20 ms con i bin di FALCON (io.load_session, bins="falcon");
- "bin dei trial": bin con un'etichetta di fase diversa da Intertrial e dall'etichetta vuota;
- PCA = autovalori della matrice di covarianza dei bin scelti (con lo z-score: della correlazione);
- nullo = circular shift indipendente per canale su tutta la sessione: spostamento uniforme tra 2 s e
  T − 2 s, esclusi ±2 s attorno a ogni multiplo della durata mediana del trial (Step 2, regola R5);
- FA = sklearn FactorAnalysis con svd_method="lapack" e random_state=0, come nel notebook 02.
"""
from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

BIN_S = 0.02
ESCLUSE = ("Intertrial", "")                      # etichette fuori dai trial
SESSIONI = {"S1": "19250108T110520", "S2": "19250113T120811", "S5": "19250120T115044"}
CHIAVI = {"S1": "S1_set_1", "S2": "S2_set_1", "S5": "S5_set_1"}   # chiavi FALCON per il registro
DATA = Path.home() / "000954"
REP = Path.home() / "tesi_h1_work/rep"


# --------------------------------------------------------------------------------------------
# Dati
# --------------------------------------------------------------------------------------------
def nome_base(tag: str) -> str:
    """'Presentation3' -> 'Presentation' (come base_tag nel notebook 04): un'etichetta per tutte le presentazioni."""
    return "Presentation" if tag.startswith("Presentation") else tag


@dataclass
class Sessione:
    nome: str                        # "S1", "S2", "S5"
    sid: str                         # "19250108T110520"
    chiave: str                      # chiave FALCON, per il registro
    counts: np.ndarray               # T × N conteggi a 20 ms (bin di FALCON), solo canali attivi
    attivi: np.ndarray               # indici originali (0-175) dei canali attivi
    fase: np.ndarray                 # T etichette di fase (Presentation unica, "" se nessuna)
    trial: np.ndarray                # T numeri di trial (da TrialNum)
    spike_times: list = field(repr=False, default_factory=list)   # istanti degli spike dei canali attivi (s)
    t0: float = 0.0                  # la sessione copre [t0, t1)
    t1: float = 0.0

    @property
    def maschera(self) -> np.ndarray:
        """Bin dei trial: senza Intertrial e senza l'etichetta vuota."""
        return ~np.isin(self.fase, ESCLUSE)

    @property
    def durata_trial(self) -> int:
        """Durata mediana dei trial, in bin (da TrialNum, su tutta la sessione)."""
        return durata_mediana(self.trial)

    @property
    def rate_hz(self) -> np.ndarray:
        return self.counts.sum(0) / (len(self.counts) * BIN_S)


def durata_mediana(trial) -> int:
    _, n = np.unique(np.asarray(trial), return_counts=True)
    return int(round(np.median(n)))


def carica(nome: str, min_hz: float = 0.5, controlla_rep: bool = True) -> Sessione:
    """Una sessione dal file NWB con i bin di FALCON; i conteggi si confrontano con X_counts della replica."""
    from . import io
    sid = SESSIONI[nome]
    s = io.load_session(DATA / "sub-HumanPitt-held-in-calib" / f"sub-HumanPitt-held-in-calib_ses-{sid}.nwb",
                        bins="falcon")
    act = io.active_units(s, min_hz=min_hz)
    counts = s.spikes[:, act]
    if controlla_rep:
        rep = pickle.load(open(REP / sid / "02_rep.pkl", "rb"))["arrays"]
        if not (np.array_equal(rep["ACTIVE"], act) and np.array_equal(rep["X_counts"], counts)):
            raise ValueError(f"{sid}: conteggi diversi da X_counts della replica")
    fase = np.array([nome_base(p) for p in io.phase_per_bin(s)], dtype=object)
    return Sessione(nome=nome, sid=sid, chiave=CHIAVI[nome], counts=counts, attivi=act, fase=fase,
                    trial=s.trial_num.copy(), spike_times=[s.spike_times[u] for u in act],
                    t0=float(s.times[0] - BIN_S / 2), t1=float(s.times[-1] + BIN_S / 2))


# --------------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------------
def liscia(X, sigma_ms: float, bin_s: float = BIN_S) -> np.ndarray:
    """Smoothing gaussiano lungo il tempo, canale per canale (mode="nearest" come nel notebook 02)."""
    return gaussian_filter1d(np.asarray(X, float), (sigma_ms / 1000) / bin_s, axis=0, mode="nearest")


def pipeline_gallego(counts) -> np.ndarray:
    """1a: radice quadrata dei conteggi, poi gaussiana con σ = 50 ms (Gallego 2018)."""
    return liscia(np.sqrt(np.asarray(counts, float)), 50)


def pipeline_silvernagel(counts) -> np.ndarray:
    """1b: conteggi, gaussiana con σ = 30 ms (Silvernagel 2026)."""
    return liscia(counts, 30)


def pipeline_02(counts) -> np.ndarray:
    """Notebook 02: conteggi, gaussiana con σ = 50 ms, in Hz (lo z-score si applica dopo)."""
    return liscia(counts, 50) / BIN_S


# --------------------------------------------------------------------------------------------
# Spettro
# --------------------------------------------------------------------------------------------
def autovalori(X, zscore: bool = False) -> np.ndarray:
    """Autovalori della covarianza delle colonne (della correlazione con zscore), in ordine decrescente."""
    X = np.asarray(X, float)
    X = X - X.mean(0)
    if zscore:
        X = X / X.std(0, ddof=1)
    C = X.T @ X / (len(X) - 1)
    return np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)


def quota_primi(ev, k: int) -> float:
    """Frazione della varianza nei primi k autovalori."""
    ev = np.asarray(ev, float)
    return float(ev[:k].sum() / ev.sum())


def n_per(ev, q: float) -> int:
    """Numero minimo di componenti con varianza cumulativa ≥ q."""
    ev = np.asarray(ev, float)
    return int(np.searchsorted(np.cumsum(ev) / ev.sum(), q) + 1)


def participation_ratio(ev) -> float:
    ev = np.asarray(ev, float)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


# --------------------------------------------------------------------------------------------
# Nulli
# --------------------------------------------------------------------------------------------
def spostamenti_ammessi(T: int, durata_trial: int, minimo: int = 100, finestra: int = 100):
    """Spostamenti (in bin) ammessi per il circular shift e frazione esclusa.

    Uniformi tra `minimo` e T − `minimo` (2 s = 100 bin), esclusi quelli entro ±`finestra` bin da un
    multiplo m · durata_trial, m ≥ 1."""
    s = np.arange(minimo, T - minimo + 1)
    multipli = np.arange(1, T // durata_trial + 2) * durata_trial
    vietati = (np.abs(s[:, None] - multipli[None, :]) <= finestra).any(1)
    return s[~vietati], float(vietati.mean())


def circular_shift(X, rng, ammessi) -> np.ndarray:
    """Ogni colonna spostata in modo circolare di un valore estratto da `ammessi`, indipendente per colonna."""
    X = np.asarray(X)
    T, N = X.shape
    sh = rng.choice(ammessi, size=N)
    idx = (np.arange(T)[:, None] - sh[None, :]) % T
    return X[idx, np.arange(N)[None, :]]


def shuffle_canali(X, rng) -> np.ndarray:
    """Shuffle di Altan 2021: i bin di ogni canale permutati in modo indipendente."""
    return rng.permuted(np.asarray(X), axis=0)


def spettri(Y, maschera, zscore: bool, rng, ammessi, n_surr: int, nullo: str = "shift"):
    """Spettro dei dati (bin in `maschera`) e di n_surr surrogati.

    Y è la sessione intera già preprocessata (T × N): il nullo sposta (o mescola) tutta la sessione,
    poi prende gli stessi bin dei dati."""
    ev = autovalori(Y[maschera], zscore)
    if nullo == "shift":
        sur = [autovalori(circular_shift(Y, rng, ammessi)[maschera], zscore) for _ in range(n_surr)]
    elif nullo == "shuffle":
        sur = [autovalori(shuffle_canali(Y, rng)[maschera], zscore) for _ in range(n_surr)]
    else:
        raise ValueError(f"nullo sconosciuto: {nullo!r}")
    return ev, np.array(sur)


def parallel_analysis(ev, ev_null, q: float = 95):
    """k_PA: autovalori dei dati sopra il q-esimo percentile dell'autovalore dello stesso rango nei surrogati.

    Restituisce (k_seq, k_tutti, soglie): k_seq conta i primi autovalori consecutivi sopra la soglia
    (ci si ferma al primo che non la supera); k_tutti conta tutti i ranghi sopra la soglia."""
    ev = np.asarray(ev, float)
    soglie = np.percentile(np.asarray(ev_null, float), q, axis=0)
    sopra = ev > soglie
    k_seq = len(ev) if sopra.all() else int(np.argmin(sopra))
    return k_seq, int(sopra.sum()), soglie


# --------------------------------------------------------------------------------------------
# Estrazioni di canali e riassunti
# --------------------------------------------------------------------------------------------
def estrai(n_tot: int, n: int, rng) -> np.ndarray:
    """n colonne distinte su n_tot, in ordine crescente."""
    return np.sort(rng.choice(n_tot, size=n, replace=False))


def riassunto(v) -> tuple[float, float, float]:
    """(mediana, minimo, massimo)."""
    v = np.asarray(v, float)
    return float(np.median(v)), float(v.min()), float(v.max())


# --------------------------------------------------------------------------------------------
# Ribinning e Factor Analysis
# --------------------------------------------------------------------------------------------
def ribinna(spike_times, t0: float, t1: float, bin_s: float):
    """Conteggi in bin da bin_s secondi a partire da t0, dagli istanti degli spike in [t0, t1).

    Restituisce (conteggi n_bin × N, bordi, completo): l'ultimo bin può superare t1 (completo = False);
    tutti gli spike in [t0, t1) sono contati."""
    n = int(np.ceil((t1 - t0) / bin_s - 1e-9))
    bordi = t0 + np.arange(n + 1) * bin_s
    out = np.zeros((n, len(spike_times)), dtype=np.int64)
    for c, st in enumerate(spike_times):
        st = np.asarray(st)
        out[:, c] = np.histogram(st[(st >= t0) & (st < t1)], bins=bordi)[0]
    completo = bordi[1:] <= t1 + 1e-9
    return out, bordi, completo


def maschera_ribinnata(maschera, t0: float, bordi, bin_s: float = BIN_S) -> np.ndarray:
    """Per bin nuovi con `bordi`: vero se il centro del bin cade in un bin da bin_s secondi (da t0) con maschera vera."""
    centri = (np.asarray(bordi)[:-1] + np.asarray(bordi)[1:]) / 2
    k = np.floor((centri - t0) / bin_s + 1e-9).astype(int)
    ok = (k >= 0) & (k < len(maschera))
    out = np.zeros(len(centri), bool)
    out[ok] = np.asarray(maschera, bool)[k[ok]]
    return out


def conteggi_45ms(s: "Sessione"):
    """1c: conteggi a 45 ms ribinnati dagli istanti degli spike; solo bin interi con il centro nei bin dei trial."""
    c, bordi, completo = ribinna(s.spike_times, s.t0, s.t1, 0.045)
    m = completo & maschera_ribinnata(s.maschera, s.t0, bordi)
    return c[m].astype(float), m


def fa_fit(X, K: int):
    from sklearn.decomposition import FactorAnalysis
    return FactorAnalysis(n_components=K, svd_method="lapack", random_state=0).fit(X)


def ledermann(N: int, K: int) -> bool:
    """Limite di Ledermann: con K fattori la FA è identificabile solo se (N − K)² ≥ N + K."""
    return (N - K) ** 2 >= N + K


def _cv_uno(X, K, tr, te):
    return fa_fit(X[tr], K).score(X[te])


def fa_cv(X, griglia, n_blocchi: int = 5, n_jobs: int = 1) -> np.ndarray:
    """Log-likelihood media sui blocchi lasciati fuori, per ogni K della griglia (blocchi contigui)."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import KFold
    folds = list(KFold(n_splits=n_blocchi, shuffle=False).split(X))
    ll = Parallel(n_jobs=n_jobs)(delayed(_cv_uno)(X, K, tr, te) for K in griglia for tr, te in folds)
    return np.array(ll).reshape(len(griglia), n_blocchi).mean(1)


def autovalori_condivisi(f) -> np.ndarray:
    """Autovalori di W Wᵀ (gli stessi, non nulli, di Wᵀ W), in ordine decrescente."""
    W = f.components_.T
    return np.clip(np.linalg.eigvalsh(W.T @ W)[::-1], 0, None)


def dim_condivisa(f, q: float = 0.95) -> int:
    """Dimensioni per la frazione q della varianza condivisa (Williamson 2016, Oby 2019)."""
    return n_per(autovalori_condivisi(f), q)


def quota_popolazione(f) -> float:
    """trace(W Wᵀ) / trace(W Wᵀ + Ψ) (Degenhart 2020)."""
    tr = float((f.components_ ** 2).sum())
    return tr / (tr + float(f.noise_variance_.sum()))


def quota_canali(f) -> np.ndarray:
    """Quota condivisa di ogni canale: ||w_i||² / (||w_i||² + ψ_i)."""
    sh = (f.components_ ** 2).sum(0)
    return sh / (sh + f.noise_variance_)


# --------------------------------------------------------------------------------------------
# Saturazione (R6)
# --------------------------------------------------------------------------------------------
def _aic(rss, n, k):
    return float(n * np.log(max(rss, 1e-300) / n) + 2 * k)


def modelli_saturazione(N, y) -> dict:
    """Minimi quadrati di tre modelli e AIC = n ln(RSS/n) + 2k.

    lineare y = a + b N (k = 2); potenza y = a N^b (k = 2); plateau y = A + B exp(−N/τ) (k = 3).
    Per il plateau si prova una griglia di τ iniziali e si tiene il fit con RSS minimo."""
    from scipy.optimize import curve_fit
    N = np.asarray(N, float)
    y = np.asarray(y, float)
    n = len(y)
    out = {}
    b, a = np.polyfit(N, y, 1)
    rss = float(((y - (a + b * N)) ** 2).sum())
    out["lineare"] = dict(par=(a, b), rss=rss, aic=_aic(rss, n, 2))

    def pot(x, a, b):
        return a * x ** b
    p0 = np.polyfit(np.log(N), np.log(np.clip(y, 1e-9, None)), 1)[::-1]
    p0 = (np.exp(p0[0]), p0[1])
    try:
        par, _ = curve_fit(pot, N, y, p0=p0, maxfev=20000)
    except RuntimeError:
        par = p0
    rss = float(((y - pot(N, *par)) ** 2).sum())
    out["potenza"] = dict(par=tuple(par), rss=rss, aic=_aic(rss, n, 2))

    def plat(x, A, B, tau):
        return A + B * np.exp(-x / tau)
    best = None
    for tau0 in (5, 10, 20, 40, 80, 160, 320, 640, 1280):
        e = np.exp(-N / tau0)
        B0, A0 = np.polyfit(e, y, 1)
        try:
            par, _ = curve_fit(plat, N, y, p0=(A0, B0, tau0), maxfev=20000)
        except RuntimeError:
            continue
        rss = float(((y - plat(N, *par)) ** 2).sum())
        if np.isfinite(rss) and (best is None or rss < best[1]):
            best = (tuple(par), rss)
    out["plateau"] = dict(par=best[0], rss=best[1], aic=_aic(best[1], n, 3))
    aic_p = out["plateau"]["aic"]
    out["satura"] = bool(aic_p <= out["lineare"]["aic"] - 2 and aic_p <= out["potenza"]["aic"] - 2)
    return out


# --------------------------------------------------------------------------------------------
# 1g: segmenti di fase, trial mescolati, Frankenstein, controllo pari/dispari, Truffatore
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Segmento:
    trial: int
    inizio: int                      # indice del primo bin nella sessione
    fine: int                        # indice dopo l'ultimo bin
    fase: str                        # etichetta di fase
    nome: str                        # fase, oppure "Presentation>Fase successiva" / "Presentation>fine"
    chiave: tuple                    # (nome, occorrenza del nome nel trial, da 1)

    @property
    def n(self) -> int:
        return self.fine - self.inizio


def segmenti(fase, trial, maschera) -> list[Segmento]:
    """Segmenti contigui della stessa fase dentro ogni trial (bin in `maschera`), in ordine di tempo.

    Il primo segmento di un trial si scarta se è Release (è la coda del trial precedente)."""
    fase = np.asarray(fase).astype(str)
    trial = np.asarray(trial)
    maschera = np.asarray(maschera, bool)
    out = []
    for t in np.unique(trial[maschera]):
        idx = np.flatnonzero((trial == t) & maschera)
        tagli = np.flatnonzero((np.diff(idx) != 1) | (fase[idx[1:]] != fase[idx[:-1]])) + 1
        corse = np.split(idx, tagli)
        if fase[corse[0][0]] == "Release":
            corse = corse[1:]
        fasi = [fase[c[0]] for c in corse]
        occ = Counter()
        for i, c in enumerate(corse):
            f = fasi[i]
            if f == "Presentation":
                dopo = next((g for g in fasi[i + 1:] if g != "Presentation"), "fine")
                nome = f"Presentation>{dopo}"
            else:
                nome = f
            occ[nome] += 1
            out.append(Segmento(int(t), int(c[0]), int(c[-1]) + 1, f, nome, (nome, occ[nome])))
    return out


def bin_dei_segmenti(segs) -> np.ndarray:
    """Indici di sessione dei bin coperti dai segmenti, nell'ordine dei segmenti."""
    return np.concatenate([np.arange(g.inizio, g.fine) for g in segs])


def matrice_ricampionamento(L_da: int, L_a: int) -> np.ndarray:
    """M (L_a × L_da): interpolazione lineare sul tempo normalizzato (centri dei bin), estremi costanti."""
    u_da = (np.arange(L_da) + 0.5) / L_da
    u_a = (np.arange(L_a) + 0.5) / L_a
    M = np.zeros((L_a, L_da))
    if L_da == 1:
        M[:, 0] = 1
        return M
    pos = np.clip(u_a * L_da - 0.5, 0, L_da - 1)
    i0 = np.minimum(np.floor(pos).astype(int), L_da - 2)
    w = pos - i0
    M[np.arange(L_a), i0] = 1 - w
    M[np.arange(L_a), i0 + 1] += w
    return M


def _indici(segs):
    per_chiave, per_fase = defaultdict(list), defaultdict(list)
    for g in segs:
        per_chiave[g.chiave].append(g)
        per_fase[g.fase].append(g)
    return per_chiave, per_fase


def mescola_trial(Y, segs, rng):
    """'Fasi da trial diversi': per ogni canale e segmento, il segmento con la stessa chiave da un altro trial
    estratto a caso, ricampionato alla stessa durata; se la chiave manca negli altri trial, un segmento della
    stessa fase da un altro trial; se manca anche quello, il segmento del trial stesso.

    Y: sessione intera preprocessata (T × N). Restituisce la matrice sui bin dei segmenti (in ordine) e il
    numero di (canale, segmento) per caso: "chiave", "fase", "stesso"."""
    Y = np.asarray(Y, float)
    N = Y.shape[1]
    per_chiave, per_fase = _indici(segs)
    out = np.empty((sum(g.n for g in segs), N))
    casi = Counter({"chiave": 0, "fase": 0, "stesso": 0})
    pos = 0
    for g in segs:
        cand, tipo = [h for h in per_chiave[g.chiave] if h.trial != g.trial], "chiave"
        if not cand:
            cand, tipo = [h for h in per_fase[g.fase] if h.trial != g.trial], "fase"
        if not cand:
            cand, tipo = [g], "stesso"
        scelta = rng.integers(len(cand), size=N)
        for j in np.unique(scelta):
            h = cand[j]
            col = np.flatnonzero(scelta == j)
            out[pos:pos + g.n, col] = matrice_ricampionamento(h.n, g.n) @ Y[h.inizio:h.fine][:, col]
        casi[tipo] += N
        pos += g.n
    return out, dict(casi)


def frankenstein(Ys: dict, segs: dict, canali: dict, struttura: str, rng):
    """Frankenstein: canali di sessioni diverse rimessi sulla struttura dei trial di `struttura`.

    Ys[s]: sessione s intera preprocessata (T_s × N_s); segs[s]: i suoi segmenti; canali[s]: colonne di Ys[s]
    assegnate a s. Per ogni canale e per ogni segmento di `struttura`, da un trial a caso della sessione
    assegnata si prende il segmento con la stessa chiave, ricampionato alla durata del segmento di
    `struttura`; se la chiave manca, un segmento con la stessa fase; se manca anche quello, la media del
    canale in quella sessione. Alla fine si toglie la media di ogni canale.
    Colonne in uscita: nell'ordine delle sessioni in `canali`, poi delle colonne. Restituisce (matrice, casi)."""
    S = segs[struttura]
    ordine = [(s, c) for s in canali for c in canali[s]]
    out = np.empty((sum(g.n for g in S), len(ordine)))
    casi = Counter({"chiave": 0, "fase": 0, "media": 0})
    idx = {s: _indici(segs[s]) for s in canali}
    medie = {s: np.asarray(Ys[s], float).mean(0) for s in canali}
    pos = 0
    for g in S:
        j0 = 0
        for s, cols in canali.items():
            cols = np.asarray(cols)
            dest = np.arange(j0, j0 + len(cols))
            j0 += len(cols)
            per_chiave, per_fase = idx[s]
            cand, tipo = per_chiave.get(g.chiave, []), "chiave"
            if not cand:
                cand, tipo = per_fase.get(g.fase, []), "fase"
            casi[tipo if cand else "media"] += len(cols)
            if not cand:
                out[pos:pos + g.n, dest] = medie[s][cols][None, :]
                continue
            scelta = rng.integers(len(cand), size=len(cols))
            for j in np.unique(scelta):
                h = cand[j]
                k = np.flatnonzero(scelta == j)
                out[pos:pos + g.n, dest[k]] = matrice_ricampionamento(h.n, g.n) @ Ys[s][h.inizio:h.fine][:, cols[k]]
        pos += g.n
    return out - out.mean(0), dict(casi)


def controllo_pari_dispari(Y, segs, modo: str = "fase") -> np.ndarray:
    """Per ogni canale: cov(media dei trial pari, media dei trial dispari) / varianza del singolo trial.

    modo="fase": ogni segmento ricampionato alla durata mediana della sua chiave, chiavi allineate tra trial
    (una chiave entra se c'è in almeno un trial pari e uno dispari); modo="inizio": i bin dei segmenti di
    ogni trial dall'inizio, tagliati alla lunghezza del trial più corto."""
    Y = np.asarray(Y, float)
    trials = sorted({g.trial for g in segs})
    if modo == "fase":
        per_chiave = defaultdict(list)
        for g in segs:
            per_chiave[g.chiave].append(g)
        lung = {k: max(1, int(round(np.median([g.n for g in v])))) for k, v in per_chiave.items()}
        chiavi = [k for k, v in per_chiave.items()
                  if any(g.trial % 2 == 0 for g in v) and any(g.trial % 2 == 1 for g in v)]
        pari, dispari, singoli = [], [], defaultdict(list)
        for k in chiavi:
            ric = {g.trial: matrice_ricampionamento(g.n, lung[k]) @ Y[g.inizio:g.fine] for g in per_chiave[k]}
            pari.append(np.mean([v for t, v in ric.items() if t % 2 == 0], 0))
            dispari.append(np.mean([v for t, v in ric.items() if t % 2 == 1], 0))
            for t, v in ric.items():
                singoli[t].append(v)
        A, B = np.concatenate(pari), np.concatenate(dispari)
        var1 = np.mean([np.concatenate(v).var(0, ddof=1) for v in singoli.values()], 0)
    elif modo == "inizio":
        per_trial = {t: Y[bin_dei_segmenti([g for g in segs if g.trial == t])] for t in trials}
        L = min(len(v) for v in per_trial.values())
        A = np.mean([v[:L] for t, v in per_trial.items() if t % 2 == 0], 0)
        B = np.mean([v[:L] for t, v in per_trial.items() if t % 2 == 1], 0)
        var1 = np.mean([v[:L].var(0, ddof=1) for v in per_trial.values()], 0)
    else:
        raise ValueError(f"modo sconosciuto: {modo!r}")
    cov = ((A - A.mean(0)) * (B - B.mean(0))).sum(0) / (len(A) - 1)
    return cov / var1


def gruppo_A(var, n_alti: int = 12, n_bassi: int = 54) -> np.ndarray:
    """Truffatore, gruppo A: i canali più variabili più i meno variabili (indici, solo dalla varianza)."""
    o = np.argsort(var)
    return np.sort(np.concatenate([o[len(o) - n_alti:], o[:n_bassi]]))


def gruppo_B(var, n: int = 66) -> np.ndarray:
    """Truffatore, gruppo B: n canali contigui nell'ordine di varianza con il rapporto max/min più piccolo."""
    o = np.argsort(var)
    v = np.asarray(var, float)[o]
    i = int(np.argmin(v[n - 1:] / v[:len(v) - n + 1]))
    return np.sort(o[i:i + n])


def quota_piu_variabili(var, k: int = 12) -> float:
    """Quota della varianza totale nei k canali più variabili."""
    v = np.sort(np.asarray(var, float))[::-1]
    return float(v[:k].sum() / v.sum())


# --------------------------------------------------------------------------------------------
# Procedure complete (usate dagli script e dai test)
# --------------------------------------------------------------------------------------------
MISURE = {
    "var12": lambda ev: 100 * quota_primi(ev, 12),     # % di varianza nei primi 12 PC (R1)
    "n60": lambda ev: n_per(ev, 0.60),                  # componenti per il 60% (1e)
    "n80": lambda ev: n_per(ev, 0.80),                  # componenti per l'80% (R2)
}


def misure_con_nullo(ev, sur, misure=MISURE) -> dict:
    """Per ogni misura: valore sui dati, mediana (e minimo, massimo) sui surrogati, differenza dati − mediana."""
    out = {}
    for nome, f in misure.items():
        d = float(f(ev))
        v = [f(e) for e in sur]
        nn = float(np.median(v))
        out.update({nome: d, f"{nome}_nullo": nn, f"{nome}_diff": d - nn,
                    f"{nome}_nullo_min": float(np.min(v)), f"{nome}_nullo_max": float(np.max(v))})
    return out


def registra(recs, metriche, **keys):
    """Registro: una riga per estrazione (seed = seme) e una di riassunto (seed = None) con mediana, min, max.

    keys: tutte le chiavi di results.log_run tranne seed."""
    from . import results
    results.check_keys(seed=None, **keys)
    for r in recs:
        results.log_run({m: r[m] for m in metriche if m in r}, seed=r["seme"], **keys)
    summ = {}
    for m in metriche:
        if m in recs[0]:
            med, lo, hi = riassunto([r[m] for r in recs])
            summ.update({f"{m}_mediana": med, f"{m}_min": lo, f"{m}_max": hi})
    summ["n_estrazioni"] = len(recs)
    results.log_run(summ, seed=None, **keys)
    return summ


def estrazioni_con_nullo(Y, maschera, n_canali, semi, durata_trial, zscore=False, n_surr=20,
                         misure=MISURE) -> list[dict]:
    """Per ogni seme: n_canali estratti a caso (stesso seme -> stessi canali e stessi spostamenti), misure
    sui dati e mediana su n_surr surrogati a circular shift degli stessi canali.

    Y: sessione intera preprocessata (T × N); n_canali=None = tutti i canali, senza estrazione."""
    ammessi, _ = spostamenti_ammessi(len(Y), durata_trial)
    out = []
    for seme in semi:
        rng = np.random.default_rng(seme)
        col = np.arange(Y.shape[1]) if n_canali is None else estrai(Y.shape[1], n_canali, rng)
        ev, sur = spettri(Y[:, col], maschera, zscore, rng, ammessi, n_surr)
        out.append({"seme": int(seme), "n_canali": len(col), **misure_con_nullo(ev, sur, misure)})
    return out


def r1(Z, zscore=False) -> float:
    return 100 * quota_primi(autovalori(Z, zscore), 12)


def r1_nullo(Y, righe, zscore, rng, ammessi, n_surr) -> float:
    """Mediana di R1 su n_surr surrogati: circular shift di Y (T × N), poi le righe scelte."""
    return float(np.median([r1(circular_shift(Y, rng, ammessi)[righe], zscore) for _ in range(n_surr)]))


@dataclass
class Dati1g:
    """Una sessione per la 1g: Y = sessione intera preprocessata con la pipeline 1a (T × N canali attivi)."""
    Y: np.ndarray
    fase: np.ndarray
    trial: np.ndarray
    attivi: np.ndarray               # indici originali dei canali (per il Frankenstein)
    maschera: np.ndarray = None

    def __post_init__(self):
        if self.maschera is None:
            self.maschera = ~np.isin(np.asarray(self.fase).astype(str), ESCLUSE)
        self.segs = segmenti(self.fase, self.trial, self.maschera)
        self.righe = bin_dei_segmenti(self.segs)
        self.durata = durata_mediana(self.trial)


def frankenstein_1g(sess: dict, seme: int, n_canali: int = 66, n_surr: int = 20, struttura: str = None) -> dict:
    """1g, una estrazione: dati veri, fasi da trial diversi e nullo per ogni sessione, più il Frankenstein.

    sess: {nome: Dati1g}. Il Frankenstein usa n_canali indici distinti tra i canali attivi in tutte le
    sessioni, n_canali / len(sess) per sessione, sulla struttura dei trial di `struttura` (la prima)."""
    nomi = list(sess)
    struttura = struttura or nomi[0]
    rec = {"seme": int(seme)}
    for i, s in enumerate(nomi):
        d = sess[s]
        rng = np.random.default_rng([seme, i])
        col = estrai(d.Y.shape[1], n_canali, rng)
        Yc = d.Y[:, col]
        mix, casi = mescola_trial(Yc, d.segs, rng)
        ammessi, _ = spostamenti_ammessi(len(Yc), d.durata)
        for z, suff in ((False, ""), (True, "_z")):
            dati, mx = r1(Yc[d.righe], z), r1(mix, z)
            nullo = r1_nullo(Yc, d.righe, z, rng, ammessi, n_surr)
            rec.update({f"{s}_dati{suff}": dati, f"{s}_mescolati{suff}": mx, f"{s}_nullo{suff}": nullo,
                        f"{s}_quota{suff}": (mx - nullo) / (dati - nullo)})
        rec.update({f"{s}_casi_{k}": v for k, v in casi.items()})
    rng = np.random.default_rng([seme, 99])
    comuni = sess[nomi[0]].attivi
    for s in nomi[1:]:
        comuni = np.intersect1d(comuni, sess[s].attivi)
    scelti = rng.choice(comuni, size=n_canali, replace=False)
    per = n_canali // len(nomi)
    canali = {s: np.searchsorted(sess[s].attivi, np.sort(scelti[i * per:(i + 1) * per])) for i, s in enumerate(nomi)}
    for s in nomi:
        assert np.all(np.isin(sess[s].attivi[canali[s]], scelti))
    F, casi = frankenstein({s: sess[s].Y for s in nomi}, {s: sess[s].segs for s in nomi}, canali, struttura, rng)
    ammessi, _ = spostamenti_ammessi(len(F), sess[struttura].durata)
    for z, suff in ((False, ""), (True, "_z")):
        rec[f"frank{suff}"] = r1(F, z)
        rec[f"frank_nullo{suff}"] = r1_nullo(F, np.arange(len(F)), z, rng, ammessi, n_surr)
    rec.update({f"frank_casi_{k}": v for k, v in casi.items()})
    return rec


def truffatore(Y, maschera, durata_trial, n_surr: int = 20, n_casuali: int = 200, n: int = 66) -> dict:
    """1g, Truffatore: gruppi scelti solo dalla varianza dei canali (pipeline 1a, bin in maschera).

    Per i gruppi A e B: quota della varianza nei loro 12 canali più variabili, R1 sui dati e sul nullo
    (mediana di n_surr surrogati, seme 0). Su n_casuali estrazioni casuali (semi 0, 1, ...): r² tra quella
    quota e R1 sui dati."""
    Z = Y[maschera]
    var = Z.var(0, ddof=1)
    ammessi, _ = spostamenti_ammessi(len(Y), durata_trial)
    out = {}
    for nome, g in (("A", gruppo_A(var, 12, n - 12)), ("B", gruppo_B(var, n))):
        rng = np.random.default_rng(0)
        out[f"{nome}_quota12"] = 100 * quota_piu_variabili(var[g], 12)
        out[f"{nome}_dati"] = r1(Z[:, g])
        out[f"{nome}_nullo"] = r1_nullo(Y[:, g], maschera, False, rng, ammessi, n_surr)
        out[f"{nome}_rapporto_var"] = float(var[g].max() / var[g].min())
    q, r = [], []
    for seme in range(n_casuali):
        col = estrai(Y.shape[1], n, np.random.default_rng(seme))
        q.append(100 * quota_piu_variabili(var[col], 12))
        r.append(r1(Z[:, col]))
    out["casuali_quota12_mediana"], out["casuali_dati_mediana"] = float(np.median(q)), float(np.median(r))
    out["r2"] = float(np.corrcoef(q, r)[0, 1] ** 2)
    return out


# --------------------------------------------------------------------------------------------
# Step 3: orologio + neuroni (regola R7)
# --------------------------------------------------------------------------------------------
FASI_MOVIMENTO = ("Reach", "Orient", "SnapTo", "Shape", "Grasp", "Carry", "Orient2", "Release")   # io.MOVEMENT_PHASES
PESI = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf)   # peso dell'orologio rispetto al blocco dei latenti in (c)


def punti_fase(phase, step: int = 5) -> np.ndarray:
    """Punti di valutazione della replica (notebook 04, par. 1.2): bin delle 8 fasi di movimento con indice multiplo di 5."""
    b = np.flatnonzero(np.isin(np.asarray(phase).astype(str), FASI_MOVIMENTO))
    return b[b % step == 0]


def blocchi_trial(b, trial, n: int = 5) -> list:
    """I 5 blocchi della replica: GroupKFold sui trial dei punti (3 trial di test per blocco)."""
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=n).split(b, groups=np.asarray(trial)[b]))


def _knn():
    from sklearn.neighbors import KNeighborsClassifier
    return KNeighborsClassifier(n_neighbors=10)


def _bacc(y, p) -> float:
    import warnings
    from sklearn.metrics import balanced_accuracy_score
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(balanced_accuracy_score(y, p) * 100)


def combina(clock, lat, rif, w: float) -> np.ndarray:
    """Ingresso (c): orologio standardizzato × w, latenti standardizzati / √d; medie e deviazioni dai bin `rif`.

    w = inf: solo l'orologio; w = 0: solo i latenti (standardizzati)."""
    clock = np.asarray(clock, float).reshape(-1, 1)
    lat = np.asarray(lat, float)
    c = (clock - clock[rif].mean()) / clock[rif].std()
    L = (lat - lat[rif].mean(0)) / lat[rif].std(0) / np.sqrt(lat.shape[1])
    if np.isinf(w):
        return c
    if w == 0:
        return L
    return np.hstack([w * c, L])


def scegli_peso(clock, lat, phase, trial, b_tr, pesi=PESI, n_interni: int = 4) -> float:
    """Peso dell'orologio per cross-validation interna sui soli punti di training (blocchi di trial).
    A parità di accuratezza vince il peso più alto (più vicino all'orologio da solo)."""
    from sklearn.model_selection import GroupKFold
    phase = np.asarray(phase)
    folds = list(GroupKFold(n_splits=n_interni).split(b_tr, groups=np.asarray(trial)[b_tr]))
    acc = {}
    for w in pesi:
        X = combina(clock, lat, b_tr, w)
        pred = np.empty(len(b_tr), dtype=object)
        for trn, tst in folds:
            pred[tst] = _knn().fit(X[b_tr[trn]], phase[b_tr[trn]]).predict(X[b_tr[tst]])
        acc[w] = _bacc(phase[b_tr], pred)
    best = max(acc.values())
    return max(w for w, a in acc.items() if a >= best - 1e-9)


def latenti_permutati(lat, trial, clock, perm: dict, bin_s: float = BIN_S) -> np.ndarray:
    """Latenti con i trial scambiati: ogni bin del trial i prende il latente del trial perm[i] allo stesso istante
    dall'inizio del trial (l'orologio resta); se quel trial è più corto, il suo ultimo bin."""
    lat = np.asarray(lat)
    trial = np.asarray(trial)
    out = lat.copy()
    inizio = {t: int(np.flatnonzero(trial == t)[0]) for t in np.unique(trial)}
    lung = {t: int((trial == t).sum()) for t in np.unique(trial)}
    for i, j in perm.items():
        idx = np.flatnonzero(trial == i)
        u = np.rint(np.asarray(clock)[idx] / bin_s).astype(int)
        out[idx] = lat[inizio[j] + np.minimum(u, lung[j] - 1)]
    return out


def orologio_neuroni(clock, lat_blocco: dict, phase, trial, n_perm: int = 200, seme: int = 0,
                     pesi_fissi=(1.0, 0.2)) -> dict:
    """Step 3: accuratezza bilanciata (%) con (a) solo l'orologio, (b) i latenti come nella replica, (c) orologio +
    latenti con il peso scelto sui trial di training; nullo di (c) − (a): latenti permutati tra trial interi di
    test (dentro ogni blocco), orologio fermo, n_perm volte; p = (1 + #{nullo ≥ osservato}) / (1 + n_perm).

    lat_blocco[k]: latenti di tutta la sessione dal modello del blocco k (T × d). pesi_fissi: varianti di (c) con
    peso fisso (1 = orologio e blocco dei latenti con la stessa varianza; 0.2 = z-score di tutte le colonne)."""
    phase = np.asarray(phase).astype(str)
    trial = np.asarray(trial)
    b = punti_fase(phase)
    folds = blocchi_trial(b, trial)
    y = phase[b]
    pred = {k: np.empty(len(b), dtype=object) for k in ("a", "b", "c", *[f"c_w{w:g}" for w in pesi_fissi])}
    modelli, scelti = [], []
    for k, (trn, tst) in enumerate(folds):
        lat = lat_blocco[k]
        btr, bte = b[trn], b[tst]
        Xa = np.asarray(clock, float)[:, None]
        pred["a"][tst] = _knn().fit(Xa[btr], phase[btr]).predict(Xa[bte])
        pred["b"][tst] = _knn().fit(lat[btr], phase[btr]).predict(lat[bte])
        w = scegli_peso(clock, lat, phase, trial, btr)
        scelti.append(w)
        fit = {}
        for nome, ww in (("c", w), *[(f"c_w{x:g}", x) for x in pesi_fissi]):
            X = combina(clock, lat, btr, ww)
            fit[nome] = (ww, _knn().fit(X[btr], phase[btr]))
            pred[nome][tst] = fit[nome][1].predict(X[bte])
        modelli.append((btr, bte, fit))
    acc = {k: _bacc(y, p) for k, p in pred.items()}
    rng = np.random.default_rng(seme)
    nulli = {k: [] for k in acc if k.startswith("c")}
    test_trials = [np.unique(trial[b[tst]]) for _, tst in folds]
    for _ in range(n_perm):
        pp = {k: np.empty(len(b), dtype=object) for k in nulli}
        for k, ((trn, tst), (btr, bte, fit)) in enumerate(zip(folds, modelli)):
            tt = test_trials[k]
            latp = latenti_permutati(lat_blocco[k], trial, clock, dict(zip(tt, rng.permutation(tt))))
            for nome, (ww, clf) in fit.items():
                X = combina(clock, latp, btr, ww)            # latp cambia solo i bin dei trial di test
                pp[nome][tst] = clf.predict(X[bte])
        for nome in nulli:
            nulli[nome].append(_bacc(y, pp[nome]))
    out = {"acc_a": acc["a"], "acc_b": acc["b"], "n_punti": len(b), "n_classi": len(np.unique(y)),
           "caso": 100 / len(np.unique(y)), "n_perm": n_perm}
    for nome, v in nulli.items():
        v = np.array(v)
        suff = "" if nome == "c" else nome[1:]
        out.update({f"acc_c{suff}": acc[nome], f"diff_c_a{suff}": acc[nome] - acc["a"],
                    f"nullo_c_mediana{suff}": float(np.median(v)), f"nullo_c_p95{suff}": float(np.percentile(v, 95)),
                    f"nullo_c_max{suff}": float(v.max()),
                    f"p{suff}": float((1 + (v >= acc[nome] - 1e-9).sum()) / (1 + n_perm))})
    out.update({f"peso_blocco{k}": float(w) for k, w in enumerate(scelti)})
    # facoltativo: accuratezza dentro i decili dell'orologio
    dec = np.quantile(np.asarray(clock)[b], np.linspace(0, 1, 11))
    q = np.clip(np.searchsorted(dec, np.asarray(clock)[b], side="right") - 1, 0, 9)
    for i in range(10):
        m = q == i
        out.update({f"decile{i + 1}_{k}": _bacc(y[m], pred[k][m]) for k in ("a", "b", "c")})
    return out


# --------------------------------------------------------------------------------------------
# Step 5a: CCA alla Gallego 2020
# --------------------------------------------------------------------------------------------
def correlazioni_canoniche(A, B) -> np.ndarray:
    """Correlazioni canoniche tra le colonne di A e di B (stesse righe), in ordine decrescente."""
    A = np.asarray(A, float) - np.mean(A, 0)
    B = np.asarray(B, float) - np.mean(B, 0)
    qa, qb = np.linalg.qr(A)[0], np.linalg.qr(B)[0]
    return np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0, 1)


def correlazioni_non_allineate(A, B) -> np.ndarray:
    """|correlazione| tra la colonna i di A e la colonna i di B (il segno delle PC è arbitrario)."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    return np.array([abs(np.corrcoef(A[:, i], B[:, i])[0, 1]) for i in range(A.shape[1])])


def finestre_fase(epochs, trial_di, t0: float, bin_s: float, n_bin: int, n_tot: int, fasi=FASI_MOVIMENTO) -> list:
    """Finestre di n_bin bin (da bin_s secondi, a partire da t0) dall'inizio di ogni fase di movimento.

    epochs: DataFrame con start_time e tag; trial_di(t): trial dell'istante t. Condizione = (fase, dispari/pari)
    come nel par. 8 del notebook 02. Si scartano le finestre che escono dalla sessione."""
    out = []
    for _, e in epochs.iterrows():
        tag = nome_base(e.tag)
        if tag not in fasi:
            continue
        a = int(np.floor((e.start_time - t0) / bin_s + 1e-9))
        if a < 0 or a + n_bin > n_tot:
            continue
        tr = int(trial_di(e.start_time))
        out.append(dict(cond=(tag, "dispari" if tr % 2 == 1 else "pari"), trial=tr, start=a, stop=a + n_bin))
    return out


def blocco_condizioni(L, finestre, scelta: dict) -> np.ndarray:
    """Concatena le finestre scelte: scelta[cond] = lista di indici di ripetizione della condizione; condizioni
    nell'ordine delle chiavi di `scelta`. L: latenti di tutta la sessione (bin × d)."""
    per = defaultdict(list)
    for w in finestre:
        per[w["cond"]].append(w)
    return np.concatenate([L[per[c][i]["start"]:per[c][i]["stop"]] for c in scelta for i in scelta[c]])


def medie_condizioni(L, finestre, scelta: dict) -> np.ndarray:
    """Come blocco_condizioni, ma per ogni condizione la media delle ripetizioni scelte (una finestra per condizione)."""
    per = defaultdict(list)
    for w in finestre:
        per[w["cond"]].append(w)
    return np.concatenate([np.mean([L[per[c][i]["start"]:per[c][i]["stop"]] for i in scelta[c]], 0) for c in scelta])


# --------------------------------------------------------------------------------------------
# Step 5d: GPFA con meno canali (confronto con Yu 2009)
# --------------------------------------------------------------------------------------------
def sequenze_gpfa(X, finestre, colonne=None):
    """Formato di elephant: per ogni finestra (T, radice dei conteggi canali × bin), come nel notebook 02 (par. 10)."""
    X = np.asarray(X)
    colonne = np.arange(X.shape[1]) if colonne is None else np.asarray(colonne)
    return np.array([(w["stop"] - w["start"], np.sqrt(X[w["start"]:w["stop"]][:, colonne].T.astype(float)))
                     for w in finestre], dtype=[("T", int), ("y", "O")])


def gpfa_fit(seqs, d: int, iters: int = 500, tau_init: float = 100.0, bin_ms: float = 20.0):
    """GPFA di elephant (gpfa_core.fit) con seme fisso e messaggi nascosti, come fit_gpfa del notebook 02."""
    import contextlib
    import logging
    import os
    import warnings
    import elephant.utils
    from elephant.gpfa import gpfa_core
    elephant.utils.logger.setLevel(logging.ERROR)
    np.random.seed(0)
    with warnings.catch_warnings(), open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        warnings.simplefilter("ignore")
        params, _ = gpfa_core.fit(seqs, x_dim=d, bin_width=bin_ms, em_max_iters=iters, tau_init=tau_init)
    return params


def gpfa_ll_per_bin(params, seqs) -> float:
    """Log-likelihood media per bin su finestre intere (gpfa_ll_per_bin del notebook 02)."""
    import warnings
    from elephant.gpfa import gpfa_core
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, ll = gpfa_core.exact_inference_with_ll(seqs, params, get_ll=True)
    return float(ll / sum(int(s[0]) for s in seqs))


def scegli_d(ll_test, griglia) -> tuple[int, int]:
    """Regola del notebook 02 (par. 10.2) su ll_test (len(griglia) × blocchi): (d con il voto medio più alto,
    d più piccolo ≤ di quello che il migliore non batte in tutti i blocchi)."""
    ll_test = np.asarray(ll_test, float)
    i_best = int(np.argmax(ll_test.mean(1)))
    batte = (ll_test[i_best][None, :] > ll_test).sum(1)
    d_gp = min(d for d, b in zip(griglia, batte) if d <= griglia[i_best] and b < ll_test.shape[1])
    return int(griglia[i_best]), int(d_gp)

"""Canali contro sottospazio: stabilità della forma delle risposte tra i giorni (docs/canali_sottospazio/regole.md).

- Profilo di un blocco: conteggi smussati (σ = 2,5 bin) e z-scorati con il modello, finestre da 1 s all'inizio di ogni
  fase, media sui trial del blocco, fasi concatenate (punti × canali).
- Segnale: una direzione di norma 1 nello spazio dei canali z-scorati (canale = asse, FA = base di L Lᵀ, caso = basi
  casuali). Somiglianza di una coppia di blocchi = r di Pearson tra i due profili del segnale; r̄ = media sui segnali.
- Tetto C = media di r̄ sulle coppie della stessa sessione; Ŝ = r̄ / C; D = media di Ŝ sulle coppie di giorni diversi.
- Bootstrap sui giorni: coppie di giorni diversi pesate m_a · m_b, coppie della stessa sessione pesate m_a.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

SIGMA_BINS = 2.5            # gaussiana σ = 50 ms
WIN = 50                    # finestra da 1 s
K, K_SENS = 15, 5
N_DRAWS = 1000
SEED = 20261106
EPS = 1e-12


# ============================================================================================
# Profili
# ============================================================================================
def zsmooth(counts, mu, sd):
    """Conteggi smussati nel tempo (dentro il trial) e z-scorati con media e sd del modello."""
    x = gaussian_filter1d(np.asarray(counts, np.float64), SIGMA_BINS, axis=0, mode="nearest")
    return (x - mu) / sd


def block_profile(trials, mu, sd, phases):
    """trials: lista di (conteggi bin × canali, finestre [(fase, inizio, fine)]). Per ogni fase la prima finestra del
    trial con quella fase; media sui trial che ce l'hanno. Restituisce (50 · n_fasi) × canali."""
    Z = [zsmooth(X, mu, sd) for X, _ in trials]
    out = []
    for ph in phases:
        segs = []
        for z, (_, wins) in zip(Z, trials):
            w = [(a, b) for tag, a, b in wins if tag == ph]
            if w:
                a, b = w[0]
                assert b - a == WIN
                segs.append(z[a:b])
        if not segs:
            raise ValueError(f"fase {ph} assente in tutti i trial del blocco")
        out.append(np.mean(segs, 0))
    return np.concatenate(out)


def standardize_cols(P):
    """Colonne centrate e di norma 1 (NaN dove il profilo è costante): r di Pearson = somma dei prodotti."""
    P = np.asarray(P, np.float64)
    Pc = P - P.mean(0)
    n = np.linalg.norm(Pc, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > EPS, Pc / np.where(n > EPS, n, 1.0), np.nan)


def pair_r(Za, Zb):
    """r di Pearson colonna per colonna tra profili già standardizzati (NaN se una colonna è costante)."""
    return np.sum(Za * Zb, axis=0)


def rbar_family(profiles, W, pairs):
    """r̄ per coppia per la famiglia di direzioni W (canali × k): media sulle k direzioni (NaN esclusi) e numero di
    direzioni escluse."""
    Zs = [standardize_cols(P @ W) for P in profiles]
    rb, nn = np.empty(len(pairs)), np.empty(len(pairs), int)
    for i, (a, b) in enumerate(pairs):
        r = pair_r(Zs[a], Zs[b])
        rb[i], nn[i] = np.nanmean(r), int(np.isnan(r).sum())
    return rb, nn


def rbar_draws(profiles, bases, pairs, chunk=100):
    """r̄ per coppia e per base casuale. bases: n × canali × k. Restituisce coppie × n."""
    n, p, k = bases.shape
    out = np.empty((len(pairs), n))
    for s in range(0, n, chunk):
        Wc = np.concatenate(list(bases[s:s + chunk]), axis=1)                 # canali × (c · k)
        Zs = [standardize_cols(P @ Wc) for P in profiles]
        c = Wc.shape[1] // k
        for i, (a, b) in enumerate(pairs):
            out[i, s:s + c] = np.nanmean(pair_r(Zs[a], Zs[b]).reshape(c, k), axis=1)
    return out


def uniform_bases(p, k, n, rng):
    """n basi ortonormali casuali uniformi (QR di matrici gaussiane): n × p × k."""
    Q, R = np.linalg.qr(rng.normal(size=(n, p, k)))
    return Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]


# ============================================================================================
# Indice di stabilità e bootstrap sui giorni
# ============================================================================================
def stability_D(rbar, da, db, same_session, diff_day, m=None):
    """C (tetto: coppie della stessa sessione, peso m_a) e D (coppie di giorni diversi, peso m_a · m_b, di r̄ / C).
    rbar può essere coppie × estrazioni. NaN se mancano coppie con peso."""
    rbar = np.asarray(rbar, float)
    m = np.ones(max(da.max(), db.max()) + 1) if m is None else np.asarray(m, float)
    ws = np.where(same_session, m[da], 0.0)
    wd = np.where(diff_day, m[da] * m[db], 0.0)
    if ws.sum() == 0 or wd.sum() == 0:
        nan = np.full(rbar.shape[1:], np.nan) if rbar.ndim > 1 else np.nan
        return nan, nan
    w_s = ws.reshape(-1, *[1] * (rbar.ndim - 1))
    w_d = wd.reshape(-1, *[1] * (rbar.ndim - 1))
    C = (w_s * rbar).sum(0) / ws.sum()
    D = (w_d * rbar).sum(0) / wd.sum() / C
    return D, C


def bootstrap_diff(rx, ry, da, db, same_session, diff_day, n_days, n_boot=2000, seed=0):
    """D_x − D_y e IC 95% con bootstrap sui giorni (C e D ricalcolati a ogni ricampionamento).
    Restituisce stima, lo, hi, ricampionamenti validi, scartati."""
    est = stability_D(rx, da, db, same_session, diff_day)[0] - stability_D(ry, da, db, same_session, diff_day)[0]
    rng = np.random.default_rng(seed)
    boot, bad = [], 0
    for _ in range(n_boot):
        m = np.bincount(rng.integers(0, n_days, n_days), minlength=n_days).astype(float)
        dx = stability_D(rx, da, db, same_session, diff_day, m)[0]
        dy = stability_D(ry, da, db, same_session, diff_day, m)[0]
        if np.isfinite(dx) and np.isfinite(dy):
            boot.append(dx - dy)
        else:
            bad += 1
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(est), float(lo), float(hi), len(boot), bad


def perm_p_above(x, null):
    """p a una coda: (1 + #{null ≥ x}) / (1 + n)."""
    null = np.asarray(null, float)
    return float((1 + np.sum(null >= x - 1e-12)) / (1 + len(null)))


# ============================================================================================
# CCA validata sulle fasi (parte C)
# ============================================================================================
def _whiten(X, eps=1e-10):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = s > eps * s[0]
    return Vt[keep].T / s[keep]


def cca_fit(Xa, Xb):
    """Pesi canonici (A, B) e medie per i dati di stima Xa, Xb (punti × dimensioni)."""
    ma, mb = Xa.mean(0), Xb.mean(0)
    Ta, Tb = _whiten(Xa - ma), _whiten(Xb - mb)
    U, s, Vt = np.linalg.svd(((Xa - ma) @ Ta).T @ ((Xb - mb) @ Tb))
    k = min(Ta.shape[1], Tb.shape[1])
    return Ta @ U[:, :k], Tb @ Vt.T[:, :k], ma, mb, s[:k]


def cca_test_r(Pa, Pb, train, test):
    """Media delle correlazioni canoniche sui punti di test, con la CCA stimata sui punti di stima."""
    A, B, ma, mb, _ = cca_fit(Pa[train], Pb[train])
    Za = standardize_cols((Pa[test] - ma) @ A)
    Zb = standardize_cols((Pb[test] - mb) @ B)
    return float(np.nanmean(pair_r(Za, Zb)))


def phase_split(n_phases, win=WIN):
    """Indici dei punti delle fasi in posizione pari e dispari dell'elenco."""
    idx = np.arange(n_phases * win).reshape(n_phases, win)
    return idx[0::2].ravel(), idx[1::2].ravel()


# ============================================================================================
# Parte B: pendenza con bootstrap sui giorni
# ============================================================================================
def ols_slope(x, y, w=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    den = np.sum(w * (x - xm) ** 2)
    return np.nan if den <= 0 else float(np.sum(w * (x - xm) * (y - ym)) / den)


def slope_boot_days(x, y, day, n_boot=2000, seed=0):
    """Pendenza di y su x e IC 95% ricampionando i giorni (ogni sessione pesata con la molteplicità del suo giorno)."""
    day = np.asarray(day)
    days, di = np.unique(day, return_inverse=True)
    est = ols_slope(x, y)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        m = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)).astype(float)
        s = ols_slope(x, y, m[di])
        if np.isfinite(s):
            boot.append(s)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(est), float(lo), float(hi), len(boot)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj

"""Tensor Maximum Entropy (TME), Elsayed & Cunningham 2017, Nat Neurosci 20: 1310-1318.

Porting in Python del codice MATLAB ufficiale (github.com/gamaleldin/TME, letto il 5/11/2026):
- util/extractFeatures.m      -> marginali(): tensore delle medie M.TNC (sottrazioni successive delle medie
                                 lungo tempo, neuroni, condizioni) e le tre covarianze marginali (somme, non medie);
- genTME/fitMaxEntropy.m      -> adatta(): autovalori delle marginali riscalati (preScale), autovalori con
                                 log < -10 considerati nulli (moltiplicatore infinito), punto di partenza
                                 log(somma dei ranghi degli altri modi) - log(autovalore);
- genTME/logObjectiveMaxEntropyTensor.m -> _obiettivo_log(): stessa funzione obiettivo (errori quadratici sui
                                 logaritmi degli autovalori, divisi per la norma dei log-autovalori) e stesso gradiente;
                                 l'ottimizzatore è L-BFGS-B di scipy invece di minimize.m di Rasmussen;
- genTME/objectiveMaxEntropyTensor.m    -> costo_originale() (in MATLAB: avviso se > 1e-5);
- genTME/sampleTME.m          -> campiona(): varianze 1 / (somma di Kronecker dei moltiplicatori), rotazione con gli
                                 autovettori di ogni modo, più il tensore delle medie.

Il tensore è T × N × C (tempo × neuroni × condizioni). Si usa il tipo 'surrogate-TNC' di demo.m: le tre
covarianze marginali e il tensore delle medie M.TNC. Per costruzione il TME conserva la covarianza tra neuroni,
quindi anche lo spettro PCA: non serve a testare la dimensionalità lineare.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

SOGLIA_LOG = -10.0          # come threshold in fitMaxEntropy.m


def marginali(X):
    """extractFeatures.m: (covarianze marginali [Σ_T, Σ_N, Σ_C], tensore delle medie M.TNC).

    Le medie si tolgono una dopo l'altra: per ogni t la media su (n, c), poi per ogni n la media su (t, c),
    poi per ogni c la media su (t, n). Le covarianze sono somme: Σ_T = Σ_{n,c} x_{·nc} x_{·nc}ᵀ, ecc."""
    X = np.asarray(X, float)
    X0 = X - X.mean(axis=(1, 2), keepdims=True)
    X0 = X0 - X0.mean(axis=(0, 2), keepdims=True)
    X0 = X0 - X0.mean(axis=(0, 1), keepdims=True)
    M = X - X0
    sig = [np.einsum("tnc,snc->ts", X0, X0), np.einsum("tnc,tmc->nm", X0, X0), np.einsum("tnc,tnd->cd", X0, X0)]
    return sig, M


def _somma_kron(L):
    """Tensore L_T[i] + L_N[j] + L_C[k] (diagKronSum.m, nella forma di un tensore T × N × C)."""
    return L[0][:, None, None] + L[1][None, :, None] + L[2][None, None, :]


def _altri(x):
    return tuple(a for a in range(3) if a != x)


def _espandi(v, x):
    shape = [1, 1, 1]
    shape[x] = len(v)
    return v.reshape(shape)


def _obiettivo_log(logL, logS, dims):
    """logObjectiveMaxEntropyTensor.m: valore e gradiente rispetto a logL."""
    norma = float(sum((s ** 2).sum() for s in logS))
    pezzi = np.split(logL, np.cumsum(dims)[:-1])
    L = [np.exp(p) for p in pezzi]
    A = 1.0 / _somma_kron(L)
    B = A * A
    f = 0.0
    W = 0.0
    for x in range(3):
        m = A.sum(axis=_altri(x))
        E = logS[x] - np.log(m)
        f += float((E ** 2).sum())
        W = W + _espandi(E / m, x)
    BW = B * W
    grad = np.concatenate([2.0 * L[y] * BW.sum(axis=_altri(y)) for y in range(3)])
    return f / norma, grad / norma


@dataclass
class MaxEnt:
    autovettori: list          # Q_T, Q_N, Q_C (colonne in ordine di autovalore decrescente)
    autovalori: list           # autovalori delle marginali, decrescenti
    lagrangiani: list          # moltiplicatori (np.inf per gli autovalori nulli), nella scala originale
    media: np.ndarray          # M.TNC
    obiettivo_log: float       # valore finale della funzione obiettivo trasformata (0 all'ottimo)
    iterazioni: int
    convergenza: bool


def adatta(sig, media, maxiter: int = 10000) -> MaxEnt:
    """fitMaxEntropy.m: moltiplicatori di Lagrange della distribuzione di massima entropia."""
    tracce = np.array([np.trace(S) for S in sig])
    if np.ptp(tracce) > 1e-8 * np.abs(tracce).max():
        raise ValueError(f"le covarianze marginali devono avere la stessa traccia: {tracce}")
    Q, ev = [], []
    for S in sig:
        e, V = np.linalg.eigh((S + S.T) / 2)
        o = np.argsort(e)[::-1]
        Q.append(V[:, o])
        ev.append(np.clip(e[o], 0, None))
    dims = [len(e) for e in ev]
    pre = ev[0].sum() / np.mean(dims)                                   # preScale
    logS, opt = [], []
    for e in ev:
        with np.errstate(divide="ignore"):
            le = np.log(e / pre)
        le = le[le > SOGLIA_LOG]                                       # autovalori ordinati: si tengono i primi
        logS.append(le)
        opt.append(len(le))
    x0 = np.concatenate([np.log(sum(opt[y] for y in _altri(x))) - logS[x] for x in range(3)])
    res = minimize(_obiettivo_log, x0, args=(logS, opt), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxfun=4 * maxiter, ftol=1e-16, gtol=1e-12, maxcor=20))
    pezzi = np.split(np.exp(res.x), np.cumsum(opt)[:-1])
    lagr = [np.concatenate([p, np.full(d - o, np.inf)]) / pre for p, d, o in zip(pezzi, dims, opt)]
    return MaxEnt(autovettori=Q, autovalori=ev, lagrangiani=lagr, media=np.asarray(media, float),
                  obiettivo_log=float(res.fun), iterazioni=int(res.nit), convergenza=bool(res.success))


def varianze(me: MaxEnt) -> np.ndarray:
    """Varianze delle coordinate nella base degli autovettori: 1 / (L_T[i] + L_N[j] + L_C[k]); 0 se infinito."""
    return 1.0 / _somma_kron(me.lagrangiani)


def covarianze_attese(me: MaxEnt) -> list:
    """Covarianze marginali attese della distribuzione adattata (calcolo esatto, senza campionare)."""
    D = varianze(me)
    return [(Q * D.sum(axis=_altri(x))) @ Q.T for x, Q in enumerate(me.autovettori)]


def costo_originale(me: MaxEnt) -> float:
    """objectiveMaxEntropyTensor.m: errori quadratici sugli autovalori / norma degli autovalori."""
    D = varianze(me)
    norma = float(sum((e ** 2).sum() for e in me.autovalori))
    return float(sum(((me.autovalori[x] - D.sum(axis=_altri(x))) ** 2).sum() for x in range(3)) / norma)


def campiona(me: MaxEnt, rng) -> np.ndarray:
    """sampleTME.m: un tensore surrogato T × N × C."""
    D = varianze(me)
    Z = rng.standard_normal(D.shape) * np.sqrt(D)
    QT, QN, QC = me.autovettori
    X = np.einsum("ti,ijk->tjk", QT, Z)
    X = np.einsum("nj,tjk->tnk", QN, X)
    X = np.einsum("ck,tnk->tnc", QC, X)
    return X + me.media


def errore_relativo(A, B) -> float:
    """||A − B||_F / ||B||_F."""
    return float(np.linalg.norm(np.asarray(A) - np.asarray(B)) / np.linalg.norm(np.asarray(B)))


def marginali_centrate(Y, M) -> list:
    """Covarianze marginali (somme) di Y − M, con M fisso: è la quantità vincolata dal TME (E[...] = Σ dei dati).
    Ricalcolare le medie su ogni surrogato (marginali(Y)) toglierebbe anche una parte del rumore e darebbe
    covarianze un po' più piccole."""
    Y0 = np.asarray(Y, float) - M
    return [np.einsum("tnc,snc->ts", Y0, Y0), np.einsum("tnc,tmc->nm", Y0, Y0), np.einsum("tnc,tnd->cd", Y0, Y0)]


def validazione(me: MaxEnt, sig, surrogati=()) -> dict:
    """Errori relativi (Frobenius) rispetto alle marginali dei dati, modo per modo (T, N, C):
    - atteso: covarianze attese della distribuzione adattata (regola P3: deve stare sotto il 5%);
    - media: media delle marginali dei surrogati, centrati sul tensore delle medie dei dati (M.TNC);
    - singolo: mediana sui surrogati dell'errore del singolo surrogato (stesso centro)."""
    out = {}
    for x, (a, s) in enumerate(zip(covarianze_attese(me), sig)):
        out[f"atteso_{'TNC'[x]}"] = errore_relativo(a, s)
    if len(surrogati):
        marg = [marginali_centrate(Y, me.media) for Y in surrogati]
        for x in range(3):
            media = np.mean([m[x] for m in marg], axis=0)
            out[f"media_{'TNC'[x]}"] = errore_relativo(media, sig[x])
            out[f"singolo_{'TNC'[x]}"] = float(np.median([errore_relativo(m[x], sig[x]) for m in marg]))
    return out

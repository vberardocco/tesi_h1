"""
clock_gpfa_online.py — Clock + GPFA online per FALCON H1.

Cosa contiene
-------------
1. GPFA online (causale). Con i parametri GPFA gia' fittati (C, d, R, gamma, eps) la media
   a posteriori E[x_t | y_{t-W+1..t}] e' lineare nei dati della finestra:
       x_hat_t = sum_{k=0}^{W-1} F_k (y_{t-k} - d)
   I filtri F_k si calcolano una volta sola: niente refit, costo per bin = W prodotti
   matrice-vettore. Nei primi W-1 bin di un segmento continuo si usano i filtri esatti
   per finestre piu' corte (nessun padding fittizio).
2. Clock: tempo dall'inizio del trial, espanso su basi gaussiane (RBF), come feature del decoder.
3. Decoder ridge su [latenti con lag | clock] e confronto di tre varianti:
     "clock"       controllo: quanto R^2 arriva dal solo timing del task
     "gpfa"        GPFA online da sola
     "clock+gpfa"  entrambe
4. StreamingClockGPFA: stessa matematica bin per bin, per un wrapper FALCON/EvalAI.

Convenzione del kernel (Yu et al. 2009, elephant), tempo in bin:
    K_i(t1, t2) = (1 - eps_i) * exp(-gamma_i * (t1 - t2)^2 / 2) + eps_i * delta(t1, t2)
    gamma_i = (bin_size / tau_i)^2
Y deve avere lo stesso preprocessing usato per fittare la GPFA (stesso bin, stessa
trasformazione, es. radice dei conteggi se l'hai usata).
"""
from collections import deque

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VARIANTS = ("clock", "gpfa", "clock+gpfa")


# ----------------------------------------------------------------------------- parametri

def gamma_from_tau(tau_ms, bin_ms):
    return (float(bin_ms) / np.asarray(tau_ms, float)) ** 2


def tau_from_gamma(gamma, bin_ms):
    return float(bin_ms) / np.sqrt(np.asarray(gamma, float))


def params_from_elephant(gpfa):
    """Parametri da un elephant.gpfa.GPFA gia' fittato (dict params_estimated)."""
    p = gpfa.params_estimated
    return {"C": p["C"], "d": p["d"], "R": p["R"], "gamma": p["gamma"], "eps": p["eps"]}


def _unpack(params):
    C = np.asarray(params["C"], float)
    d = np.asarray(params["d"], float).ravel()
    R = np.asarray(params["R"], float)
    R = np.diag(R).copy() if R.ndim == 2 else R.ravel()
    gamma = np.asarray(params["gamma"], float).ravel()
    eps = np.asarray(params.get("eps", np.full(gamma.shape, 1e-3)), float).ravel()
    y_dim, x_dim = C.shape
    if d.shape != (y_dim,) or R.shape != (y_dim,):
        raise ValueError("d e R devono avere y_dim elementi")
    if gamma.shape != (x_dim,) or eps.shape != (x_dim,):
        raise ValueError("gamma ed eps devono avere x_dim elementi")
    return C, d, R, gamma, eps


def recenter(params, Y_calib):
    """Ricentratura dei canali su una nuova sessione: d <- media dei bin di calibrazione."""
    out = dict(params)
    out["d"] = np.asarray(Y_calib, float).mean(axis=0)
    return out


def default_window(params, n_tau=3.0, max_bins=100):
    """Finestra causale = n_tau volte la costante di tempo piu' lunga, in bin."""
    _, _, _, gamma, _ = _unpack(params)
    tau_bins = 1.0 / np.sqrt(gamma.min())
    return int(min(max(np.ceil(n_tau * tau_bins), 1), max_bins))


# ------------------------------------------------------------------------ GPFA inferenza

def _prior_cov(gamma, eps, L):
    """Covarianza a priori GP su L bin, impilamento time-major (indice = t * x_dim + i)."""
    x_dim = gamma.size
    t = np.arange(L)
    dt2 = (t[:, None] - t[None, :]) ** 2
    K = np.zeros((L * x_dim, L * x_dim))
    for i in range(x_dim):
        K[i::x_dim, i::x_dim] = (1 - eps[i]) * np.exp(-0.5 * gamma[i] * dt2) + eps[i] * np.eye(L)
    return K


def causal_gpfa_filters(params, window):
    """
    Filtri causali esatti. Ritorna una lista: filters[L-1] ha shape (L, x_dim, y_dim) e
    filters[L-1][k] e' il peso del bin t-k (k = 0 bin corrente), per L = 1..window.

    Posterior: (K^-1 + Lam)^-1 = (I + K Lam)^-1 K, con Lam = I_L (x) C^T R^-1 C.
    Si evita di invertire K (mal condizionata per tau lunghe).
    """
    C, _, R, gamma, eps = _unpack(params)
    y_dim, x_dim = C.shape
    CtRinv = C.T / R                     # (x, y)
    CtRinvC = CtRinv @ C                 # (x, x)
    filters = []
    for L in range(1, int(window) + 1):
        K = _prior_cov(gamma, eps, L)
        M = np.eye(L * x_dim) + K @ np.kron(np.eye(L), CtRinvC)
        G = np.linalg.solve(M, K[:, -x_dim:]).T      # righe dell'ultimo bin della posterior cov
        F = np.empty((L, x_dim, y_dim))
        for tau in range(L):                          # tau = 0 e' il bin piu' vecchio
            F[L - 1 - tau] = G[:, tau * x_dim:(tau + 1) * x_dim] @ CtRinv
        filters.append(F)
    return filters


def gpfa_online(Y, params, window=None, filters=None, segment_starts=None):
    """
    Latenti causali (T, x_dim). x_hat_t usa solo Y[max(s, t-W+1) : t+1], con s inizio del
    segmento continuo. Di default Y e' un unico segmento; passa segment_starts se ci sono buchi.
    """
    C, d, _, _, _ = _unpack(params)
    if filters is None:
        filters = causal_gpfa_filters(params, window or default_window(params))
    W = len(filters)
    Yc = np.asarray(Y, float) - d
    T = Yc.shape[0]
    X = np.zeros((T, C.shape[1]))

    idx = np.arange(T)
    starts = np.zeros(T, bool)
    starts[0] = True
    if segment_starts is not None:
        starts[np.asarray(segment_starts, int)] = True
    seg_start = np.maximum.accumulate(np.where(starts, idx, 0))
    hist = np.minimum(idx - seg_start + 1, W)

    full = np.where(hist == W)[0]
    FW = filters[W - 1]
    for k in range(W):
        X[full] += Yc[full - k] @ FW[k].T
    for t in np.where(hist < W)[0]:
        F = filters[hist[t] - 1]
        for k in range(hist[t]):
            X[t] += F[k] @ Yc[t - k]
    return X


def gpfa_smooth(Y, params):
    """Media a posteriori offline E[x_t | y_1..T] su un segmento (per confronto)."""
    C, d, R, gamma, eps = _unpack(params)
    T, x_dim = len(Y), C.shape[1]
    CtRinv = C.T / R
    K = _prior_cov(gamma, eps, T)
    M = np.eye(T * x_dim) + K @ np.kron(np.eye(T), CtRinv @ C)
    b = ((np.asarray(Y, float) - d) @ CtRinv.T).ravel()
    return np.linalg.solve(M, K @ b).reshape(T, x_dim)


def orthonormalize(X, C):
    """Latenti ortonormalizzati (Yu et al. 2009): C = U S V^T, x_orth = S V^T x."""
    _, s, Vt = np.linalg.svd(np.asarray(C, float), full_matrices=False)
    return X @ (np.diag(s) @ Vt).T


# ---------------------------------------------------------------------------------- clock

def time_in_trial(trial_starts, T):
    """Bin trascorsi dall'inizio del trial corrente (0 al primo bin). Indici o maschera bool."""
    ts = np.asarray(trial_starts)
    if ts.dtype == bool:
        mask = ts.copy()
    else:
        mask = np.zeros(T, bool)
        mask[ts.astype(int)] = True
    mask[0] = True
    idx = np.arange(T)
    return idx - np.maximum.accumulate(np.where(mask, idx, 0))


def clock_features(t_bins, t_max, n_basis=10):
    """RBF gaussiane sul tempo nel trial; oltre t_max il tempo satura. t_max va fissato sul train."""
    t = np.minimum(np.asarray(t_bins, float), float(t_max))
    centers = np.linspace(0.0, float(t_max), n_basis)
    width = centers[1] - centers[0] if n_basis > 1 else float(t_max)
    return np.exp(-0.5 * ((t[:, None] - centers[None, :]) / width) ** 2)


# -------------------------------------------------------------------------------- decoder

def add_lags(X, n_lags):
    """[x_t, x_{t-1}, ..., x_{t-n_lags}], causale, zeri prima dell'inizio."""
    X = np.asarray(X, float)
    T, n = X.shape
    out = np.zeros((T, n * (n_lags + 1)))
    for j in range(n_lags + 1):
        out[j:, j * n:(j + 1) * n] = X[:T - j]
    return out


def design_matrix(variant, latents=None, clock=None, n_lags=4):
    parts = []
    if "gpfa" in variant:
        parts.append(add_lags(latents, n_lags))
    if "clock" in variant:
        parts.append(np.asarray(clock, float))
    return np.hstack(parts)


def fit_decoder(variant, latents, clock, kin, n_lags=4, alpha=1.0, mask=None):
    Xd = design_matrix(variant, latents, clock, n_lags)
    m = slice(None) if mask is None else np.asarray(mask, bool)
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(Xd[m], np.asarray(kin, float)[m])
    return model


def evaluate(model, variant, latents, clock, kin, n_lags=4, mask=None,
             multioutput="uniform_average"):
    pred = model.predict(design_matrix(variant, latents, clock, n_lags))
    m = slice(None) if mask is None else np.asarray(mask, bool)
    return r2_score(np.asarray(kin, float)[m], pred[m], multioutput=multioutput), pred


def compare_variants(train, test, n_lags=4, alpha=1.0, variants=VARIANTS,
                     multioutput="uniform_average"):
    """train/test: dict con 'latents', 'clock', 'kin' e opzionale 'mask'. Ritorna {variante: R^2}."""
    out = {}
    for v in variants:
        model = fit_decoder(v, train.get("latents"), train.get("clock"), train["kin"],
                            n_lags, alpha, train.get("mask"))
        out[v], _ = evaluate(model, v, test.get("latents"), test.get("clock"), test["kin"],
                             n_lags, test.get("mask"), multioutput)
    return out


# ------------------------------------------------------------------------------ streaming

class StreamingClockGPFA:
    """
    Decoder causale bin per bin, identico a gpfa_online + clock_features + ridge in batch.
    In un wrapper FALCON: reset() a inizio sessione, step(y) per ogni bin, new_trial()
    quando il valutatore segnala la fine di un trial (il bin successivo e' t = 0).
    """

    def __init__(self, params, model, variant="clock+gpfa", filters=None, window=None,
                 n_lags=4, t_max=None, n_basis=10):
        C, d, _, _, _ = _unpack(params)
        self.d, self.x_dim = d, C.shape[1]
        self.variant, self.n_lags = variant, n_lags
        self.t_max, self.n_basis = t_max, n_basis
        if "clock" in variant and t_max is None:
            raise ValueError("serve t_max (lo stesso usato in training)")
        if "gpfa" in variant and filters is None:
            filters = causal_gpfa_filters(params, window or default_window(params))
        self.filters = filters
        scaler, ridge = model.named_steps["standardscaler"], model.named_steps["ridge"]
        self._mu, self._sd = scaler.mean_, scaler.scale_
        self._w, self._b = ridge.coef_, ridge.intercept_
        self.reset()

    def reset(self):
        W = len(self.filters) if self.filters is not None else 1
        self._y = deque(maxlen=W)
        self._x = deque(maxlen=self.n_lags + 1)
        self._t = 0

    def new_trial(self):
        self._t = 0

    def step(self, y):
        feats = []
        if "gpfa" in self.variant:
            self._y.appendleft(np.asarray(y, float) - self.d)
            F = self.filters[len(self._y) - 1]
            x = np.einsum("kxy,ky->x", F, np.asarray(self._y))
            self._x.appendleft(x)
            feats += [self._x[j] if j < len(self._x) else np.zeros(self.x_dim)
                      for j in range(self.n_lags + 1)]
        if "clock" in self.variant:
            feats.append(clock_features([self._t], self.t_max, self.n_basis)[0])
        self._t += 1
        f = (np.concatenate(feats) - self._mu) / self._sd
        return f @ self._w.T + self._b

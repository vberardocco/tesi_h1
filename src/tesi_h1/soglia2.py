"""Fase 2 dell'esperimento soglia (5/11): robustezza di Parallel Analysis, dimensione intrinseca, nullo TME.

Regole R8-R10 e precisazioni P1-P8 in docs/soglia/regole_decisione.md (commit 1aa7c5d). Riusa soglia.py
(caricamento con i bin di FALCON, smoothing, Parallel Analysis con circular shift) e porta qui, identiche, le
funzioni del notebook 03 (gemelli a fasi casuali, varianza residua, vantaggio di Isomap sulla PCA).
Test: tests/test_soglia_fase2.py.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial.distance import pdist, squareform

from . import soglia

SIGMI = (20, 50, 100)                     # R8: griglia di σ (ms)
K_NN = 10                                 # notebook 03: vicini di Isomap
K_PCA = 25                                # notebook 03: PCA prima di Isomap
D_MAX = 15                                # notebook 03: coordinate tenute
STEP = 5                                  # notebook 03: un bin ogni 5 (100 ms)
GRIGLIA_N = (500, 1000, 2000, 5000)       # R9: punti per estrazione (più "tutti i punti")
N_ESTRAZIONI = 10                         # R9: estrazioni per n (semi 0-9)
STIMATORI = ("TwoNN", "MLE10", "MLE20", "CorrInt", "DANCo")


# --------------------------------------------------------------------------------------------
# R8: pipeline con σ variabile
# --------------------------------------------------------------------------------------------
def pipeline_02_sigma(counts, sigma_ms: float) -> np.ndarray:
    """Notebook 02 con σ variabile: conteggi, gaussiana, in Hz (lo z-score, se c'è, si applica dopo)."""
    return soglia.liscia(counts, sigma_ms) / soglia.BIN_S


def pipeline_gallego_sigma(counts, sigma_ms: float) -> np.ndarray:
    """Gallego 2018 con σ variabile: radice quadrata dei conteggi, poi gaussiana; senza z-score."""
    return soglia.liscia(np.sqrt(np.asarray(counts, float)), sigma_ms)


def griglia_r8():
    """Le 9 combinazioni di R8: (nome, pipeline, σ, z-score, solo bin dei trial)."""
    out = []
    for sigma in SIGMI:
        for z in (True, False):
            out.append((f"02_s{sigma}_{'z' if z else 'noz'}", "02", sigma, z, False))
    for sigma in SIGMI:
        out.append((f"gallego_s{sigma}", "gallego", sigma, False, True))
    return out


def k_pa(Y, maschera, zscore: bool, ammessi, n_surr: int = 200, seme: int = 0) -> int:
    """k_PA (primi autovalori consecutivi sopra il 95° percentile) con il circular shift, come nello Step 2."""
    rng = np.random.default_rng(seme)
    ev, sur = soglia.spettri(Y, maschera, zscore, rng, ammessi, n_surr, "shift")
    return soglia.parallel_analysis(ev, sur)[0]


# --------------------------------------------------------------------------------------------
# Notebook 03: gemelli, varianza residua, vantaggio di Isomap
# --------------------------------------------------------------------------------------------
def fasi_casuali(Xt, seme: int) -> np.ndarray:
    """Gemello lineare e gaussiano (phase_randomize del notebook 03): stesse ampiezze di Fourier, fasi casuali uguali
    per tutte le colonne. Conserva la covarianza tra colonne e l'autocorrelazione di ogni colonna."""
    rng_ = np.random.default_rng(seme)
    Xt = np.asarray(Xt, float)
    F = np.fft.rfft(Xt - Xt.mean(0), axis=0)
    fasi = np.exp(2j * np.pi * rng_.uniform(size=F.shape[0]))
    fasi[0] = 1
    if len(Xt) % 2 == 0:
        fasi[-1] = 1
    return np.fft.irfft(F * fasi[:, None], n=len(Xt), axis=0) + Xt.mean(0)


def varianza_residua(d_target, Y) -> float:
    """1 − r² tra le distanze da conservare (formato di pdist) e quelle nella mappa Y (notebook 03)."""
    return 1 - np.corrcoef(d_target, pdist(Y))[0, 1] ** 2


def _sopra(M):
    return M[np.triu_indices(len(M), k=1)]


def curve_rv(Xp, k: int = K_NN, d_max: int = D_MAX):
    """rv_curves del notebook 03: varianza residua di Isomap (distanze geodesiche) e della PCA (distanze in linea
    d'aria) per d = 1..d_max."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import Isomap
    Xp = np.asarray(Xp, float)
    D = squareform(pdist(Xp))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # grafo con più pezzi: Isomap li collega (come nel 03)
        iso = Isomap(n_neighbors=k, n_components=d_max, metric="precomputed").fit(D)
    Yp = PCA(d_max, svd_solver="full").fit_transform(Xp)
    g, e = _sopra(iso.dist_matrix_), pdist(Xp)
    r_iso = np.array([varianza_residua(g, iso.embedding_[:, :d]) for d in range(1, d_max + 1)])
    r_pca = np.array([varianza_residua(e, Yp[:, :d]) for d in range(1, d_max + 1)])
    return r_iso, r_pca


def vantaggio_isomap(Xp, d: int = 3, k: int = K_NN) -> float:
    """Vantaggio di Isomap sulla PCA a d dimensioni, in punti percentuali: 100 · (rv_PCA − rv_Isomap)."""
    r_iso, r_pca = curve_rv(Xp, k=k, d_max=max(d, 1))
    return float(100 * (r_pca[d - 1] - r_iso[d - 1]))


def pca25(X, k: int = K_PCA) -> np.ndarray:
    """Punti ridotti a k dimensioni con la PCA stimata sugli stessi punti (statistica di R10 sulle medie)."""
    from sklearn.decomposition import PCA
    return PCA(n_components=k).fit_transform(np.asarray(X, float))


# --------------------------------------------------------------------------------------------
# R10: tensore delle medie per condizione (Step 4b)
# --------------------------------------------------------------------------------------------
def tensore_condizioni(Z, finestre, fasi=soglia.FASI_MOVIMENTO):
    """Tensore T × N × C delle medie per condizione dello Step 4b: condizioni = (fase, trial dispari/pari), nell'ordine
    fase per fase, prima i dispari; Z = dati smussati e z-scorati di tutta la sessione; finestre = io.phase_windows.
    Restituisce (tensore, ripetizioni per condizione). La PSTH 800 × N dello Step 4b è il tensore impilato per condizione."""
    conds = [(ph, v) for ph in fasi for v in ("dispari", "pari")]
    reps = {c: np.stack([Z[w["start"]:w["stop"]] for w in finestre
                         if (w["tag"], "dispari" if w["trial"] % 2 == 1 else "pari") == c]) for c in conds}
    X = np.stack([reps[c].mean(0) for c in conds], axis=2)           # T × N × C
    return X, np.array([len(reps[c]) for c in conds])


def impila(X) -> np.ndarray:
    """Da T × N × C a (C·T) × N, condizione per condizione (lo stesso ordine della PSTH dello Step 4b)."""
    X = np.asarray(X)
    return np.concatenate([X[:, :, c] for c in range(X.shape[2])], axis=0)


def p_permutazione(stat, nullo) -> float:
    """p = (1 + #{nullo ≥ stat}) / (1 + numero di surrogati)."""
    nullo = np.asarray(nullo, float)
    return float((1 + (nullo >= stat).sum()) / (1 + len(nullo)))


# --------------------------------------------------------------------------------------------
# R9: stimatori di dimensione intrinseca
# --------------------------------------------------------------------------------------------
def stima_id(X, nome: str) -> float:
    """Una stima di dimensione intrinseca con scikit-dimension 0.5.0 (precisazione P6)."""
    import skdim
    X = np.asarray(X, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if nome == "TwoNN":
            return float(skdim.id.TwoNN(discard_fraction=0.1).fit(X).dimension_)
        if nome in ("MLE10", "MLE20"):
            return float(skdim.id.MLE().fit(X, n_neighbors=int(nome[3:]), comb="mean").dimension_)
        if nome == "CorrInt":
            return float(skdim.id.CorrInt(k1=10, k2=20).fit(X).dimension_)
        if nome == "DANCo":
            return float(skdim.id.DANCo(k=10, random_state=0).fit(X).dimension_)
    raise ValueError(f"stimatore sconosciuto: {nome!r}")


def valori_n(n_tot: int, griglia=GRIGLIA_N) -> list:
    """Valori di n possibili per un ingresso con n_tot punti: quelli della griglia sotto n_tot, più n_tot."""
    return [n for n in griglia if n < n_tot] + [n_tot]


def estrazione(n_tot: int, n: int, seme: int) -> np.ndarray:
    """Indici di n punti su n_tot (tutti se n = n_tot), in ordine crescente; seme = numero dell'estrazione."""
    if n >= n_tot:
        return np.arange(n_tot)
    return np.sort(np.random.default_rng(seme).choice(n_tot, size=n, replace=False))


def stabilita(per_n: dict, n_min: int, soglia_rel: float = 0.20) -> dict:
    """Criterio di R9 con la precisazione P2. per_n: {n: array delle stime delle estrazioni}; l'ultimo n (tutti i
    punti) ha una stima sola. Stabile se |med(tutti) − med(n_min)| / med(n_min) < 20% e IQR < 20% della mediana a
    ogni n con più estrazioni tra n_min e il penultimo."""
    ns = sorted(per_n)
    tutti = ns[-1]
    med = {n: float(np.median(per_n[n])) for n in ns}
    cambio = abs(med[tutti] - med[n_min]) / abs(med[n_min])
    iqr = {n: float(np.subtract(*np.percentile(per_n[n], [75, 25]))) / abs(med[n]) for n in ns
           if n >= n_min and len(per_n[n]) > 1}
    return {"cambio": cambio, "iqr_max": max(iqr.values()) if iqr else np.nan,
            "stabile": bool(cambio < soglia_rel and all(v < soglia_rel for v in iqr.values()))}


def distinguibile(dato: float, gemelli) -> bool:
    """Il valore dei dati (tutti i punti) cade fuori da [min, max] dei gemelli (tutti i punti)."""
    g = np.asarray(gemelli, float)
    return bool(dato < g.min() or dato > g.max())


def previsione_altan(stab_a: bool, dist_a: bool, stab_b: bool, stab_c: bool) -> bool:
    """Previsione di Altan per uno stimatore e una sessione: (a) instabile e non distinguibile, (b) e (c) stabili."""
    return (not stab_a) and (not dist_a) and stab_b and stab_c


def stime_job(percorso, n: int, seme: int, stimatori) -> list:
    """Un lavoro di R9 per i processi paralleli: carica l'ingresso salvato in `percorso` (.npy), estrae n punti con
    il seme dell'estrazione e applica gli stimatori. Restituisce [(stimatore, stima, secondi)]."""
    import time
    X = np.load(percorso, mmap_mode="r")
    Xs = np.asarray(X[estrazione(len(X), n, seme)], float)
    out = []
    for nome in stimatori:
        t = time.time()
        out.append((nome, stima_id(Xs, nome), time.time() - t))
    return out


# --------------------------------------------------------------------------------------------
# R9, controllo a posteriori: finestra di Theiler (Theiler 1986; notebook 03, par. 5.3)
# --------------------------------------------------------------------------------------------
FINESTRE_MS = (0, 100, 200, 500)          # 0 = come R9
STIMATORI_THEILER = ("TwoNN", "MLE10", "MLE20", "CorrInt")


def stime_theiler(X, gruppo, tempo, finestre_bin, k_max: int = 20, blocco: int = 1000) -> dict:
    """TwoNN, MLE di Levina-Bickel (k = 10, 20) e correlation dimension (k1 = 10, k2 = 20) con la finestra di
    Theiler: tra i vicini di un punto non si contano i punti dello stesso gruppo (trial, o condizione per le medie)
    a distanza nel tempo ≤ w bin. Stesse formule di skdim 0.5.0 (con w = 0 i valori coincidono con stima_id).
    Distanze calcolate a blocchi di righe, per stare nella memoria. Restituisce {(w, stimatore): stima}."""
    import skdim
    from sklearn.metrics import pairwise_distances
    X = np.asarray(X, float)
    g, t = np.asarray(gruppo), np.asarray(tempo)
    n = len(X)
    knn = {w: np.empty((n, k_max)) for w in finestre_bin}

    def blocchi():
        for i0 in range(0, n, blocco):
            r = np.arange(i0, min(i0 + blocco, n))
            D = pairwise_distances(X[r], X)
            for w in finestre_bin:
                Dw = D.copy()
                if w > 0:
                    Dw[(g[r, None] == g[None, :]) & (np.abs(t[r, None] - t[None, :]) <= w)] = np.inf
                Dw[np.arange(len(r)), r] = np.inf                   # il punto stesso
                yield w, r, Dw

    for w, r, Dw in blocchi():
        knn[w][r] = np.sort(np.partition(Dw, k_max - 1, axis=1)[:, :k_max], axis=1)
    raggi = {w: (np.median(knn[w][:, 9]), np.median(knn[w][:, 19])) for w in finestre_bin}
    conte = {w: np.zeros(2) for w in finestre_bin}
    for w, r, Dw in blocchi():
        conte[w] += [(Dw < raggi[w][0]).sum(), (Dw < raggi[w][1]).sum()]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for w in finestre_bin:
            K = knn[w]
            out[(w, "TwoNN")] = float(skdim.id.TwoNN(discard_fraction=0.1, dist=True).fit(K[:, :2]).dimension_)
            for k in (10, 20):
                Rs = K[:, :k]
                out[(w, f"MLE{k}")] = float(np.mean((k - 1) / np.log(Rs[:, -1:] / Rs).sum(1)))
            r1, r2 = raggi[w]
            s1, s2 = conte[w]
            out[(w, "CorrInt")] = float((np.log(s2 / n ** 2) - np.log(s1 / n ** 2)) / np.log(r2 / r1))
    return out


def stime_job_theiler(percorso, percorso_meta, n: int, seme: int, finestre_bin) -> list:
    """Un lavoro del controllo con la finestra di Theiler: stessa estrazione di R9 (estrazione(n_tot, n, seme)).
    percorso_meta: .npy 2 × n_tot con gruppo e tempo (in bin) di ogni punto. Restituisce [(w, stimatore, stima, s)]."""
    import time
    X = np.load(percorso, mmap_mode="r")
    gt = np.load(percorso_meta)
    idx = estrazione(len(X), n, seme)
    t0 = time.time()
    st = stime_theiler(np.asarray(X[idx], float), gt[0, idx], gt[1, idx], finestre_bin)
    sec = time.time() - t0
    return [(w, s, v, sec) for (w, s), v in st.items()]


# --------------------------------------------------------------------------------------------
# R9, controlli a posteriori (passi 2-3): generatore con dimensione intrinseca nota
# Regole in docs/soglia/regole_r9_controlli.md (commit 067e8f5).
# --------------------------------------------------------------------------------------------
GEN_T = 5507                              # bin dell'ingresso (a) di S1
GEN_N = 160                               # canali
GEN_UNITA = 64                            # unità della mappa tanh
GEN_SIGMA_MS = 50                         # preprocessing (a): gaussiana 50 ms = 2,5 bin
QUOTE_CONTROLLO = (0.167, 0.45, 0.58)     # quota FA di H1 (S1, slide 5), 0,45, massimo raggiungibile (0,65 non lo è)
GRIGLIA_FA = (5, 10, 15, 20, 30)          # slide 5 (soglia_step8.GRIGLIA_SMUSSATI)


def latenti_sfera(T: int, d: int, sigma_bin: float, rng) -> np.ndarray:
    """d + 1 segnali gaussiani smussati nel tempo (σ in bin), normalizzati punto per punto: T punti su S^d."""
    from scipy.ndimage import gaussian_filter1d
    Z = gaussian_filter1d(rng.standard_normal((T, d + 1)), sigma_bin, axis=0, mode="wrap")
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def mappa_tanh(Z, rng, n_unita: int = GEN_UNITA, n_canali: int = GEN_N) -> np.ndarray:
    """S = tanh(Z W + b) A, poi z-score per canale. W ~ N(0, 1)·0,7·√(d+1), b ~ U(−0,5; 0,5), A ~ N(0, 1)."""
    m = Z.shape[1]
    W = rng.standard_normal((m, n_unita)) * 0.7 * np.sqrt(m)
    b = rng.uniform(-0.5, 0.5, n_unita)
    S = np.tanh(Z @ W + b) @ rng.standard_normal((n_unita, n_canali))
    return (S - S.mean(0)) / S.std(0)


def zscore_canali(X) -> np.ndarray:
    """z-score per colonna; le colonne a varianza nulla sono tolte."""
    X = np.asarray(X, float)
    sd = X.std(0)
    X = X[:, sd > 0]
    return (X - X.mean(0)) / sd[sd > 0]


def genera_controllo(freq_hz, g: float, seme: int, d: int = 6, sigma_lat: float = 5, T: int = GEN_T) -> dict:
    """Generatore del controllo positivo. Restituisce conteggi, tassi attesi (conteggi per bin) e S.
    λ = freq · exp(g S − g²/2) · 0,02 s: la media di exp(g S − g²/2) è 1 se S è gaussiano standard."""
    rng = np.random.default_rng(seme)
    S = mappa_tanh(latenti_sfera(T, d, sigma_lat, rng), rng, n_canali=len(freq_hz))
    lam = np.asarray(freq_hz, float) * np.exp(g * S - g ** 2 / 2) * soglia.BIN_S
    return dict(conteggi=rng.poisson(lam).astype(float), tassi=lam, S=S)


def preprocessa_a(X) -> np.ndarray:
    """Preprocessing dell'ingresso (a): gaussiana σ = 50 ms (2,5 bin), z-score per canale."""
    return zscore_canali(soglia.liscia(X, GEN_SIGMA_MS))


def quota_fa_slide5(conteggi, n_jobs: int = 1) -> float:
    """Quota condivisa per canale come nella slide 5: σ = 50 ms, z-score, K per cross-validation, mediana."""
    Z = preprocessa_a(conteggi)
    cv = soglia.fa_cv(Z, list(GRIGLIA_FA), n_jobs=n_jobs)
    f = soglia.fa_fit(Z, GRIGLIA_FA[int(np.argmax(cv))])
    return float(np.median(soglia.quota_canali(f)))


def quota_vera(gen) -> float:
    """Mediana per canale di var(tasso atteso smussato) / var(conteggi smussati)."""
    num = soglia.liscia(gen["tassi"], GEN_SIGMA_MS).var(0)
    den = soglia.liscia(gen["conteggi"], GEN_SIGMA_MS).var(0)
    ok = den > 0
    return float(np.median(num[ok] / den[ok]))


def calibra_g(freq_hz, quota: float, sigma_lat: float, seme: int = 0, lo: float = 0.0, hi: float = 3.0,
              tol: float = 0.005, max_iter: int = 14, n_jobs: int = 1) -> tuple:
    """Bisezione su g perché quota_fa_slide5 sia `quota` (la quota cresce con g). Restituisce (g, quota misurata,
    storia [(g, quota)])."""
    storia = []
    g = (lo + hi) / 2
    for _ in range(max_iter):
        g = (lo + hi) / 2
        q = quota_fa_slide5(genera_controllo(freq_hz, g, seme, sigma_lat=sigma_lat)["conteggi"], n_jobs=n_jobs)
        storia.append((g, q))
        if abs(q - quota) < tol:
            break
        lo, hi = (g, hi) if q < quota else (lo, g)
    g, q = min(storia, key=lambda t: abs(t[1] - quota))
    return g, q, storia


def dirada(X, m: int, sfasamento: int) -> np.ndarray:
    """Un bin ogni m, a partire da `sfasamento` (0..m−1), sull'ordine delle righe."""
    return np.asarray(X)[sfasamento::m]


def stime_diradamento(X, m: int, stimatori=("TwoNN", "MLE10")) -> dict:
    """{stimatore: array delle stime per sfasamento 0..m−1} con un bin ogni m."""
    out = {s: [] for s in stimatori}
    for o in range(m):
        Xo = dirada(X, m, o)
        for s in stimatori:
            out[s].append(stima_id(Xo, s))
    return {s: np.array(v) for s, v in out.items()}


def lettura_diradamento(M10: float, M20: float, d: float, rapporto: float = 1.25, banda: float = 1.5) -> dict:
    """Letture delle regole: stabile se max/min ≤ 1,25; intorno a d se M10 e M20 in [d − 1,5; d + 1,5]."""
    stabile = max(M10, M20) / min(M10, M20) <= rapporto
    intorno = all(d - banda <= v <= d + banda for v in (M10, M20))
    return dict(stabile=bool(stabile), intorno=bool(intorno))

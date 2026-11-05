"""Test di src/tesi_h1/tme.py e src/tesi_h1/soglia2.py (fase 2 dell'esperimento soglia, regole R8-R10).

Dati sintetici con il risultato atteso scritto accanto. Uso:
NUMBA_THREADING_LAYER=workqueue PYTHONPATH=~/tesi_h1_git/src pytest tests/test_soglia_fase2.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import approx_fprime

sys.path.insert(0, str(Path(__file__).parent))
from tesi_h1 import soglia, soglia2, tme                                   # noqa: E402


def liscio(rng, shape, s=3.0):
    return gaussian_filter1d(rng.standard_normal(shape), s, axis=0)


# --------------------------------------------------------------------------------------------
# R8
# --------------------------------------------------------------------------------------------
def test_T13_pipeline_sigma50_uguale_step2():
    """Con σ = 50 ms le pipeline di R8 coincidono al bit con quelle dello Step 2; la griglia ha 9 combinazioni."""
    rng = np.random.default_rng(0)
    C = rng.poisson(0.2, size=(3000, 40))
    assert np.array_equal(soglia2.pipeline_02_sigma(C, 50), soglia.pipeline_02(C))
    assert np.array_equal(soglia2.pipeline_gallego_sigma(C, 50), soglia.pipeline_gallego(C))
    g = soglia2.griglia_r8()
    assert len(g) == 9 and len({x[0] for x in g}) == 9


def test_T14_k_pa_latenti_e_rumore():
    """5 latenti lisci + rumore: k_PA = 5 con ogni σ; rumore indipendente smussato: k_PA = 0."""
    rng = np.random.default_rng(1)
    T, N = 8000, 60
    L = liscio(rng, (T, 5), 10)
    L /= L.std(0)
    X = L @ rng.standard_normal((5, N)) * 0.6 + rng.standard_normal((T, N))
    ammessi, _ = soglia.spostamenti_ammessi(T, 780)
    m = np.ones(T, bool)
    for sigma in soglia2.SIGMI:
        assert soglia2.k_pa(soglia.liscia(X, sigma), m, True, ammessi, n_surr=60) == 5
    R = rng.standard_normal((T, N))
    assert soglia2.k_pa(soglia.liscia(R, 50), m, True, ammessi, n_surr=60) == 0


# --------------------------------------------------------------------------------------------
# Gemelli e Isomap (notebook 03)
# --------------------------------------------------------------------------------------------
def test_T15_gemello_conserva_covarianza():
    """Il gemello a fasi casuali ha la stessa media e la stessa covarianza (errore < 1e-8) ma valori diversi."""
    rng = np.random.default_rng(2)
    X = liscio(rng, (4001, 12)) @ rng.standard_normal((12, 12)) + 3
    G = soglia2.fasi_casuali(X, 0)
    assert np.allclose(G.mean(0), X.mean(0))
    assert tme.errore_relativo(np.cov(G.T), np.cov(X.T)) < 1e-8
    assert np.abs(G - X).mean() > 0.1 * X.std()


def test_T16_isomap_rotolo_e_nuvola():
    """Foglio arrotolato: Isomap batte la PCA a d = 2 di oltre 10 punti. Nuvola gaussiana a 25 dimensioni con
    spettro decrescente: a d = 3 Isomap non batte la PCA (vantaggio < 0)."""
    from sklearn.datasets import make_swiss_roll
    X, _ = make_swiss_roll(n_samples=800, noise=0.3, random_state=0)
    assert soglia2.vantaggio_isomap(X, d=2) > 10
    rng = np.random.default_rng(3)
    G = rng.standard_normal((800, 25)) * (1 / np.arange(1, 26) ** 0.5)
    assert soglia2.vantaggio_isomap(G, d=3) < 0


def test_T17_tensore_condizioni_e_impila():
    """Il tensore delle medie per condizione ha l'ordine dello Step 4b (fase per fase, prima i trial dispari)."""
    Z = np.arange(40 * 3, dtype=float).reshape(40, 3)
    fin = [dict(tag="Reach", trial=1, start=0, stop=5), dict(tag="Reach", trial=3, start=10, stop=15),
           dict(tag="Reach", trial=2, start=20, stop=25), dict(tag="Grasp", trial=1, start=30, stop=35),
           dict(tag="Grasp", trial=2, start=35, stop=40)]
    X, rip = soglia2.tensore_condizioni(Z, fin, fasi=("Reach", "Grasp"))
    assert X.shape == (5, 3, 4) and list(rip) == [2, 1, 1, 1]
    assert np.allclose(X[:, :, 0], (Z[0:5] + Z[10:15]) / 2) and np.allclose(X[:, :, 3], Z[35:40])
    P = soglia2.impila(X)
    assert P.shape == (20, 3) and np.allclose(P[5:10], Z[20:25])


# --------------------------------------------------------------------------------------------
# TME
# --------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tensore():
    rng = np.random.default_rng(4)
    T, N, C = 20, 15, 6
    lat = liscio(rng, (T, 3, C), 2)
    X = np.einsum("tkc,nk->tnc", lat, rng.standard_normal((N, 3))) + 0.3 * rng.standard_normal((T, N, C))
    return X + rng.standard_normal(N)[None, :, None]


def test_T18_tme_gradiente(tensore):
    """Il gradiente della funzione obiettivo coincide con le differenze finite."""
    sig, _ = tme.marginali(tensore)
    ev = [np.sort(np.linalg.eigvalsh(S))[::-1] for S in sig]
    pre = ev[0].sum() / np.mean([len(e) for e in ev])
    logS = [np.log(e / pre) for e in ev]
    dims = [len(x) for x in logS]
    x0 = np.random.default_rng(5).standard_normal(sum(dims))
    num = approx_fprime(x0, lambda z: tme._obiettivo_log(z, logS, dims)[0], 1e-7)
    an = tme._obiettivo_log(x0, logS, dims)[1]
    assert np.abs(num - an).max() < 1e-5 * max(1, np.abs(an).max())


def test_T19_tme_vincoli_e_campioni(tensore):
    """La distribuzione adattata riproduce le tre marginali (errore < 1e-6); la media di 3000 surrogati riproduce
    le marginali entro il 3% e il tensore delle medie entro il 3%; il singolo surrogato no (rumore di campionamento)."""
    sig, M = tme.marginali(tensore)
    me = tme.adatta(sig, M)
    assert me.convergenza and tme.costo_originale(me) < 1e-5
    assert all(tme.errore_relativo(a, s) < 1e-6 for a, s in zip(tme.covarianze_attese(me), sig))
    rng = np.random.default_rng(6)
    sur = [tme.campiona(me, rng) for _ in range(3000)]
    v = tme.validazione(me, sig, sur)
    assert max(v[f"media_{m}"] for m in "TNC") < 0.03
    assert min(v[f"singolo_{m}"] for m in "TNC") > 0.05
    assert tme.errore_relativo(np.mean(sur, 0), M) < 0.03


def test_T20_tme_rango_ridotto():
    """Marginale del tempo di rango ridotto (T = 30 > N · C = 12): gli autovalori nulli hanno moltiplicatore infinito
    e la distribuzione riproduce comunque le marginali (errore < 1e-4)."""
    rng = np.random.default_rng(7)
    X = liscio(rng, (30, 4, 3), 2)
    sig, M = tme.marginali(X)
    me = tme.adatta(sig, M)
    assert np.isinf(me.lagrangiani[0]).sum() >= 30 - 12
    assert all(tme.errore_relativo(a, s) < 1e-4 for a, s in zip(tme.covarianze_attese(me), sig))
    assert np.isfinite(tme.campiona(me, rng)).all()


def test_T21_tme_conserva_spettro_pca(tensore):
    """Il TME conserva la covarianza tra neuroni: lo spettro PCA atteso dei surrogati è quello dei dati."""
    sig, M = tme.marginali(tensore)
    me = tme.adatta(sig, M)
    a = np.linalg.eigvalsh(tme.covarianze_attese(me)[1])
    d = np.linalg.eigvalsh(sig[1])
    assert np.allclose(a, d, rtol=1e-6, atol=1e-8 * d.max())


# --------------------------------------------------------------------------------------------
# R9
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("nome", ["TwoNN", "MLE10", "MLE20", "CorrInt", "DANCo"])
def test_T22_stimatori_su_5_dimensioni(nome):
    """Gaussiana a 5 dimensioni immersa linearmente in 25 (2000 punti, senza rumore): stima tra 4 e 6,5."""
    rng = np.random.default_rng(8)
    X = rng.standard_normal((2000, 5)) @ rng.standard_normal((5, 25))
    assert 4 <= soglia2.stima_id(X, nome) <= 6.5


def test_T23_mle_dipende_da_k():
    """MLE con k = 10 e k = 20 dà numeri diversi (skdim prende k da fit(n_neighbors=k), non dal costruttore)."""
    rng = np.random.default_rng(9)
    X = liscio(rng, (1500, 30), 2)
    assert soglia2.stima_id(X, "MLE10") != soglia2.stima_id(X, "MLE20")


def test_T24_criteri_r9():
    """Estrazioni, valori di n e criteri di stabilità, distinguibilità e previsione di Altan su esempi fatti a mano."""
    assert soglia2.valori_n(5495) == [500, 1000, 2000, 5000, 5495]
    assert soglia2.valori_n(800) == [500, 800]
    i = soglia2.estrazione(5495, 500, 3)
    assert len(np.unique(i)) == 500 and np.array_equal(i, soglia2.estrazione(5495, 500, 3))
    assert np.array_equal(soglia2.estrazione(800, 800, 0), np.arange(800))
    piatto = {1000: np.full(10, 10.0) + np.linspace(-0.5, 0.5, 10), 2000: np.full(10, 10.5), 5495: np.array([11.0])}
    assert soglia2.stabilita(piatto, 1000)["stabile"]
    sale = {1000: np.full(10, 10.0), 2000: np.full(10, 12.0), 5495: np.array([14.0])}
    assert not soglia2.stabilita(sale, 1000)["stabile"]
    largo = {1000: np.linspace(5, 15, 10), 5495: np.array([10.0])}
    assert not soglia2.stabilita(largo, 1000)["stabile"]
    assert soglia2.distinguibile(20, [10, 12, 13]) and not soglia2.distinguibile(11, [10, 12, 13])
    assert soglia2.previsione_altan(False, False, True, True)
    assert not soglia2.previsione_altan(False, True, True, True)
    assert soglia2.p_permutazione(5.0, [1, 2, 5, 6]) == 3 / 5


def test_T25_stime_job(tmp_path):
    """Il lavoro dei processi paralleli usa la stessa estrazione di estrazione() e gli stessi stimatori di stima_id()."""
    rng = np.random.default_rng(10)
    X = rng.standard_normal((900, 4)) @ rng.standard_normal((4, 20))
    np.save(tmp_path / "x.npy", X)
    out = soglia2.stime_job(tmp_path / "x.npy", 500, 2, ("TwoNN", "MLE10"))
    assert [o[0] for o in out] == ["TwoNN", "MLE10"]
    assert out[0][1] == soglia2.stima_id(X[soglia2.estrazione(900, 500, 2)], "TwoNN")


# --------------------------------------------------------------------------------------------
# R9, controllo a posteriori con la finestra di Theiler
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("D", [30, 10])
def test_T26_theiler_zero_uguale_a_skdim(D):
    """Con la finestra 0 le stime coincidono con skdim (stima_id), anche calcolando le distanze a blocchi."""
    rng = np.random.default_rng(11)
    X = rng.standard_normal((700, 6)) @ rng.standard_normal((6, D)) + 0.2 * rng.standard_normal((700, D))
    th = soglia2.stime_theiler(X, np.zeros(700), np.arange(700), (0,), blocco=256)
    for s in soglia2.STIMATORI_THEILER:
        assert th[(0, s)] == pytest.approx(soglia2.stima_id(X, s), rel=1e-6)


def test_T27_theiler_toglie_la_catena_del_tempo():
    """40 trial × 100 bin di rumore liscio a 8 dimensioni: senza finestra MLE con k = 10 vede una curva (< 4); con
    una finestra di 10 bin (oltre la scala dello smoothing) sale di più di 5."""
    rng = np.random.default_rng(12)
    Z = gaussian_filter1d(rng.standard_normal((4000, 8)), 5, axis=0) @ rng.standard_normal((8, 30))
    g, t = np.repeat(np.arange(40), 100), np.tile(np.arange(100), 40)
    th = soglia2.stime_theiler(Z, g, t, (0, 10))
    assert th[(0, "MLE10")] < 4 and th[(10, "MLE10")] - th[(0, "MLE10")] > 5


def test_T28_theiler_job(tmp_path):
    """Il lavoro dei processi paralleli usa l'estrazione di R9 e restituisce una stima per finestra e stimatore."""
    rng = np.random.default_rng(13)
    X = rng.standard_normal((900, 20))
    np.save(tmp_path / "x.npy", X)
    np.save(tmp_path / "m.npy", np.stack([np.repeat(np.arange(9), 100), np.tile(np.arange(100), 9)]))
    out = soglia2.stime_job_theiler(tmp_path / "x.npy", tmp_path / "m.npy", 500, 3, (0, 5))
    assert len(out) == 2 * len(soglia2.STIMATORI_THEILER)
    v0 = {s: v for w, s, v, _ in out if w == 0}
    assert v0["MLE10"] == pytest.approx(soglia2.stima_id(X[soglia2.estrazione(900, 500, 3)], "MLE10"), rel=1e-6)

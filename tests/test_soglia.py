"""Test di src/tesi_h1/soglia.py su dati sintetici (docs/soglia/prompt.md, Step 1 e 2).

T1-T4, T9-T12 (Step 1) e T5-T6 (Step 2) con i risultati attesi scritti nel prompt; i test "extra" controllano
i pezzi su esempi fatti a mano. Uso: PYTHONPATH=~/tesi_h1_git/src pytest tests/test_soglia.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parent))
import sintetici_soglia as ss                                          # noqa: E402
from tesi_h1 import soglia                                             # noqa: E402

DURATA = 780                                                           # "durata del trial" dei dati senza trial (15,6 s)


def dati_fattoriali(seme, N=90, T=6000, K=5, quota=0.30):
    """K latenti lisci (gaussiana di 5 bin, varianza 1) + rumore privato bianco; quota condivisa di popolazione
    trace(W Wᵀ) / trace(W Wᵀ + Ψ) = quota."""
    rng = np.random.default_rng(seme)
    L = gaussian_filter1d(rng.normal(size=(T, K)), 5, axis=0)
    L = (L - L.mean(0)) / L.std(0)
    W = rng.normal(size=(N, K))
    psi = rng.uniform(0.5, 1.5, N)
    W *= np.sqrt(quota / (1 - quota) * psi.sum() / (W ** 2).sum())
    return L @ W.T + rng.normal(size=(T, N)) * np.sqrt(psi)


def poisson_indipendenti(seme, N=160, T=12000):
    rng = np.random.default_rng(seme)
    return rng.poisson(rng.uniform(1, 30, N)[None, :] * soglia.BIN_S, size=(T, N))


@pytest.fixture(scope="module")
def t2():
    X = dati_fattoriali(0)
    Xz = (X - X.mean(0)) / X.std(0)
    return X, Xz


# --------------------------------------------------------------------------------------------
# Step 1
# --------------------------------------------------------------------------------------------
def test_T1_rumore_bianco():
    X = np.random.default_rng(0).normal(size=(12000, 66))
    v = 100 * soglia.quota_primi(soglia.autovalori(X, zscore=True), 12)
    print(f"T1: varianza dei primi 12 PC {v:.2f}%")
    assert 18 <= v <= 22, v


def test_T2_fa(t2):
    X, Xz = t2
    griglia = list(range(2, 21, 2))                                    # la griglia di 1c
    cv = soglia.fa_cv(Xz, griglia, n_jobs=-1)
    K = griglia[int(np.argmax(cv))]
    assert 4 <= K <= 6, (K, cv)
    fine = list(range(1, 11))
    K1 = fine[int(np.argmax(soglia.fa_cv(Xz, fine, n_jobs=-1)))]
    assert 4 <= K1 <= 6, K1
    d = soglia.dim_condivisa(soglia.fa_fit(Xz, K))
    assert d in (4, 5), d
    q = soglia.quota_popolazione(soglia.fa_fit(X, K))                  # conteggi non z-scorati
    print(f"T2: K* {K} (griglia 2-20), {K1} (griglia 1-10); dimensioni per il 95% {d}; quota di popolazione {q:.3f}")
    assert abs(q - 0.30) <= 0.03, q


def test_T3_dieci_latenti():
    rng = np.random.default_rng(0)
    N, T = 96, 10000
    W = np.linalg.qr(rng.normal(size=(N, 10)))[0]                      # 10 direzioni ortonormali, stessa varianza
    a = 0.9 / 0.1 * N / 10                                             # 10 a / (10 a + N) = 90%
    X = rng.normal(size=(T, 10)) * np.sqrt(a) @ W.T + rng.normal(size=(T, N))
    n = soglia.n_per(soglia.autovalori(X), 0.80)
    print(f"T3: componenti per l'80% {n}")
    assert n <= 10


def test_T4_ribinning_conserva_gli_spike():
    rng = np.random.default_rng(0)
    st = [np.sort(rng.uniform(0, 60, rng.integers(10, 2000))) for _ in range(40)]
    counts, bordi, completo = soglia.ribinna(st, 0.0, 60.0, 0.045)
    assert counts.sum() == sum(len(s) for s in st)
    assert np.allclose(np.diff(bordi), 0.045) and bordi[0] == 0 and bordi[-1] >= 60
    assert completo[:-1].all() and not completo[-1]                    # 60 / 0,045 non è intero: l'ultimo è parziale


def test_extra_maschera_ribinnata():
    m20 = np.zeros(100, bool)
    m20[10:50] = True                                                  # 0,2-1,0 s dopo t0
    bordi = -0.02 + np.arange(46) * 0.045
    m = soglia.maschera_ribinnata(m20, -0.02, bordi)
    centri = bordi[:-1] + 0.0225
    assert np.array_equal(m, (centri - -0.02 >= 0.2) & (centri - -0.02 < 1.0))


def test_T9_poisson_indipendenti_nullo_circa_zero():
    counts = poisson_indipendenti(1)
    m = np.ones(len(counts), bool)
    a = soglia.estrazioni_con_nullo(soglia.pipeline_gallego(counts), m, 66, range(20), DURATA)
    b = soglia.estrazioni_con_nullo(soglia.pipeline_silvernagel(counts), m, 96, range(20), DURATA)
    da = np.median([r["var12_diff"] for r in a])
    db = np.median([r["n80_diff"] for r in b])
    print(f"T9: mediana dati - nullo: 1a {da:+.2f} punti, 1b {db:+.1f} componenti")
    assert abs(da) <= 1, da
    assert abs(db) <= 1, db


def test_T10_compito_puro():
    sess = ss.sessioni_1g(compito=True)
    recs = [soglia.frankenstein_1g(sess, s, n_surr=10) for s in range(6)]
    med = {k: np.median([r[k] for r in recs]) for k in recs[0]}
    assert med["S1_quota"] >= 0.9, med["S1_quota"]
    assert abs(med["frank"] - med["S1_dati"]) <= 3, (med["frank"], med["S1_dati"])
    d = sess["S1"]
    fase = np.median(soglia.controllo_pari_dispari(d.Y, d.segs, "fase"))
    inizio = np.median(soglia.controllo_pari_dispari(d.Y, d.segs, "inizio"))
    print(f"T10: quota {med['S1_quota']:.3f}; dati {med['S1_dati']:.2f}, Frankenstein {med['frank']:.2f}, "
          f"nullo {med['S1_nullo']:.2f}; controllo fase {fase:.3f}, inizio {inizio:.3f}")
    assert fase > 3 * max(inizio, 0) and fase - inizio > 0.05, (fase, inizio)
    assert med["S1_casi_fase"] > 0                                     # "Presentation>fine" c'è in un solo trial


def test_T11_latenti_fuori_dal_compito():
    sess = ss.sessioni_1g(compito=False)
    recs = [soglia.frankenstein_1g(sess, s, n_surr=10) for s in range(6)]
    med = {k: np.median([r[k] for r in recs]) for k in recs[0]}
    print(f"T11: quota {med['S1_quota']:.3f}; Frankenstein {med['frank']:.2f}, suo nullo {med['frank_nullo']:.2f}; "
          f"dati {med['S1_dati']:.2f}, nullo {med['S1_nullo']:.2f}")
    assert med["S1_quota"] <= 0.10, med["S1_quota"]
    assert abs(med["frank"] - med["frank_nullo"]) <= 1, (med["frank"], med["frank_nullo"])
    assert med["S1_dati"] - med["S1_nullo"] > 3                       # la struttura c'è, ma non dipende dal compito


def test_T12_truffatore_su_canali_indipendenti():
    counts = poisson_indipendenti(2)
    out = soglia.truffatore(soglia.pipeline_gallego(counts), np.ones(len(counts), bool), DURATA)
    print(f"T12: gruppo A dati {out['A_dati']:.2f}, nullo {out['A_nullo']:.2f}; mediana delle casuali {out['casuali_dati_mediana']:.2f}")
    assert abs(out["A_dati"] - out["A_nullo"]) <= 1, out
    assert out["A_dati"] >= out["casuali_dati_mediana"] + 5, out


# --------------------------------------------------------------------------------------------
# Step 2
# --------------------------------------------------------------------------------------------
def test_T5_parallel_analysis_rumore_smussato():
    k_shift, k_shuffle = [], []
    for r in range(20):
        rng = np.random.default_rng(r)
        Y = soglia.liscia(rng.normal(size=(12000, 160)), 50)
        m = np.ones(len(Y), bool)
        ammessi, _ = soglia.spostamenti_ammessi(len(Y), DURATA)
        ev, sur = soglia.spettri(Y, m, True, rng, ammessi, 200, "shift")
        k_shift.append(soglia.parallel_analysis(ev, sur)[0])
        ev, sur = soglia.spettri(Y, m, True, rng, ammessi, 200, "shuffle")
        k_shuffle.append(soglia.parallel_analysis(ev, sur)[0])
    print(f"T5: k_PA con circular shift {k_shift}; con shuffle {k_shuffle}")
    assert sum(k == 0 for k in k_shift) >= 19, k_shift
    assert all(k > 0 for k in k_shuffle), k_shuffle


def test_T6_parallel_analysis_cinque_latenti(t2):
    _, Xz = t2
    rng = np.random.default_rng(0)
    ammessi, _ = soglia.spostamenti_ammessi(len(Xz), DURATA)
    ev, sur = soglia.spettri(Xz, np.ones(len(Xz), bool), True, rng, ammessi, 200, "shift")
    k = soglia.parallel_analysis(ev, sur)[0]
    print(f"T6: k_PA {k}")
    assert k == 5


# --------------------------------------------------------------------------------------------
# Step 3
# --------------------------------------------------------------------------------------------
def test_T7_etichette_solo_dal_tempo():
    clock, lat, fase, trial = ss.sessione_orologio(0, informativi=False)
    out = soglia.orologio_neuroni(clock, {k: lat for k in range(5)}, fase, trial, n_perm=200)
    print(f"T7: (a) {out['acc_a']:.1f}, (b) {out['acc_b']:.1f}, (c) {out['acc_c']:.1f}, (c) - (a) {out['diff_c_a']:+.2f}, "
          f"p {out['p']:.3f}; pesi {[out[f'peso_blocco{k}'] for k in range(5)]}")
    assert abs(out["diff_c_a"]) <= 2, out["diff_c_a"]
    assert out["p"] > 0.05, out["p"]


def test_extra_T7_con_etichette_rumorose():
    """Come T7, ma con il 30% delle etichette estratte a caso: l'orologio non arriva al 100% e i latenti, che
    portano solo il tempo, non devono aggiungere niente."""
    clock, lat, fase, trial = ss.sessione_orologio(0, informativi=False)
    rng = np.random.default_rng(10)
    fase = fase.copy()
    via = rng.random(len(fase)) < 0.3
    fase[via] = rng.choice(soglia.FASI_MOVIMENTO, via.sum())
    out = soglia.orologio_neuroni(clock, {k: lat for k in range(5)}, fase, trial, n_perm=200)
    print(f"T7 con etichette rumorose: (a) {out['acc_a']:.1f}, (c) {out['acc_c']:.1f}, p {out['p']:.3f}")
    assert abs(out["diff_c_a"]) <= 2 and out["p"] > 0.05, (out["diff_c_a"], out["p"])


def test_T8_informazione_in_piu_nei_latenti():
    clock, lat, fase, trial = ss.sessione_orologio(0, informativi=True)
    out = soglia.orologio_neuroni(clock, {k: lat for k in range(5)}, fase, trial, n_perm=200)
    print(f"T8: (a) {out['acc_a']:.1f}, (b) {out['acc_b']:.1f}, (c) {out['acc_c']:.1f}, (c) - (a) {out['diff_c_a']:+.2f}, "
          f"p {out['p']:.3f}; pesi {[out[f'peso_blocco{k}'] for k in range(5)]}")
    assert out["diff_c_a"] > 0 and out["p"] < 0.05, (out["diff_c_a"], out["p"])


def test_extra_latenti_permutati():
    trial = np.array([1] * 4 + [2] * 3 + [3] * 5)
    clock = np.concatenate([np.arange(4), np.arange(3), np.arange(5)]) * soglia.BIN_S
    lat = np.arange(12, dtype=float)[:, None]
    out = soglia.latenti_permutati(lat, trial, clock, {1: 2, 2: 3, 3: 1})
    assert out[:, 0].tolist() == [4, 5, 6, 6, 7, 8, 9, 0, 1, 2, 3, 3]    # stesso istante; il trial corto ripete l'ultimo bin


def test_extra_punti_e_combina():
    fase = np.array(["Presentation"] * 7 + ["Reach"] * 13, object)
    assert soglia.punti_fase(fase).tolist() == [10, 15]
    clock, lat = np.arange(20.0), np.random.default_rng(0).normal(size=(20, 25))
    X = soglia.combina(clock, lat, np.arange(20), 2.0)
    assert X.shape == (20, 26) and np.isclose(X[:, 0].std(), 2) and np.isclose((X[:, 1:] ** 2).sum(1).mean(), 1, atol=0.05)
    assert soglia.combina(clock, lat, np.arange(20), np.inf).shape == (20, 1)


# --------------------------------------------------------------------------------------------
# Step 5a
# --------------------------------------------------------------------------------------------
def test_5a_cca():
    rng = np.random.default_rng(0)
    A = gaussian_filter1d(rng.normal(size=(2000, 10)), 3, axis=0)
    R = np.linalg.qr(rng.normal(size=(10, 10)))[0]
    B = A @ R + 0.05 * rng.normal(size=A.shape)                        # stessa dinamica ruotata: allineata ≈ 1
    cc = soglia.correlazioni_canoniche(A, B)
    assert cc.min() > 0.95 and soglia.correlazioni_non_allineate(A, B).mean() < 0.7
    C = gaussian_filter1d(rng.normal(size=(2000, 10)), 3, axis=0)     # dinamiche indipendenti
    assert soglia.correlazioni_canoniche(A, C).mean() < 0.3
    assert np.allclose(soglia.correlazioni_canoniche(A, -A), 1) and np.allclose(soglia.correlazioni_non_allineate(A, -A), 1)


def test_5a_finestre_e_blocchi():
    import pandas as pd
    ep = pd.DataFrame({"start_time": [0.1, 0.5, 1.0, 1.3], "tag": ["Presentation3", "Reach", "Grasp", "Reach"]})
    w = soglia.finestre_fase(ep, lambda t: 1 if t < 1 else 2, 0.0, 0.03, 10, 50)
    assert [(x["cond"], x["start"]) for x in w] == [(("Reach", "dispari"), 16), (("Grasp", "pari"), 33)]
    L = np.arange(50.0)[:, None]                                       # la finestra Reach di 1,3 s esce: scartata
    out = soglia.blocco_condizioni(L, w, {("Grasp", "pari"): [0], ("Reach", "dispari"): [0]})
    assert out[:, 0].tolist() == list(range(33, 43)) + list(range(16, 26))
    w2 = w + [dict(cond=("Reach", "dispari"), trial=3, start=20, stop=30)]
    m = soglia.medie_condizioni(L, w2, {("Reach", "dispari"): [0, 1], ("Grasp", "pari"): [0]})
    assert m[:, 0].tolist() == list(np.arange(18, 28)) + list(range(33, 43))  # media di 16-25 e 20-29


# --------------------------------------------------------------------------------------------
# Step 5d
# --------------------------------------------------------------------------------------------
def test_5d_scegli_d():
    griglia = [2, 5, 10, 15]
    ll = np.array([[1.0, 1.0, 1.0], [2.0, 2.1, 1.9], [2.2, 2.0, 2.3], [2.1, 1.9, 2.0]])
    assert soglia.scegli_d(ll, griglia) == (10, 5)                     # 10 non batte 5 nel secondo blocco


def _cv_gpfa_sintetica(X, griglia=(1, 2, 3, 5, 8)):
    from joblib import Parallel, delayed
    from sklearn.model_selection import KFold
    fin = [dict(start=i * 50, stop=(i + 1) * 50) for i in range(60)]
    folds = list(KFold(n_splits=5, shuffle=False).split(np.arange(60)))

    def uno(d, tr, te):
        p = soglia.gpfa_fit(soglia.sequenze_gpfa(X, [fin[i] for i in tr]), d, iters=200)
        return soglia.gpfa_ll_per_bin(p, soglia.sequenze_gpfa(X, [fin[i] for i in te]))
    ll = np.array(Parallel(n_jobs=-1)(delayed(uno)(d, tr, te) for d in griglia for tr, te in folds))
    return soglia.scegli_d(ll.reshape(len(griglia), 5), list(griglia))


def _tre_latenti(seme):
    rng = np.random.default_rng(seme)
    lat = gaussian_filter1d(rng.normal(size=(3000, 3)), 6, axis=0)
    return rng, lat / lat.std(0), rng.normal(size=(3, 30))


def test_5d_gpfa_tre_latenti():
    """Il modello della GPFA: radice dei conteggi = d + C x + rumore gaussiano (30 canali, 3 latenti lisci, 60 finestre
    da 50 bin). La cross-validation deve scegliere 3. (La prima versione del test usava conteggi di Poisson con
    un'esponenziale e si aspettava 2-4: falliva con 8 perché il modello è lineare; vedi il test seguente.)"""
    rng, lat, C = _tre_latenti(0)
    Y = 3 + 0.5 * lat @ C + 0.5 * rng.normal(size=(3000, 30))
    best, d = _cv_gpfa_sintetica(np.clip(Y, 0, None) ** 2)
    print(f"5d, GPFA su dati lineari-gaussiani con 3 latenti: d migliore {best}, scelto {d}")
    assert best == 3 and d == 3, (best, d)


def test_5d_gpfa_sovrastima_con_dati_non_lineari():
    """Con conteggi di Poisson ed esponenziale dei 3 latenti, la GPFA (lineare sulla radice) sceglie più di 3
    fattori: la d scelta per cross-validation è un tetto, non la dimensione dei latenti."""
    rng, lat, C = _tre_latenti(0)
    best, d = _cv_gpfa_sintetica(rng.poisson(0.3 * np.exp(0.6 * lat @ C)))
    print(f"5d, GPFA su Poisson-esponenziale con 3 latenti: d migliore {best}, scelto {d}")
    assert d > 3, (best, d)


# --------------------------------------------------------------------------------------------
# Extra: pezzi su esempi fatti a mano
# --------------------------------------------------------------------------------------------
def test_extra_spostamenti_ammessi():
    s, frac = soglia.spostamenti_ammessi(12000, 780)
    assert s.min() >= 100 and s.max() <= 11900
    multipli = np.arange(1, 17) * 780
    assert np.abs(s[:, None] - multipli[None, :]).min() > 100
    assert 0.2 < frac < 0.3                                            # circa 201 / 780


def test_extra_circular_shift_conserva_ogni_canale():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 10))
    ammessi, _ = soglia.spostamenti_ammessi(5000, 780)
    Xs = soglia.circular_shift(X, rng, ammessi)
    assert np.allclose(np.sort(X, 0), np.sort(Xs, 0))
    for c in range(10):                                                # ogni colonna è la stessa, ruotata
        k = np.flatnonzero(np.isclose(Xs[:, c], X[0, c]))[0]
        assert np.allclose(np.roll(X[:, c], k), Xs[:, c]) and k in ammessi


def test_extra_n_per_e_quota():
    ev = np.array([4.0, 3, 2, 1])
    assert soglia.n_per(ev, 0.4) == 1 and soglia.n_per(ev, 0.7) == 2 and soglia.n_per(ev, 0.71) == 3
    assert soglia.quota_primi(ev, 2) == 0.7


def test_extra_parallel_analysis_sequenziale():
    nullo = np.ones((100, 4)) + np.linspace(0, 0.1, 100)[:, None]
    k_seq, k_tutti, _ = soglia.parallel_analysis(np.array([5.0, 0.5, 5.0, 0.5]), nullo)
    assert (k_seq, k_tutti) == (1, 2)


def test_extra_segmenti_e_chiavi():
    f = ["", "Intertrial", "Presentation", "Presentation", "Reach", "Presentation", "Orient", "Release",
         "Release", "Presentation", "Reach", "Reach", "Presentation", "Intertrial"]
    t = [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
    segs = soglia.segmenti(np.array(f, object), np.array(t), ~np.isin(f, soglia.ESCLUSE))
    assert [g.chiave for g in segs] == [("Presentation>Reach", 1), ("Reach", 1), ("Presentation>Orient", 1),
                                        ("Orient", 1), ("Release", 1),
                                        ("Presentation>Reach", 1), ("Reach", 1), ("Presentation>fine", 1)]
    assert segs[5].inizio == 9                                         # il Release iniziale del trial 2 è scartato
    assert list(soglia.bin_dei_segmenti(segs)) == list(range(2, 8)) + list(range(9, 13))


def test_extra_ricampionamento():
    M = soglia.matrice_ricampionamento(5, 5)
    assert np.allclose(M, np.eye(5))
    x = np.linspace(0, 1, 7)
    assert np.allclose(soglia.matrice_ricampionamento(7, 13) @ x, np.linspace(0, 1, 13), atol=0.05)
    assert np.allclose(soglia.matrice_ricampionamento(1, 4) @ np.array([3.0]), 3.0)
    assert np.allclose(soglia.matrice_ricampionamento(9, 3).sum(1), 1)


def test_extra_ripieghi_di_mescola_e_frankenstein():
    f = np.array(["Reach"] * 3 + ["Grasp"] * 2 + ["Reach"] * 4 + ["Carry"] * 2, object)
    t = np.array([1] * 5 + [2] * 6)
    Y = np.arange(len(f), dtype=float)[:, None] * np.ones((1, 3))
    segs = soglia.segmenti(f, t, np.ones(len(f), bool))
    mix, casi = soglia.mescola_trial(Y, segs, np.random.default_rng(0))
    assert casi == {"chiave": 6, "fase": 0, "stesso": 6}               # Grasp e Carry ci sono in un trial solo
    assert np.allclose(mix[3:5], Y[3:5]) and np.allclose(mix[9:11], Y[9:11])
    altra = {"A": segs, "B": soglia.segmenti(np.array(["Reach"] * 3 + ["Shape"] * 3, object), np.ones(6, int),
                                             np.ones(6, bool))}
    Ys = {"A": Y, "B": 100 + np.arange(6.0)[:, None] * np.ones((1, 2))}
    F, casi = soglia.frankenstein(Ys, altra, {"A": [0], "B": [1]}, "A", np.random.default_rng(0))
    assert casi == {"chiave": 6, "fase": 0, "media": 2}                # in B non ci sono Grasp né Carry
    assert F.shape == (11, 2) and np.allclose(F.mean(0), 0)


def test_extra_ledermann():
    assert soglia.ledermann(20, 14) and not soglia.ledermann(20, 15) and soglia.ledermann(40, 20)


def test_extra_saturazione():
    N = np.arange(20, 161, 20.0)
    assert soglia.modelli_saturazione(N, 50 - 45 * np.exp(-N / 30) + 0.05 * np.sin(N))["satura"]
    assert not soglia.modelli_saturazione(N, 3 + 0.4 * N + 0.3 * np.cos(N))["satura"]
    assert not soglia.modelli_saturazione(N, 2 * N ** 0.8 * (1 + 0.01 * np.sin(N)))["satura"]

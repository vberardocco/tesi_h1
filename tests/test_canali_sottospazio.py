"""Prove del confronto canali contro sottospazio (src/tesi_h1/canali_sottospazio.py).

Uso: python tests/test_canali_sottospazio.py
"""
import itertools
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

from tesi_h1 import canali_sottospazio as cs  # noqa: E402
from tesi_h1 import stability as st  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"[{'ok' if ok else 'ERRORE'}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


rng = np.random.default_rng(0)

# 1. r di Pearson colonna per colonna; colonna costante -> NaN
A, B = rng.normal(size=(200, 6)), rng.normal(size=(200, 6))
B[:, 0] = A[:, 0] * 3 + 5                                       # stessa forma, altra media e scala: r = 1
B[:, 1] = 2.0                                                   # costante
r = cs.pair_r(cs.standardize_cols(A), cs.standardize_cols(B))
ref = np.array([np.corrcoef(A[:, j], B[:, j])[0, 1] for j in range(2, 6)])
check("1. r = corrcoef, media e scala ignorate, costante -> NaN",
      abs(r[0] - 1) < 1e-12 and np.isnan(r[1]) and np.allclose(r[2:], ref))

# 2. profilo del blocco: smoothing, z-score, prima finestra della fase, media sui trial che la hanno
p = 4
mu, sd = rng.normal(size=p), rng.uniform(0.5, 2, size=p)
tr = []
for t in range(3):
    X = rng.poisson(2, size=(300, p))
    wins = [("Reach", 10, 60), ("Grasp", 100, 150)] + ([("Grasp", 200, 250)] if t == 0 else [])
    if t == 2:
        wins = [("Reach", 20, 70)]                              # niente Grasp nel terzo trial
    tr.append((X, wins))
P = cs.block_profile(tr, mu, sd, ["Reach", "Grasp"])
Z = [(gaussian_filter1d(X.astype(float), 2.5, axis=0, mode="nearest") - mu) / sd for X, _ in tr]
exp_reach = np.mean([Z[0][10:60], Z[1][10:60], Z[2][20:70]], 0)
exp_grasp = np.mean([Z[0][100:150], Z[1][100:150]], 0)
check("2. profilo del blocco", P.shape == (100, p) and np.allclose(P[:50], exp_reach) and np.allclose(P[50:], exp_grasp))

# 3. basi casuali ortonormali; r̄ delle basi = r̄ della famiglia con la stessa base
Q = cs.uniform_bases(30, 5, 7, np.random.default_rng(1))
check("3. basi uniformi ortonormali", np.allclose(np.einsum("npk,npj->nkj", Q, Q), np.eye(5)))
profiles = [rng.normal(size=(100, 30)) for _ in range(4)]
pairs = list(itertools.combinations(range(4), 2))
rd = cs.rbar_draws(profiles, Q, pairs, chunk=3)
rf = np.column_stack([cs.rbar_family(profiles, Q[i], pairs)[0] for i in range(7)])
check("3. rbar_draws (a pezzi) = rbar_family base per base", np.allclose(rd, rf))
rI, _ = cs.rbar_family(profiles, np.eye(30), pairs)
direct = [np.mean([np.corrcoef(profiles[a][:, c], profiles[b][:, c])[0, 1] for c in range(30)]) for a, b in pairs]
check("3. canali (W = identità) = media dei corrcoef per canale", np.allclose(rI, direct))

# 4. D e C: valori fatti a mano, pesi del bootstrap, forma coppie × estrazioni
da, db = np.array([0, 0, 1, 0, 1]), np.array([0, 1, 1, 2, 2])
same = np.array([True, False, True, False, False])
diff = da != db
rb = np.array([0.8, 0.4, 0.6, 0.2, 0.3])
D, C = cs.stability_D(rb, da, db, same, diff)
check("4. D e C a mano", np.isclose(C, 0.7) and np.isclose(D, np.mean([0.4, 0.2, 0.3]) / 0.7))
m = np.array([2.0, 1.0, 0.0])
D2, C2 = cs.stability_D(rb, da, db, same, diff, m)
check("4. D e C con pesi", np.isclose(C2, (2 * 0.8 + 0.6) / 3) and np.isclose(D2, 0.4 / C2))
D3, C3 = cs.stability_D(np.column_stack([rb, 2 * rb]), da, db, same, diff)
check("4. coppie × estrazioni = colonna per colonna; D non cambia scalando r̄", np.allclose(D3, [D, D]) and np.allclose(C3, [C, 2 * C]))
est, lo, hi, nok, nbad = cs.bootstrap_diff(rb, rb, da, db, same, diff, 3, n_boot=200)
check("4. bootstrap della differenza con x = y: 0 e IC [0, 0]", est == 0 and lo == 0 and hi == 0 and nok + nbad == 200)


# 5. scenari sintetici: 10 giorni, 2 sessioni al giorno, 3 blocchi per sessione, 60 canali, 5 latenti
def scenario(private_drift, shared_drift, seed):
    g = np.random.default_rng(seed)
    p_, k_, T = 60, 5, 350
    L = g.normal(size=(p_, k_))
    z = gaussian_filter1d(g.normal(size=(T, k_)), 6, axis=0) * 6       # latenti lisci, varianza ~1
    prof, info = [], []
    for d in range(10):
        priv = gaussian_filter1d(g.normal(size=(T, p_)), 6, axis=0) * 6 * private_drift   # componente privata del giorno
        zd = z + shared_drift * gaussian_filter1d(g.normal(size=(T, k_)), 6, axis=0) * 6
        for s in range(2):
            for b in range(3):
                prof.append(zd @ L.T + priv + 0.5 * g.normal(size=(T, p_)))
                info.append((d, f"{d}_{s}"))
    U = st.Sub.from_loadings(L).basis(k_)
    prs = list(itertools.combinations(range(len(prof)), 2))
    da_ = np.array([info[a][0] for a, _ in prs])
    db_ = np.array([info[b][0] for _, b in prs])
    ss = np.array([info[a][1] == info[b][1] for a, b in prs])
    out = {}
    for name, W in (("ch", np.eye(p_)), ("fa", U)):
        out[name] = cs.stability_D(cs.rbar_family(prof, W, prs)[0], da_, db_, ss, da_ != db_)[0]
    rnd = cs.rbar_draws(prof, cs.uniform_bases(p_, k_, 50, g), prs)
    out["rnd"] = np.median(cs.stability_D(rnd, da_, db_, ss, da_ != db_)[0])
    return out


s0 = scenario(0.0, 0.0, 1)
check("5. nessuna deriva: D ≈ 1 per canali, FA e caso", all(abs(v - 1) < 0.05 for v in s0.values()),
      ", ".join(f"{k} {v:.3f}" for k, v in s0.items()))
s1 = scenario(1.0, 0.0, 2)
check("5. deriva solo privata dei canali: D_FA sopra il caso e i canali", s1["fa"] > s1["rnd"] + 0.05
      and s1["fa"] > s1["ch"] + 0.05 and s1["fa"] > 0.9,
      ", ".join(f"{k} {v:.3f}" for k, v in s1.items()))
s2 = scenario(0.0, 1.0, 3)
check("5. deriva solo delle latenti condivise: FA non più stabile dei canali", s2["fa"] <= s2["ch"] + 0.03,
      ", ".join(f"{k} {v:.3f}" for k, v in s2.items()))

# 6. CCA validata: una rotazione dei latenti si recupera sulle fasi di test, le direzioni fisse no
z = gaussian_filter1d(rng.normal(size=(350, 6)), 4, axis=0)
R, _ = np.linalg.qr(rng.normal(size=(6, 6)))
Pa, Pb = z + 0.01 * rng.normal(size=z.shape), z @ R + 0.01 * rng.normal(size=z.shape)
tr_idx, te_idx = cs.phase_split(7)
check("6. split delle fasi: 4 + 3 fasi, disgiunti", len(tr_idx) == 200 and len(te_idx) == 150 and not set(tr_idx) & set(te_idx))
rc = cs.cca_test_r(Pa, Pb, tr_idx, te_idx)
rfix = np.nanmean(cs.pair_r(cs.standardize_cols(Pa[te_idx]), cs.standardize_cols(Pb[te_idx])))
check("6. CCA: rotazione recuperata (r ≈ 1), direzioni fisse molto meno", rc > 0.95 and rfix < 0.7, f"CCA {rc:.3f}, fisse {rfix:.3f}")

# 7. parte B: pendenza, bootstrap sui giorni, Holm
x = np.array([6, 6, 7, 7, 9, 9, 13, 13])
check("7. pendenza esatta", np.isclose(cs.ols_slope(x, 2 * x + 1), 2.0))
e, lo_, hi_, nb = cs.slope_boot_days(x, 2 * x + 1, x, n_boot=200)
check("7. bootstrap su una retta esatta: IC [2, 2]", np.isclose(e, 2) and np.isclose(lo_, 2) and np.isclose(hi_, 2))
check("7. Holm", np.allclose(cs.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2]))
check("7. p a una coda", np.isclose(cs.perm_p_above(0.5, [0.1, 0.6, 0.5]), 3 / 4))

print("\n" + ("TUTTO OK" if not FAIL else f"ERRORI: {FAIL}"))
sys.exit(1 if FAIL else 0)

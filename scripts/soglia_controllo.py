"""Step 1 (soglia), primo run: i due numeri di controllo su S1, ricalcolati e registrati.

Dati: X_counts (conteggi a 20 ms, bin di FALCON, 160 canali attivi >= 0,5 Hz) da
~/tesi_h1_work/rep/19250108T110520/02_rep.pkl, cioe' la replica con i bin di FALCON.

- PR della PCA single-trial: smoothing gaussiano sigma = 50 ms (mode="nearest"), z-score per canale,
  tutti i bin della sessione, 160 canali. Atteso 106,1 (notebook 02, par. 6).
- Dimensioni FA per il 95% della varianza condivisa: conteggi grezzi z-scorati, K = 15,
  svd_method="lapack", random_state=0; autovalori di W W^T. Atteso 14 (notebook 02, par. 9.3).

Se un valore non torna, lo script esce con errore DOPO aver registrato i numeri ottenuti.
Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_controllo.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

from tesi_h1 import results

SID, SESSION = "19250108T110520", "S1_set_1"
PKL = Path.home() / "tesi_h1_work/rep" / SID / "02_rep.pkl"
BIN_S, SIGMA_MS, K_FA = 0.02, 50, 15
EXPECTED = {"PR": 106.1, "dim95": 14}
KEYS = dict(esperimento="soglia", decoder=None, session=SESSION, bins="falcon", split="sessione",
            condition="controllo", fold=None, k_shot=None, H_ms=None, seed=None)
results.check_keys(method="PCA", latent_dim=None, **KEYS)

X = pickle.load(open(PKL, "rb"))["arrays"]["X_counts"].astype(float)       # 12.233 bin x 160 canali
print(f"{SID}: X_counts {X.shape}")

# PR della PCA: sigma = 50 ms, z-score
Z = StandardScaler().fit_transform(gaussian_filter1d(X, SIGMA_MS / 1000 / BIN_S, axis=0, mode="nearest") / BIN_S)
lam = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
PR = lam.sum() ** 2 / (lam ** 2).sum()

# FA, K = 15, conteggi grezzi z-scorati: dimensioni per il 95% della parte condivisa
fa = FactorAnalysis(n_components=K_FA, svd_method="lapack", random_state=0).fit(StandardScaler().fit_transform(X))
W = fa.components_.T
eig = np.linalg.eigvalsh(W @ W.T)[::-1][:K_FA]
dim95 = int(np.searchsorted(np.cumsum(eig) / eig.sum(), 0.95) + 1)

print(f"PR = {PR:.4f} (atteso {EXPECTED['PR']}); dimensioni FA per il 95% = {dim95} (atteso {EXPECTED['dim95']})")
results.log_run({"PR": PR, "n_canali": X.shape[1], "n_bin": X.shape[0]},
                method="PCA", latent_dim=None, **KEYS)
results.log_run({"dim95_condivisa": dim95, "n_canali": X.shape[1], "n_bin": X.shape[0], "n_iter": fa.n_iter_},
                method="FA", latent_dim=K_FA, **KEYS)
ok = round(PR, 1) == EXPECTED["PR"] and dim95 == EXPECTED["dim95"]
print("controllo:", "OK" if ok else "NON TORNA")
sys.exit(0 if ok else 1)

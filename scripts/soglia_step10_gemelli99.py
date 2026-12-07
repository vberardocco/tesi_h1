"""Step 10 A con 99 gemelli (commento SR del 19/11/2026, punto 2).

Stessa pipeline di soglia_step10.py, parte A (singolo trial, bin di FALCON), ma con 99 gemelli a fasi casuali
(semi 0-98, i primi 5 coincidono con quelli originali) invece di 5. Con 5 surrogati il p minimo era 1/6.
p = (1 + #{gemelli >= dati}) / (N + 1), a d = 3. Non tocca la parte B (TME, già con 100 surrogati) e non scrive nel registro.
Uscite: ~/tesi_h1_work/results/soglia/step10_singolo_99.csv, step10_singolo_99.md
"""
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tesi_h1 import io, results, soglia, soglia2

OUT = results.RESULTS / "soglia"
N_GEM = 99
D_STAT = 3
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def singolo_trial(counts, fase):
    Z = StandardScaler().fit_transform(io.smooth_rates(np.asarray(counts), sigma_ms=50).astype(float))
    mov = np.isin(fase, io.MOVEMENT_PHASES)
    bins_all = np.flatnonzero(mov)
    bins = bins_all[bins_all % soglia2.STEP == 0]
    Z25 = PCA(n_components=soglia2.K_PCA).fit(Z[bins_all]).transform(Z)
    ri, rp = soglia2.curve_rv(Z25[bins])
    gem = [soglia2.curve_rv(soglia2.fasi_casuali(Z25, g)[bins]) for g in range(N_GEM)]
    return 100 * (rp - ri), np.array([100 * (p - i) for i, p in gem]), len(bins)


righe, curve = [], []
for nome in soglia.SESSIONI:
    s = soglia.carica(nome)
    adv, gem, n_pt = singolo_trial(s.counts, s.fase)
    g3, a3 = gem[:, D_STAT - 1], adv[D_STAT - 1]
    p = (1 + int((g3 >= a3).sum())) / (N_GEM + 1)
    righe.append(dict(sessione=nome, n_punti=n_pt, dati_d3=a3, gemelli_media_d3=g3.mean(), gemelli_min_d3=g3.min(),
                      gemelli_max_d3=g3.max(), gemelli_media_primi5_d3=g3[:5].mean(),
                      gemelli_sotto_dati=int((g3 < a3).sum()), p=p))
    for d in range(1, gem.shape[1] + 1):
        curve.append(dict(sessione=nome, d=d, dati=adv[d - 1], gemelli_media=gem[:, d - 1].mean(),
                          gemelli_p2_5=np.percentile(gem[:, d - 1], 2.5), gemelli_p97_5=np.percentile(gem[:, d - 1], 97.5),
                          gemelli_max=gem[:, d - 1].max()))
    log(f"{nome}: dati {a3:+.2f}, gemelli media {g3.mean():+.2f} [{g3.min():+.2f}, {g3.max():+.2f}], "
        f"sotto i dati {int((g3 < a3).sum())}/{N_GEM}, p = {p:.3f}")

df = pd.DataFrame(righe)
df.to_csv(OUT / "step10_singolo_99.csv", index=False)
pd.DataFrame(curve).to_csv(OUT / "step10_singolo_99_curve.csv", index=False)
(OUT / "step10_singolo_99.md").write_text(df.round(3).to_markdown(index=False) if hasattr(df, "to_markdown") else df.round(3).to_string())
log("fine")

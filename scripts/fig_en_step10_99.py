"""Figura inglese del vantaggio di Isomap sul singolo trial con 99 gemelli (media e intervallo al 95%), dai CSV di
soglia_step10_gemelli99.py. Stesso stile di step10_isomap_singolo_en.png.
Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/fig_en_step10_99.py <cartella di uscita>
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from tesi_h1 import palette, results

D_FIG = 10
c = pd.read_csv(results.RESULTS / "soglia" / "step10_singolo_99_curve.csv")
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
for ax, (nome, g) in zip(axs, c.groupby("sessione", sort=False)):
    palette.style_axes(ax)
    g = g[g.d <= D_FIG]
    ax.fill_between(g.d, g.gemelli_p2_5, g.gemelli_p97_5, color=palette.NEUTRAL, alpha=0.25, lw=0,
                    label="Gaussian twins (99), 95% range")
    ax.plot(g.d, g.gemelli_media, color=palette.NEUTRAL, lw=1.4, label="Gaussian twins (99), mean")
    ax.plot(g.d, g.dati, "o-", color=palette.color("Isomap"), lw=2, ms=4, label="Data")
    ax.axhline(0, color=palette.INK2, lw=0.8)
    ax.set_title(nome, fontsize=10.5, color=palette.INK)
    ax.set_xlabel("Embedding dimension d", fontsize=9, color=palette.INK2)
axs[0].set_ylabel("Residual variance, PCA − Isomap (points)", fontsize=9, color=palette.INK2)
axs[0].legend(fontsize=7.5, frameon=False, loc="lower left")
fig.tight_layout()
out = Path(sys.argv[1]) / "step10_isomap_singolo_99_en.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print(out)

"""Step 7 (soglia): le due figure delle slide che non sono grafici nativi di PowerPoint.

- fig_s03_trial.png: un trial di S1 (il secondo): fasi del compito sopra, attività dei 160 canali attivi sotto
  (radice dei conteggi, gaussiana σ = 50 ms, z-score per canale; canali ordinati per l'istante del loro massimo).
  Il colore indica la fase, non un metodo.
- fig_s07_saturazione.png: componenti per l'80% (pipeline di Silvernagel) contro il numero di canali, S1, mediana e
  [min, max] di step1d_estrazioni.csv, con il fit lineare e la legge di potenza di soglia.modelli_saturazione e la
  fascia di Silvernagel 2026 (31-38 a 96 canali).
Stile: palette.py, testo grande per la proiezione. Uscite in ~/tesi_h1_work/results/soglia/slide/.
Uso: PYTHONPATH=~/tesi_h1_git/src python scripts/soglia_figure_slide.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                               # noqa: E402
import numpy as np                                                            # noqa: E402
import pandas as pd                                                           # noqa: E402
from matplotlib.patches import Patch                                          # noqa: E402

from tesi_h1 import palette, results, soglia                                  # noqa: E402

OUT = results.RESULTS / "soglia" / "slide"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})

# Figura del trial (slide 3)
s = soglia.carica("S1")
t = 2
idx = np.flatnonzero(s.trial == t)
Y = soglia.pipeline_gallego(s.counts)
Z = (Y - Y.mean(0)) / Y.std(0)
Zt = Z[idx]
ordine = np.argsort(np.argmax(soglia.liscia(Zt, 200), axis=0))
tempo = np.arange(len(idx)) * soglia.BIN_S
fasi = np.asarray(s.fase[idx]).astype(str)
COL = dict(zip(soglia.FASI_MOVIMENTO, palette.CAT))
COL.update({"Presentation": "#d9d8d3", "Intertrial": "#f0efec", "": "#f0efec"})
fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.6, 5.0), height_ratios=[1, 4.2], sharex=True)
inizio = 0
for i in range(1, len(fasi) + 1):
    if i == len(fasi) or fasi[i] != fasi[inizio]:
        a0.axvspan(tempo[inizio], tempo[i - 1] + soglia.BIN_S, color=COL[fasi[inizio]], lw=0)
        inizio = i
a0.set_yticks([])
for sp in a0.spines.values():
    sp.set_visible(False)
a0.set_title(f"S1, trial {t}: fasi del compito e attività dei {Z.shape[1]} canali", fontsize=15, color=palette.INK,
             loc="left")
a1.imshow(Zt[:, ordine].T, aspect="auto", cmap="Greys", vmin=-1, vmax=2.5, interpolation="nearest",
          extent=[tempo[0], tempo[-1] + soglia.BIN_S, Z.shape[1], 0])
a1.set_ylabel("canale", color=palette.INK2)
a1.set_xlabel("tempo dall'inizio del trial (s)", color=palette.INK2)
a1.tick_params(colors=palette.INK2)
for sp in ("top", "right"):
    a1.spines[sp].set_visible(False)
leg = [Patch(color=COL[f], label=f) for f in soglia.FASI_MOVIMENTO] + [Patch(color=COL["Presentation"], label="Presentation")]
fig.legend(handles=leg, loc="lower center", ncol=5, fontsize=12, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(OUT / "fig_s03_trial.png", dpi=220)
plt.close(fig)

# Saturazione (slide 7)
d = pd.read_csv(results.RESULTS / "soglia/step1d_estrazioni.csv")
g = d.groupby("N").n80
med = g.median()
fit = soglia.modelli_saturazione(med.index.to_numpy(), med.to_numpy())
xx = np.linspace(20, 160, 200)
fig, ax = plt.subplots(figsize=(5.4, 4.3))
palette.style_axes(ax)
ax.tick_params(labelsize=13)
ax.fill_between([88, 104], 31, 38, color=palette.NEUTRAL, alpha=0.35, lw=0, zorder=1)
ax.annotate("Silvernagel 2026\n31-38 a 96 canali", (104, 31), xytext=(6, -4), textcoords="offset points",
            fontsize=12, color=palette.INK2, va="top")
a_, b_ = fit["lineare"]["par"]
ax.plot(xx, a_ + b_ * xx, color=palette.CAT[0], lw=2.2, label="lineare")
pa, pb = fit["potenza"]["par"]
ax.plot(xx, pa * xx ** pb, color=palette.CAT[1], lw=2.2, ls="--", label="legge di potenza")
ax.errorbar(med.index, med, yerr=[med - g.min(), g.max() - med], fmt="o", ms=7, color=palette.INK,
            ecolor=palette.INK2, elinewidth=1.2, capsize=3, label="H1, S1: mediana [min, max]", zorder=3)
ax.set_xlabel("numero di canali", fontsize=14, color=palette.INK2)
ax.set_ylabel("componenti per l'80%", fontsize=14, color=palette.INK2)
ax.set_xticks(range(20, 161, 20))
ax.legend(fontsize=12, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig_s07_saturazione.png", dpi=220)
plt.close(fig)
print("salvate fig_s03_trial.png e fig_s07_saturazione.png in", OUT)

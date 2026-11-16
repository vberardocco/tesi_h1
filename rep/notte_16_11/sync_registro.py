"""Copia nel repo le righe del registro scritte stanotte (notte del 16/11).

Il registro vivo è ~/tesi_h1_work/results/h1_runs.csv; la copia nel repo su questo branch (da slide10_online) non ha le
righe di canali_sottospazio, che stanno sul loro branch. Per non portarle qui, alla copia del repo si aggiungono solo
le righe degli esperimenti di stanotte (replica_04_estesa, replica_03) che non ci sono già, nello stesso ordine.
Uso: python sync_registro.py
"""
from pathlib import Path

LIVE = Path.home() / "tesi_h1_work/results/h1_runs.csv"
REPO = Path.home() / "tesi_h1_git/results/h1_runs.csv"
EXP = ("replica_04_estesa,", "replica_03,")

live = LIVE.read_text(encoding="utf-8").splitlines()
repo = REPO.read_text(encoding="utf-8").splitlines()
have = set(repo)
new = [l for l in live if l.startswith(EXP) and l not in have]
if new:
    with open(REPO, "a", encoding="utf-8") as f:
        f.write("\n".join(new) + "\n")
print(f"righe aggiunte alla copia del repo: {len(new)}; righe di stanotte nel registro vivo: "
      f"{sum(l.startswith(EXP) for l in live)}; righe della copia: {len(repo) + len(new)}")

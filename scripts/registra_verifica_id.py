"""Registra in h1_runs.csv il verdetto di scripts/verifica_stimatori_id.py (passo 1 di R9).

Uso: PYTHONPATH=$HOME/tesi_h1_git/src python scripts/registra_verifica_id.py <cartella con verifica_id.csv>
"""
import sys
from pathlib import Path

import pandas as pd

from tesi_h1 import results

cartella = Path(sys.argv[1]).expanduser()
df = pd.read_csv(cartella / "verifica_id.csv")
esito = df["esito"].astype(str)
metriche = {
    "righe": len(df),
    "righe_diverse": int(esito.str.contains("DIVERSO").sum()),
    "twonn_diverse": int(esito.str.contains("TwoNN DIVERSO").sum()),
    "mle_diverse": int(esito.str.contains("MLE DIVERSO").sum()),
    "righe_diverse_test1": int(esito[df.test == 1].str.contains("DIVERSO").sum()),
    "righe_diverse_test2": int(esito[df.test == 2].str.contains("DIVERSO").sum()),
}
metriche["repo_coincide"] = float(metriche["righe_diverse"] == 0)
results.log_run(metriche, esperimento="soglia", method="TwoNN+MLE10", latent_dim=None, decoder=None,
                session=None, bins="falcon", split="sessione", condition="9_verifica_stimatori_id", fold=None,
                k_shot=None, H_ms=None, seed=0)
print(metriche)

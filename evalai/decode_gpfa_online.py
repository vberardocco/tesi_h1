"""Decoder per FALCON H1 (EvalAI): GPFA online (causale) + ridge sui latenti con 1000 ms di storia.

Modello: models/gpfa25_online_ridge_h50.npz, prodotto da scripts/evalai_clock_gpfa.py (fasi modello, alpha, fit):
  - GPFA d = 25 congelata del cross-sessione (GPFA_d25_heldin_s0: radice dei conteggi dei 170 canali attivi, 13 file
    calib held-in), nessun refit;
  - latenti = media a posteriori causale E[x_t | y_{t-W+1..t}] (clock_gpfa_online.gpfa_online), finestra
    W = default_window, ortonormalizzati con la SVD di C (la trasformazione è già dentro i filtri);
  - ridge sui latenti con lag 0..H-1 (H = 50 bin = 1000 ms), latenti z-scorati con media e sd del calib,
    α scelto con l'80/20 per file come ridge_h50.

Niente orologio. Per H1 l'evaluator di falcon_challenge è "continual" (evaluator.py: self.continual = True per h1, m1,
m2), quindi non chiama mai on_done né observe: il decoder riceve solo reset(dataset_tags) all'inizio di ogni gruppo di
file e predict(conteggi) a ogni bin da 20 ms, compresi i bin tra un trial e l'altro. StreamingClockGPFA si usa con
variant="gpfa" e new_trial() non viene mai chiamato.

Uso (come decoder_demos/sklearn_sample.py di FALCON). Nell'immagine servono, in /workspace: decode.py (questo file),
clock_gpfa_online.py e data/decoder.npz.
  python evalai/decode_gpfa_online.py --evaluation local --model-path models/gpfa25_online_ridge_h50.npz --phase minival
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):                    # clock_gpfa_online.py: accanto (immagine) o nella radice del repo
    if (_p / "clock_gpfa_online.py").exists():
        sys.path.insert(0, str(_p))
        break
import clock_gpfa_online as cg                    # noqa: E402

from falcon_challenge.config import FalconConfig, FalconTask   # noqa: E402
from falcon_challenge.interface import BCIDecoder              # noqa: E402


def ridge_pipeline(mu, sd, W, b, H, alpha):
    """Pipeline sklearn (StandardScaler + Ridge) con i numeri del modello, nella forma letta da StreamingClockGPFA.

    Lo z-score è per latente (stessa media e sd per tutti i lag, come la standardizzazione per canale di ridge_h50).
    """
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler()
    sc.mean_, sc.scale_ = np.tile(mu, H), np.tile(sd, H)
    sc.var_, sc.n_features_in_, sc.n_samples_seen_ = sc.scale_ ** 2, sc.mean_.size, 1
    r = Ridge(alpha=alpha)
    r.coef_, r.intercept_, r.n_features_in_ = np.asarray(W, float).T.copy(), np.asarray(b, float).copy(), sc.mean_.size
    return make_pipeline(sc, r)


def load_model(path):
    """Legge l'npz e ricalcola i filtri causali (una volta, all'avvio)."""
    m = np.load(path)
    params = {k: m[k] for k in ("C", "d", "R", "gamma", "eps")}
    T = m["orth"]                                 # x_orth = T x, T = diag(s) Vᵀ dalla SVD di C
    t0 = time.time()
    filters = [np.einsum("ij,kjy->kiy", T, F) for F in cg.causal_gpfa_filters(params, int(m["window"]))]
    H = int(m["H"])
    return dict(active=m["active"].astype(int), params=params, filters=filters, n_lags=H - 1,
                model=ridge_pipeline(m["lat_mu"], m["lat_sd"], m["W"], m["b"], H, float(m["alpha"])),
                window=int(m["window"]), filter_seconds=time.time() - t0)


def batch_predict(mdl, counts):
    """Stesso decoder su un file intero (in blocco): latenti online, lag, ridge."""
    Y = np.sqrt(np.asarray(counts, float)[:, mdl["active"]])
    X = cg.gpfa_online(Y, mdl["params"], filters=mdl["filters"])       # un solo segmento: il file è continuo
    return mdl["model"].predict(cg.design_matrix("gpfa", X, n_lags=mdl["n_lags"]))


class GPFAOnlineDecoder(BCIDecoder):
    def __init__(self, task_config, model_path, batch_size=1):
        super().__init__(task_config=task_config, batch_size=batch_size)
        self.m = load_model(model_path)
        self.dec = [cg.StreamingClockGPFA(self.m["params"], self.m["model"], variant="gpfa",
                                          filters=self.m["filters"], n_lags=self.m["n_lags"])
                    for _ in range(batch_size)]

    def reset(self, dataset_tags=[""]):
        for d in self.dec:                         # nuovo file: finestra e lag ripartono da zero
            d.reset()

    def on_done(self, dones):
        pass                                       # H1 è continual: l'evaluator non lo chiama

    def predict(self, neural_observations):
        x = np.asarray(neural_observations, dtype=np.float64)
        y = np.sqrt(x[:, self.m["active"]])
        return np.stack([self.dec[i].step(y[i]) for i in range(x.shape[0])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluation", type=str, required=True, choices=["local", "remote"])
    ap.add_argument("--model-path", type=str, default="data/decoder.npz")
    ap.add_argument("--split", type=str, choices=["h1"], default="h1")
    ap.add_argument("--phase", choices=["minival", "test"], default="minival")
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()

    from falcon_challenge.evaluator import FalconEvaluator
    decoder = GPFAOnlineDecoder(FalconConfig(task=FalconTask.h1), args.model_path, batch_size=args.batch_size)
    print(f"filtri causali: W = {decoder.m['window']} bin, calcolati in {decoder.m['filter_seconds']:.1f} s", flush=True)
    evaluator = FalconEvaluator(eval_remote=args.evaluation == "remote", split=args.split)
    out = evaluator.evaluate(decoder, phase=args.phase)
    if out is not None:
        print(out)


if __name__ == "__main__":
    main()

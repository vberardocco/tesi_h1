"""Test locale di Clock + GPFA online come decoder di velocità su FALCON H1, prima di decidere se sottometterlo.

API (controllata leggendo falcon_challenge 1.0.2, interface.py ed evaluator.py): per H1 l'evaluator è "continual"
(self.continual = True per h1, m1, m2) e non chiama mai on_done né observe; trial_change viene letto da load_nwb ma
non arriva al decoder. Il decoder riceve solo reset(dataset_tags) all'inizio di ogni gruppo di file e
predict(conteggi) a ogni bin. Quindi niente orologio: si valutano (a) ridge sui canali e (b) GPFA online.

Fasi (dalla radice del repo):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$HOME/tesi_h1_work/falcon-challenge:src \
      python scripts/evalai_clock_gpfa.py --fase modello|latenti|alpha|fit|minival

  modello  parametri della GPFA congelata del cross-sessione (GPFA_d25_heldin_s0: d = 25, radice dei conteggi dei 170
           canali attivi, 13 file calib held-in) e canali attivi (xs/data.pkl), nessun refit; W = default_window,
           τ di ogni latente -> finestra_tau.csv
  latenti  latenti online ortonormalizzati di ogni file calib held-in e minival, file intero = un segmento (come li
           vede l'evaluator, che serve i file dall'inizio alla fine)
  alpha    ridge sui latenti con lag 0..49 (1000 ms), stessa scelta di α di ridge_h50 (scripts/05_ridge_tune_long.py):
           80/20 per file, z-score per latente sul primo 80%, stima sui bin con eval_mask del primo 80%, R² come FALCON
           (media sui giorni) sui bin con eval_mask dell'ultimo 20%, griglia 10^0..10^6 (13 valori) -> alpha.csv
  fit      ridge finale su tutto il calib held-in con l'α scelto -> models/gpfa25_online_ridge_h50.npz
  minival  evaluator ufficiale di FALCON: (a) models/ridge_h50.npz (deve dare 0,448), (b) wrapper
           evalai/decode_gpfa_online.py con batch 1 e 4; blocco + nostro evaluator; controllo streaming = blocco
           (StreamingClockGPFA bin per bin su una sessione, max |diff| < 1e-9); tabella in results/evalai_clock_gpfa/

Ingressi e cache in ~/tesi_h1_work/evalai_clock_gpfa/. Il registro h1_runs.csv non si tocca. Nessun invio a EvalAI.
"""
import argparse
import importlib.util
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                       # clock_gpfa_online.py sta nella radice del repo
sys.path.insert(0, str(ROOT / "src"))
import clock_gpfa_online as cg                      # noqa: E402
from tesi_h1 import decoding as dec                 # noqa: E402

HOME = Path.home()
RAW = HOME / "000954"
WORK = HOME / "tesi_h1_work" / "evalai_clock_gpfa"
OUT = ROOT / "results" / "evalai_clock_gpfa"
GPFA_PKL = HOME / "tesi_h1_work" / "xs" / "models" / "GPFA_d25_heldin_s0.pkl"
XS_DATA = HOME / "tesi_h1_work" / "xs" / "data.pkl"
RIDGE_H50 = ROOT / "models" / "ridge_h50.npz"
MODEL = ROOT / "models" / "gpfa25_online_ridge_h50.npz"
WRAPPER = ROOT / "evalai" / "decode_gpfa_online.py"
H = 50                                              # storia: 50 bin = 1000 ms (ridge_h50)
ALPHAS = np.logspace(0, 6, 13)                      # griglia di scripts/05_ridge_tune_long.py
BIN_MS = 20.0
SESS_CHECK = "19250108T110520"                      # sessione di riferimento della tesi, per il controllo streaming = blocco
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)


def wrapper():
    spec = importlib.util.spec_from_file_location("decode_gpfa_online", WRAPPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------
# modello: parametri GPFA congelati, canali attivi, finestra, filtri ortonormalizzati
# --------------------------------------------------------------------------------------------
def fase_modello():
    with open(GPFA_PKL, "rb") as f:
        b = pickle.load(f)
    p = b.model.params
    params = dict(C=np.asarray(p["C"], float), d=np.asarray(p["d"], float).ravel(),
                  R=np.diag(np.asarray(p["R"], float)).copy(), gamma=np.asarray(p["gamma"], float).ravel(),
                  eps=np.asarray(p["eps"], float).ravel())
    with open(XS_DATA, "rb") as f:
        active = np.asarray(pickle.load(f)["active"], int)
    assert params["C"].shape == (170, 25) and active.size == 170, (params["C"].shape, active.size)
    _, s, Vt = np.linalg.svd(params["C"], full_matrices=False)
    orth = np.diag(s) @ Vt                          # = cg.orthonormalize: x_orth = orth @ x
    W = cg.default_window(params)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / "gpfa.npz", active=active, orth=orth, window=W, **params)
    tau = cg.tau_from_gamma(params["gamma"], BIN_MS)
    df = pd.DataFrame(dict(latente=np.arange(25), tau_ms=tau)).sort_values("tau_ms")
    df["W_bin"], df["W_ms"] = W, W * BIN_MS
    df["W_3tau_senza_tetto_bin"] = int(np.ceil(3 * tau.max() / BIN_MS))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "finestra_tau.csv", index=False)
    log(f"GPFA {GPFA_PKL.name}: d = {params['C'].shape[1]}, canali {active.size}, sessioni {b.info['sessions']}, "
        f"{b.info['n_windows']} finestre da 1 s")
    log(f"W = {W} bin = {W * BIN_MS:.0f} ms (3·τ_max = {3 * tau.max():.0f} ms senza tetto); "
        f"τ = {np.round(np.sort(tau)).astype(int).tolist()} ms")
    t = time.time()
    cg.causal_gpfa_filters(params, W)
    log(f"filtri causali L = 1..{W}: {time.time() - t:.1f} s")


def carica_gpfa():
    g = np.load(WORK / "gpfa.npz")
    params = {k: g[k] for k in ("C", "d", "R", "gamma", "eps")}
    filters = [np.einsum("ij,kjy->kiy", g["orth"], F) for F in cg.causal_gpfa_filters(params, int(g["window"]))]
    return g["active"].astype(int), params, filters, int(g["window"])


# --------------------------------------------------------------------------------------------
# latenti online di ogni file
# --------------------------------------------------------------------------------------------
def fase_latenti():
    active, params, filters, W = carica_gpfa()
    for split in ("held-in-calib", "held-in-minival"):
        files = dec.load_split(RAW, split)
        out = []
        for f in files:
            X = cg.gpfa_online(np.sqrt(f.counts.astype(float)[:, active]), params, filters=filters)
            out.append(dict(key=f.key, day=f.day, sid=f.path.stem.split("_ses-")[-1], X=X, vel=f.vel, mask=f.mask))
        with open(WORK / f"latenti_{split}.pkl", "wb") as fh:
            pickle.dump(out, fh)
        log(f"{split}: {len(out)} file, {sum(len(o['X']) for o in out)} bin, W = {W}")


def carica_latenti(split):
    with open(WORK / f"latenti_{split}.pkl", "rb") as fh:
        return pickle.load(fh)


def design(X, mu, sd):
    """Lag 0..H-1 dei latenti (zeri prima dell'inizio del file, come add_lags), poi z-score per latente."""
    return (cg.add_lags(X, H - 1) - np.tile(mu, H)) / np.tile(sd, H)


def ridge_stats(files, mu, sd, rows):
    p = 25 * H
    G, g, sx, sy, n = np.zeros((p, p)), np.zeros((p, 7)), np.zeros(p), np.zeros(7), 0
    for f, r in zip(files, rows):
        D, y = design(f["X"], mu, sd)[r], f["vel"][r]
        G += D.T @ D; g += D.T @ y; sx += D.sum(0); sy += y.sum(0); n += len(y)
    mx, my = sx / n, sy / n
    return G - n * np.outer(mx, mx), g - n * np.outer(mx, my), mx, my


def ridge_solve(C, r, mx, my, alphas):
    """Come decoding.RidgeHistory.solve: una scomposizione, poi ogni α (intercetta libera, non penalizzata)."""
    w, V = np.linalg.eigh(C)
    Vr = V.T @ r
    out = {}
    for a in alphas:
        Wr = V @ (Vr / (w + a)[:, None])
        out[a] = (Wr, my - mx @ Wr)
    return out


# --------------------------------------------------------------------------------------------
# alpha: 80/20 per file come ridge_h50
# --------------------------------------------------------------------------------------------
def fase_alpha():
    cal = carica_latenti("held-in-calib")
    cut = [int(0.8 * len(f["X"])) for f in cal]
    tr = [np.r_[np.ones(c, bool), np.zeros(len(f["X"]) - c, bool)] & f["mask"] for f, c in zip(cal, cut)]
    va = [~np.r_[np.ones(c, bool), np.zeros(len(f["X"]) - c, bool)] & f["mask"] for f, c in zip(cal, cut)]
    Xtr = np.concatenate([f["X"][:c] for f, c in zip(cal, cut)])
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sol = ridge_solve(*ridge_stats(cal, mu, sd, tr), ALPHAS)
    Dva = [design(f["X"], mu, sd)[c:] for f, c in zip(cal, cut)]
    righe = []
    for a, (Wr, b) in sol.items():
        preds = [np.r_[np.zeros((c, 7)), D @ Wr + b] for D, c in zip(Dva, cut)]
        r2, per_day, per_dof = dec.evaluate([f["day"] for f in cal], [f["vel"] for f in cal], preds, va)
        righe.append(dict(alpha=a, log10_alpha=np.log10(a), r2_val=r2, **{f"r2_{k}": v for k, v in per_day.items()},
                          **{f"r2_{d}": v for d, v in zip(dec.DOF, per_dof.mean(0))}))
        log(f"α = 10^{np.log10(a):.1f}: R² validazione {r2:.4f}")
    df = pd.DataFrame(righe)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "alpha.csv", index=False)
    best = df.loc[df.r2_val.idxmax()]
    bordo = best.alpha in (ALPHAS.min(), ALPHAS.max())
    log(f"α scelto 10^{best.log10_alpha:.1f} = {best.alpha:g}, R² validazione {best.r2_val:.4f}"
        f"{' (AL BORDO DELLA GRIGLIA)' if bordo else ''}; ridge_h50 sui canali: α 10^4.5, R² 0.3922 (run05/tune_long.log)")


# --------------------------------------------------------------------------------------------
# fit finale su tutto il calib
# --------------------------------------------------------------------------------------------
def fase_fit():
    cal = carica_latenti("held-in-calib")
    al = pd.read_csv(OUT / "alpha.csv")
    best = al.loc[al.r2_val.idxmax()]
    alpha = float(ALPHAS[np.argmin(np.abs(np.log10(ALPHAS) - best.log10_alpha))])
    Xall = np.concatenate([f["X"] for f in cal])
    mu, sd = Xall.mean(0), Xall.std(0)
    (Wr, b), = ridge_solve(*ridge_stats(cal, mu, sd, [f["mask"] for f in cal]), [alpha]).values()
    g = np.load(WORK / "gpfa.npz")
    np.savez(MODEL, active=g["active"], C=g["C"], d=g["d"], R=g["R"], gamma=g["gamma"], eps=g["eps"], orth=g["orth"],
             window=g["window"], lat_mu=mu, lat_sd=sd, W=Wr, b=b, H=H, alpha=alpha, r2_val=float(best.r2_val),
             alphas=ALPHAS, r2_val_grid=al.r2_val.values,
             origine=np.array(f"GPFA {GPFA_PKL.stem} (nessun refit) + ridge H={H}, alpha 80/20 per file come ridge_h50; "
                              f"scripts/evalai_clock_gpfa.py"))
    # controllo: il wrapper riletto dall'npz riproduce il ridge di qui su un file calib
    w = wrapper()
    mdl = w.load_model(MODEL)
    f0 = dec.load_file(RAW / "sub-HumanPitt-held-in-calib" / f"sub-HumanPitt-held-in-calib_ses-{cal[2]['sid']}.nwb")
    assert f0.key == cal[2]["key"], (f0.key, cal[2]["key"])
    p_wr = w.batch_predict(mdl, f0.counts)
    p_qui = design(cal[2]["X"], mu, sd) @ Wr + b
    log(f"salvato {MODEL.relative_to(ROOT)}: α = {alpha:g}, {Wr.shape[0]} pesi × 7; wrapper = fit su {cal[2]['key']}: "
        f"max |diff| {np.abs(p_wr - p_qui).max():.1e}; filtri nel wrapper in {mdl['filter_seconds']:.1f} s")


# --------------------------------------------------------------------------------------------
# minival: evaluator ufficiale, blocco, controllo streaming = blocco, tabella
# --------------------------------------------------------------------------------------------
def valuta_ufficiale(decoder, nome, mv):
    from falcon_challenge.evaluator import FalconEvaluator
    os.environ["EVAL_DATA_PATH"] = str(HOME)                              # -> ~/000954/*minival/*.nwb
    os.environ["PREDICTION_PATH_LOCAL"] = str(WORK / f"pred_{nome}.pkl")
    os.environ["GT_PATH"] = str(WORK / f"gt_{nome}.pkl")
    t = time.time()
    res = FalconEvaluator(eval_remote=False, split="h1", dataloader_workers=0).evaluate(decoder, phase="minival")
    off = res["result"][0]["minival_split_h1"]
    preds = pickle.load(open(WORK / f"pred_{nome}.pkl", "rb"))["h1"]
    stream = {f.key: np.asarray(preds[f.key])[: len(f.counts)] for f in mv}
    log(f"{nome}: evaluator ufficiale {float(off['Held In R2 Mean']):.6f} in {time.time() - t:.0f} s")
    return off, stream


def fase_minival():
    import falcon_challenge
    from importlib.metadata import version
    mv = dec.load_split(RAW, "held-in-minival")
    days = [f.day for f in mv]
    righe, ctrl = [], {}
    log(f"falcon_challenge {version('falcon_challenge')} da {Path(falcon_challenge.__file__).parent}; {len(mv)} file minival")

    # (a) ridge sui canali, il modello di ridge_h50 così com'è
    m = np.load(RIDGE_H50)
    rh = dec.RidgeHistory(int(m["H"])); rh.mu, rh.sd = m["mu"], m["sd"]
    blk_a = {f.key: rh.predict(f.counts, m["W"], m["b"]) for f in mv}
    off_a, st_a = valuta_ufficiale(dec.make_streaming_decoder(RIDGE_H50, batch_size=1), "a_ridge_canali_b1", mv)
    ctrl["a_stream_vs_blocco"] = max(np.abs(st_a[k] - blk_a[k]).max() for k in blk_a)

    # (b) GPFA online + ridge sui latenti, con il wrapper per EvalAI
    w = wrapper()
    from falcon_challenge.config import FalconConfig, FalconTask
    mdl = w.load_model(MODEL)
    blk_b = {f.key: w.batch_predict(mdl, f.counts) for f in mv}
    offs_b = {}
    for B in (1, 4):
        offs_b[B], st = valuta_ufficiale(w.GPFAOnlineDecoder(FalconConfig(task=FalconTask.h1), MODEL, batch_size=B),
                                         f"b_gpfa_online_b{B}", mv)
        ctrl[f"b_stream_b{B}_vs_blocco"] = max(np.abs(st[k] - blk_b[k]).max() for k in blk_b)

    # controllo del punto 4: StreamingClockGPFA bin per bin = versione batch, sulla sessione di riferimento
    f = next(f for f in mv if SESS_CHECK in f.path.stem)
    Y = np.sqrt(f.counts.astype(float)[:, mdl["active"]])
    X = cg.gpfa_online(Y, mdl["params"], filters=mdl["filters"])
    _, pred_batch = cg.evaluate(mdl["model"], "gpfa", X, None, f.vel, n_lags=mdl["n_lags"])
    sc = cg.StreamingClockGPFA(mdl["params"], mdl["model"], variant="gpfa", filters=mdl["filters"], n_lags=mdl["n_lags"])
    pred_stream = np.stack([sc.step(y) for y in Y])
    ctrl["punto4_sessione"] = f"{f.key} ({SESS_CHECK}), {len(Y)} bin"
    ctrl["punto4_max_abs_diff"] = float(np.abs(pred_stream - pred_batch).max())
    ctrl["punto4_ok"] = bool(ctrl["punto4_max_abs_diff"] < 1e-9)
    log(f"punto 4: StreamingClockGPFA bin per bin vs batch su {f.key}: max |diff| {ctrl['punto4_max_abs_diff']:.2e}")

    al = pd.read_csv(OUT / "alpha.csv")
    for nome, blk, off, desc in (
            ("a) ridge sui canali", blk_a, off_a, "176 canali z-scorati, storia 1000 ms, α 10^4.5 (models/ridge_h50.npz)"),
            ("b) GPFA online", blk_b, offs_b[1], f"GPFA d = 25 congelata, 170 canali √, W = {mdl['window']} bin, ridge "
                                                 f"sui latenti 1000 ms, α {float(np.load(MODEL)['alpha']):g}")):
        r2, per_day, per_dof = dec.evaluate(days, [f.vel for f in mv], [blk[f.key] for f in mv], [f.mask for f in mv])
        righe.append(dict(variante=nome, descrizione=desc, r2_minival=float(off["Held In R2 Mean"]),
                          r2_std_giorni=float(off["Held In R2 Std."]), r2_nostro_evaluator_blocco=r2,
                          normalized_latency=float(off["Normalized Latency"]),
                          **{f"r2_{k}": v for k, v in per_day.items()},
                          **{f"r2_{d}": v for d, v in zip(dec.DOF, per_dof.mean(0))}))
    righe[0]["r2_val_calib_80_20"] = 0.3922                                         # run05/tune_long.log
    righe[1]["r2_val_calib_80_20"] = float(np.load(MODEL)["r2_val"])
    righe[1]["r2_minival_batch4"] = float(offs_b[4]["Held In R2 Mean"])
    for v in ("c) orologio + GPFA online", "d) orologio da solo"):
        righe.append(dict(variante=v, descrizione="non valutabile: per H1 l'evaluator non passa i confini dei trial"))
    df = pd.DataFrame(righe)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "tabella.csv", index=False)
    ctrl.update(a_ufficiale=float(off_a["Held In R2 Mean"]), b_ufficiale_b1=float(offs_b[1]["Held In R2 Mean"]),
                b_ufficiale_b4=float(offs_b[4]["Held In R2 Mean"]), filtri_secondi=mdl["filter_seconds"])
    (OUT / "controlli.json").write_text(json.dumps(ctrl, indent=1, ensure_ascii=False) + "\n")

    ft = pd.read_csv(OUT / "finestra_tau.csv")
    gg = sorted(per_day)
    md = ["# Clock + GPFA online come decoder di velocità su FALCON H1 (minival, test locale)", "",
          "R² come l'evaluator ufficiale di FALCON (`Held In R2 Mean`: R² pesato per varianza sui bin con eval_mask, per "
          "giorno, media sui 6 giorni held-in), evaluator di falcon_challenge 1.0.2 in streaming, batch 1. Nessun invio a EvalAI.", "",
          "**API**: per H1 l'evaluator è *continual*: non chiama mai `on_done` né `observe`. Il decoder riceve solo "
          "`reset(dataset_tags)` all'inizio di ogni gruppo di file e `predict(conteggi)` a ogni bin da 20 ms, bin tra i trial "
          "compresi. Niente confini dei trial, quindi c) e d) non si possono valutare.", "",
          f"**GPFA**: GPFA_d25_heldin_s0 del cross-sessione, riusata senza refit (d = 25, √conteggi dei 170 canali attivi, "
          f"13 file calib held-in, stimata sulle finestre da 1 s all'inizio delle fasi di movimento). Latenti online con "
          f"`gpfa_online` e `default_window`: W = {int(ft.W_bin[0])} bin = {int(ft.W_ms[0])} ms (tetto di default_window; "
          f"3·τ_max sarebbe {int(ft.W_3tau_senza_tetto_bin[0])} bin). τ da {ft.tau_ms.min():.0f} a {ft.tau_ms.max():.0f} ms "
          f"(mediana {ft.tau_ms.median():.0f} ms; {(ft.tau_ms > 1000).sum()} latenti oltre 1 s). Latenti ortonormalizzati, "
          f"file intero = un segmento.", "",
          "**Ridge sui latenti**: lag 0..49 (1000 ms), z-score per latente, stima sui bin con eval_mask; α scelto come per "
          "ridge_h50 (80/20 per file, griglia 10^0..10^6).", "",
          "| Variante | R² minival | SD tra giorni | " + " | ".join(gg) + " | R² validazione calib 80/20 |",
          "| --- | --- | --- | " + " | ".join("---" for _ in gg) + " | --- |"]
    for r in righe[:2]:
        md.append(f"| {r['variante']} | **{r['r2_minival']:.4f}** | {r['r2_std_giorni']:.4f} | "
                  + " | ".join(f"{r[f'r2_{k}']:.3f}" for k in gg) + f" | {r['r2_val_calib_80_20']:.4f} |")
    for r in righe[2:]:
        md.append(f"| {r['variante']} | non valutabile | | " + " | ".join("" for _ in gg) + " | |")
    md += ["", "R² per grado di libertà (media sui giorni): " + "; ".join(
        f"{r['variante']}: " + ", ".join(f"{d} {r[f'r2_{d}']:.3f}" for d in dec.DOF) for r in righe[:2]) + ".", "",
           "**Controlli**",
           f"- a) evaluator ufficiale {ctrl['a_ufficiale']:.6f} (atteso 0.448332); streaming − blocco max |diff| "
           f"{ctrl['a_stream_vs_blocco']:.1e}.",
           f"- b) batch 1 {ctrl['b_ufficiale_b1']:.6f}, batch 4 {ctrl['b_ufficiale_b4']:.6f}; wrapper in streaming − blocco "
           f"max |diff| {ctrl['b_stream_b1_vs_blocco']:.1e} (batch 1), {ctrl['b_stream_b4_vs_blocco']:.1e} (batch 4).",
           f"- Punto 4: `StreamingClockGPFA` bin per bin contro la versione batch (`gpfa_online` + `design_matrix` + ridge) "
           f"su {ctrl['punto4_sessione']}: max |diff| {ctrl['punto4_max_abs_diff']:.1e} "
           f"({'< 1e-9, ok' if ctrl['punto4_ok'] else 'NON < 1e-9'}).",
           f"- Filtri causali ricalcolati all'avvio del wrapper in {ctrl['filtri_secondi']:.0f} s."]
    (OUT / "tabella.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", choices=("modello", "latenti", "alpha", "fit", "minival"), required=True)
    {"modello": fase_modello, "latenti": fase_latenti, "alpha": fase_alpha, "fit": fase_fit,
     "minival": fase_minival}[ap.parse_args().fase]()

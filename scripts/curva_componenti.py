"""Curva R² della velocità contro il numero di componenti (minival, evaluator ufficiale di FALCON).

Domanda: lo 0.100 della ridge sui 15 latenti FA (tabella B) contro lo 0.448 della ridge sui canali (ridge_h50) dice che
la velocità non sta nelle direzioni di varianza condivisa massima, o solo che 15 latenti sono troppo pochi?

Pipeline: la stessa dei due numeri di partenza.
- Ridge sui canali (0.448): scripts/05_ridge_tune_long.py (α), scripts/05_ridge_fit_final.py (modello),
  scripts/05_ridge_minival_h50.py (valutazione); codice in src/tesi_h1/decoding.py. Bin di FALCON (load_nwb), 176 canali
  z-scorati con media e sd del calib held-in, storia causale di 50 bin (1000 ms) che scorre per tutto il file, ridge con
  intercetta libera sui bin con eval_mask, α scelto con l'80/20 per file del calib (griglia 1-10^6, 13 valori).
- PCA (questo script): PCA dei canali z-scorati stimata SOLO sui dati di allenamento (tutti i bin, come lo z-score; nella
  scelta di α l'80% di ogni file), prima della storia; punteggi NON standardizzati, poi la stessa storia di 50 bin e la
  stessa ridge. α scelto con la stessa procedura 80/20 per ogni (variante, k), poi modello su tutto il calib; in più α
  fisso 10^4.5 (sensibilità). "top" = le k PC a varianza massima, "bottom" = le k a varianza minima tra le 175 non nulle
  (un canale è muto nel calib). Con k = 175 il modello è esattamente ridge_h50: la ridge non cambia per rotazione e il
  canale muto ha peso 0.
  Ogni modello PCA si riscrive come ridge equivalente sui 176 canali, W_canali = (I_50 ⊗ V_k) W, e si valuta con il
  decoder in streaming di ridge_h50 (decoding.make_streaming_decoder). Le somme X'X della storia delle PC si ricavano
  esattamente da quelle della storia dei canali: una sola passata sui dati per fase.
- FA (questo script): la ricetta del modello congelato FA_d15_heldin_s0 (crosssession.fit_bundle: 170 canali attivi,
  z-score held-in, FA con K fattori, latenti standardizzate, storia di 50 bin che in allenamento riparte a ogni trial,
  α leave-one-day-out sulle held-in), un modello per ogni K; esportato e valutato come in scripts/05_fa_minival.py.
- Valutazione: FalconEvaluator(split="h1"), phase="minival", streaming con batch 4 (il numero riportato); controllo con il
  calcolo in blocco e il nostro evaluator (decoding.evaluate), e con batch 1 per k = 175 e FA K = 15.
Nessuna scelta si fa su minival. Il registro results/h1_runs.csv NON si tocca (richiesta dell'utente del 6/11).

Fasi (--stage): pca, fa, report; facoltativo: channels (ridge su sottoinsiemi casuali di canali), report_channels.
Uscite: results/curva_componenti/ (CSV, figure, log, riassunto); modelli e cache in ~/tesi_h1_work/curva_componenti/.
Ripartenza: le fasi rileggono le somme X'X, le scelte di α e le righe già valutate.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from tesi_h1 import decoding as dec  # noqa: E402

RAW = Path.home() / "000954"
OUT = REPO / "results" / "curva_componenti"
WORK = Path(os.environ.get("CURVA_WORK", Path.home() / "tesi_h1_work" / "curva_componenti"))
CACHE, MODELS = WORK / "cache", WORK / "models"
TMP = Path(os.environ.get("CURVA_TMP", tempfile.mkdtemp()))

H = 50                                     # storia: 50 bin = 1000 ms
C = dec.N_CH                               # 176 canali
ALPHAS = np.logspace(0, 6, 13)             # griglia di scripts/05_ridge_tune_long.py
ALPHA_H50 = 10 ** 4.5                      # α di ridge_h50 (scripts/05_ridge_fit_final.py)
K_PCA = [175, 5, 10, 15, 25, 50, 100, 160]  # 175 = tutte le PC non nulle, per primo: è il controllo contro 0.448
K_FA = [15, 5, 10, 25, 50]                 # 15 per primo: è il controllo contro 0.100
N_CH_SUB, N_DRAWS, SEED_DRAWS = [20, 40, 80, 120, 160], 10, 0
R2_H50, R2_FA15, R2_FALCON_SAMPLE = 0.448332, 0.100056, 0.195
H50_MODEL, FA15_MODEL = REPO / "models/ridge_h50.npz", REPO / "models/fa15_ridge_h50.npz"

assert ALPHAS[9] == ALPHA_H50              # 10^4.5 è nella griglia, identico al bit

for d in (OUT, CACHE, MODELS, TMP):
    d.mkdir(parents=True, exist_ok=True)
_LOG = open(OUT / "run.log", "a")


def out(*a):
    s = f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    _LOG.write(s + "\n")
    _LOG.flush()


# --------------------------------------------------------------------------------------------
# Dati e somme X'X dei canali (come 05_ridge_tune_long.py e 05_ridge_fit_final.py)
# --------------------------------------------------------------------------------------------
def load():
    cal = dec.load_split(RAW, "held-in-calib")
    mv = dec.load_split(RAW, "held-in-minival")
    assert len(cal) == 13 and len(mv) == 13
    return cal, mv


def split_80_20(cal):
    """80% / 20% per file, solo bin con eval_mask (scripts/05_ridge_tune_long.py)."""
    cut = [int(0.8 * len(f.counts)) for f in cal]
    first = [np.r_[np.ones(c, bool), np.zeros(len(f.counts) - c, bool)] for f, c in zip(cal, cut)]
    tr = [r & f.mask for r, f in zip(first, cal)]
    va = [~r & f.mask for r, f in zip(first, cal)]
    return cut, tr, va


def channel_model(stage, cal):
    """RidgeHistory dei canali con le somme X'X. 'tune': z-score sull'80% di ogni file, righe dell'80% con eval_mask;
    'final': z-score su tutto il calib, tutte le righe con eval_mask. Cache in WORK/cache."""
    f_xtx, f_rest = CACHE / f"chan_{stage}_XtX.npy", CACHE / f"chan_{stage}_rest.npz"
    m = dec.RidgeHistory(H)
    if f_xtx.exists() and f_rest.exists():
        r = np.load(f_rest)
        m.mu, m.sd = r["mu"], r["sd"]
        m.stats = dict(XtX=np.load(f_xtx, mmap_mode="r"), Xty=r["Xty"], sx=r["sx"], sy=r["sy"], n=int(r["n"]))
        out(f"somme X'X dei canali ({stage}) rilette dalla cache")
        return m
    t0 = time.time()
    if stage == "tune":
        cut, tr, _ = split_80_20(cal)
        m.fit_scaler([f.counts[:c] for f, c in zip(cal, cut)])
        m.accumulate([f.counts for f in cal], [f.vel for f in cal], tr)
    else:
        m.fit_scaler([f.counts for f in cal])
        m.accumulate([f.counts for f in cal], [f.vel for f in cal], [f.mask for f in cal])
    s = m.stats
    tmp = f_xtx.with_name(f_xtx.stem + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, s["XtX"])
    os.replace(tmp, f_xtx)
    np.savez(f_rest, mu=m.mu, sd=m.sd, Xty=s["Xty"], sx=s["sx"], sy=s["sy"], n=s["n"])
    out(f"somme X'X dei canali ({stage}): {s['n']} bin, {C * H} colonne, {time.time() - t0:.0f} s")
    del m, s
    return channel_model(stage, cal)          # riletta dal disco senza tenerla in RAM (il Mac ha 8 GB)


# --------------------------------------------------------------------------------------------
# PCA e ridge nella base delle PC
# --------------------------------------------------------------------------------------------
def pca(m, counts_list):
    """PCA dei canali z-scorati (z-score di m) sui bin dati: autovalori decrescenti, autovettori, n. di PC non nulle."""
    Z = np.concatenate([m.z(c) for c in counts_list]).astype(np.float64)
    Z -= Z.mean(0)
    w, V = np.linalg.eigh(Z.T @ Z / len(Z))
    w, V = w[::-1].copy(), V[:, ::-1].copy()
    return w, V, int((w > 1e-8 * w[0]).sum())


def basis(V, nn, variant, k):
    """Le k PC "top" (varianza massima) o "bottom" (varianza minima tra le nn non nulle): matrice 176 × k."""
    idx = np.arange(k) if variant == "top" else np.arange(nn - k, nn)
    return V[:, idx]


def stats_in_basis(s, B):
    """Somme X'X della storia di Z @ B (B: 176 × k) ricavate esattamente da quelle della storia di Z.
    Colonne nell'ordine di decoding.lagged: prima il ritardo, poi la colonna."""
    k = B.shape[1]
    G = s["XtX"]
    XtX = np.empty((H * k, H * k))
    for j in range(H):
        L = B.T @ G[j * C:(j + 1) * C]                                  # k × (H·176)
        XtX[j * k:(j + 1) * k] = (L.reshape(k, H, C) @ B).reshape(k, H * k)
    Xty = np.einsum("jcy,cs->jsy", s["Xty"].reshape(H, C, 7), B).reshape(H * k, 7)
    sx = (s["sx"].reshape(H, C) @ B).reshape(H * k)
    return dict(XtX=XtX, Xty=Xty, sx=sx, sy=s["sy"], n=s["n"])


def stats_subset(s, cols):
    """Somme X'X per un sottoinsieme di colonne (sottoinsiemi di canali)."""
    return dict(XtX=s["XtX"][np.ix_(cols, cols)], Xty=s["Xty"][cols], sx=s["sx"][cols], sy=s["sy"], n=s["n"])


def ridge(stats, alphas):
    """La ridge di decoding.RidgeHistory.solve (intercetta libera, X centrata), per ogni α, con una risoluzione di
    Cholesky al posto della scomposizione in autovalori: stessa soluzione (differenza ~1e-14 nella prova sintetica),
    ma la scomposizione di una matrice 8000 × 8000 con 8 GB di RAM finiva nello swap (19 min invece di ~1.5).
    ATTENZIONE: modifica stats["XtX"] sul posto (le somme passate qui sono copie che non servono più)."""
    from scipy.linalg import solve
    n = stats["n"]
    mx, my = stats["sx"] / n, stats["sy"] / n
    Cc = stats["XtX"]
    for i in range(0, len(Cc), 1000):                                    # Cc -= n·mx·mxᵀ a blocchi (meno memoria)
        Cc[i:i + 1000] -= n * np.outer(mx[i:i + 1000], mx)
    r = stats["Xty"] - n * np.outer(mx, my)
    out_ = {}
    for a in alphas:
        A = Cc.copy()
        A[np.diag_indices_from(A)] += a
        W = solve(A, r, assume_a="pos", overwrite_a=True, check_finite=False)
        del A
        out_[float(a)] = (W, my - mx @ W)
    return out_


def to_channels(W, B):
    """Pesi sulla storia delle PC (H·k × 7) -> pesi equivalenti sulla storia dei 176 canali (H·176 × 7)."""
    k = B.shape[1]
    return np.einsum("cs,jsy->jcy", B, W.reshape(H, k, 7)).reshape(H * C, 7)


def z_files(m, cal):
    """Canali z-scorati (z-score di m) di ogni file del calib."""
    return [m.z(f.counts).astype(np.float64) for f in cal]


def predict_from(z, W, b, start):
    """= decoding.lagged(z, H)[start:] @ W + b, senza costruire la matrice della storia (somma sui ritardi)."""
    n = len(z)
    P = np.tile(b, (n - start, 1))
    for j in range(H):
        a = max(start, j)                                               # prima riga t con t - j >= 0
        if a < n:
            P[a - start:] += z[a - j:n - j] @ W[j * C:(j + 1) * C]
    return P


def val_r2(sol_ch, zs, cal, cut, va):
    """{α: (W_canali, b)} -> {α: R² sul 20% di validazione del calib} (come 05_ridge_tune_long.py: la storia dei bin
    di validazione comprende i bin prima del taglio)."""
    al = list(sol_ch)
    Wall = np.hstack([sol_ch[a][0] for a in al])
    ball = np.concatenate([sol_ch[a][1] for a in al])
    P = [predict_from(z, Wall, ball, c) for z, c in zip(zs, cut)]
    res = {}
    for i, a in enumerate(al):
        preds = [np.r_[np.zeros((c, 7)), p[:, 7 * i:7 * (i + 1)]] for p, c in zip(P, cut)]
        res[float(a)] = dec.evaluate([f.day for f in cal], [f.vel for f in cal], preds, va)[0]
    return res


# --------------------------------------------------------------------------------------------
# Evaluator ufficiale di FALCON (come 05_ridge_minival_h50.py e 05_fa_minival.py)
# --------------------------------------------------------------------------------------------
def falcon_eval(decoder, mv, tag):
    from falcon_challenge.evaluator import FalconEvaluator
    os.environ["EVAL_DATA_PATH"] = str(Path.home())                  # -> ~/000954/*minival/*.nwb
    pred_p, gt_p = TMP / f"pred_{tag}.pkl", TMP / f"gt_{tag}.pkl"
    os.environ["PREDICTION_PATH_LOCAL"] = str(pred_p)
    os.environ["GT_PATH"] = str(gt_p)
    ev = FalconEvaluator(eval_remote=False, split="h1", dataloader_workers=0)
    r = ev.evaluate(decoder, phase="minival")
    off = r["result"][0]["minival_split_h1"]
    with open(pred_p, "rb") as fh:
        preds = pickle.load(fh)["h1"]
    stream = {f.key: np.asarray(preds[f.key])[: len(f.counts)] for f in mv}   # batch allungati al file più lungo
    for p in (pred_p, gt_p):
        p.unlink(missing_ok=True)
    return float(off["Held In R2 Mean"]), float(off["Held In R2 Std."]), stream


def evaluate_model(name, block, make_decoder, mv, batches=(4,)):
    """R² ufficiale (streaming, batch 4) con il controllo contro il calcolo in blocco."""
    r2_b = dec.evaluate([f.day for f in mv], [f.vel for f in mv], [block[f.key] for f in mv], [f.mask for f in mv])[0]
    res = dict(r2_block=r2_b)
    for bs in batches:
        r2, sd, stream = falcon_eval(make_decoder(bs), mv, f"{name.replace(' ', '_')}_b{bs}")
        dmax = max(np.abs(stream[f.key] - block[f.key]).max() for f in mv)
        ok = round(r2, 4) == round(r2_b, 4) and dmax < 1e-4
        out(f"  {name}: FALCON batch {bs} R² {r2:.6f} (SD giorni {sd:.4f}); blocco {r2_b:.6f}; "
            f"diff. max predizioni {dmax:.1e}; {'coincidono' if ok else 'NON COINCIDONO'}")
        assert ok, "streaming e blocco non coincidono"
        if bs == 4:
            res.update(r2=r2, r2_sd_days=sd, stream_block_maxdiff=float(dmax))
        else:
            res[f"r2_batch{bs}"] = r2
    return res


# --------------------------------------------------------------------------------------------
# Righe dei risultati (una riga per modello valutato), per la ripartenza
# --------------------------------------------------------------------------------------------
def rows(stage):
    p = WORK / f"rows_{stage}.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def add_row(stage, row):
    with open(WORK / f"rows_{stage}.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")


def is_done(stage, **key):
    return any(all(r.get(a) == b for a, b in key.items()) for r in rows(stage))


# --------------------------------------------------------------------------------------------
# Fase pca
# --------------------------------------------------------------------------------------------
def stage_pca():
    t_all = time.time()
    cal, mv = load()
    cut, tr, va = split_80_20(cal)
    tune_file = WORK / "tune_pca.json"
    tune = json.loads(tune_file.read_text()) if tune_file.exists() else {}
    todo = [(v, k) for k in K_PCA for v in ("top", "bottom") if f"{v}_{k}" not in tune]
    if todo:
        out("=" * 100)
        out("PCA, scelta di α (80/20 per file del calib, come 05_ridge_tune_long.py)")
        m = channel_model("tune", cal)
        w, V, nn = pca(m, [f.counts[:c] for f, c in zip(cal, cut)])
        out(f"PCA sull'80% di ogni file: {nn} PC non nulle su {C}")
        assert nn == max(K_PCA)
        zs = z_files(m, cal)
        for variant, k in todo:
            t0 = time.time()
            B = basis(V, nn, variant, k)
            sol = ridge(stats_in_basis(m.stats, B), ALPHAS)
            cv = val_r2({a: (to_channels(W, B), b) for a, (W, b) in sol.items()}, zs, cal, cut, va)
            best = max(cv, key=cv.get)
            tune[f"{variant}_{k}"] = dict(alpha=best, val_r2=cv[best], at_edge=best in (ALPHAS[0], ALPHAS[-1]),
                                          cv={f"{a:.6g}": v for a, v in cv.items()})
            out(f"  {variant:6s} k = {k:3d}: α = {best:9.1f}{' (AL BORDO)' if tune[f'{variant}_{k}']['at_edge'] else ''}"
                f"  R² validazione {cv[best]:.4f}   (α 10^4.5: {cv[float(ALPHA_H50)]:.4f})  {time.time() - t0:.0f} s")
            tune_file.write_text(json.dumps(tune, indent=1))
        del zs, m
    t175 = tune[f"top_{max(K_PCA)}"]
    out(f"controllo: top k = {max(K_PCA)} sceglie α = {t175['alpha']:.1f} (ridge_h50: {ALPHA_H50:.1f}), "
        f"R² validazione {t175['val_r2']:.4f} (05_ridge_tune_long.py, H = 50: 0.3922)")

    out("=" * 100)
    out("PCA, modelli su tutto il calib e valutazione su minival")
    m = channel_model("final", cal)
    h50 = np.load(H50_MODEL)
    assert np.array_equal(m.mu, h50["mu"]) and np.array_equal(m.sd, h50["sd"]), "z-score diverso da ridge_h50"
    w, V, nn = pca(m, [f.counts for f in cal])
    out(f"PCA su tutto il calib: {nn} PC non nulle; varianza delle prime 5: {np.round(w[:5], 3)}, "
        f"delle ultime 5 non nulle: {np.round(w[nn - 5:nn], 3)}")
    np.savez(WORK / "pca_final.npz", w=w, V=V, nn=nn)
    rh = dec.RidgeHistory(H)
    rh.mu, rh.sd = m.mu, m.sd
    for k in K_PCA:
        for variant in ("top", "bottom"):
            method = f"PCA_{variant}"
            modes = [md for md in ("tuned", "fixed") if not is_done("pca", method=method, k=k, alpha_mode=md)]
            if not modes:
                continue
            t0 = time.time()
            tk = tune[f"{variant}_{k}"]
            B = basis(V, nn, variant, k)
            alphas = {"tuned": tk["alpha"], "fixed": ALPHA_H50}
            sol = ridge(stats_in_basis(m.stats, B), sorted({alphas[md] for md in modes}))
            frac = float((w[:k] if variant == "top" else w[nn - k:nn]).sum() / w.sum())
            for md in modes:
                a = alphas[md]
                W, b = to_channels(sol[a][0], B), sol[a][1]
                path = MODELS / f"pca_{variant}_k{k}_{md}.npz"
                dec.save_model(path, W, b, m.mu, m.sd, H)
                block = {f.key: rh.predict(f.counts, W, b) for f in mv}
                batches = (4, 1) if (k == nn and md == "tuned") else (4,)
                res = evaluate_model(f"{method} k={k} α={a:g}", block,
                                     lambda bs, p=path: dec.make_streaming_decoder(p, batch_size=bs), mv, batches)
                row = dict(method=method, k=k, alpha_mode=md, alpha=a,
                           alpha_at_edge=bool(tk["at_edge"]) if md == "tuned" else False,
                           val_r2_calib=tk["val_r2"] if md == "tuned" else tk["cv"][f"{ALPHA_H50:.6g}"],
                           var_frac=frac, n_features=H * k, **res)
                if k == nn and md == "tuned":
                    row["maxdiff_W_vs_ridge_h50"] = float(np.abs(W - h50["W"]).max())
                    row["maxdiff_b_vs_ridge_h50"] = float(np.abs(b - h50["b"]).max())
                    out(f"  controllo k = {nn} ({variant}): pesi equivalenti sui canali contro ridge_h50, diff. max "
                        f"W {row['maxdiff_W_vs_ridge_h50']:.1e}, b {row['maxdiff_b_vs_ridge_h50']:.1e} "
                        f"(|W| max {np.abs(h50['W']).max():.1e}); R² {res['r2']:.6f} contro {R2_H50}")
                add_row("pca", row)
                if k == nn and md == "tuned" and abs(res["r2"] - R2_H50) > 0.02:
                    out(f"STOP: con k = {nn} R² {res['r2']:.4f}, lontano da {R2_H50} più di 0.02")
                    sys.exit(2)
            out(f"  {method} k = {k}: {time.time() - t0:.0f} s")
    out(f"fase pca finita in {(time.time() - t_all) / 60:.1f} min")


# --------------------------------------------------------------------------------------------
# Fase fa
# --------------------------------------------------------------------------------------------
def stage_fa():
    t_all = time.time()
    from tesi_h1 import crosssession as xs
    from tesi_h1 import fa_decoder as fd
    _, mv = load()
    out("=" * 100)
    out("FA: la ricetta di FA_d15_heldin_s0 (crosssession.fit_bundle) per ogni K, valutazione come 05_fa_minival.py")
    data = xs.load_data()                         # sola lettura: ~/tesi_h1_work/xs/data.pkl
    frozen_bundle = xs.bundle_path("FA", 0, "heldin", 15)
    xs.XS = WORK / "xs"                           # i bundle nuovi vanno qui, non in ~/tesi_h1_work/xs/models
    for k in K_FA:
        if is_done("fa", method="FA_top", k=k):
            continue
        t0 = time.time()
        b = xs.fit_bundle("FA", 0, xs.heldin(data), "heldin", use_cache=True, dim=k)
        path = MODELS / f"fa_k{k}.npz"
        fd.export(b, data["active"], path)
        fm = fd.FALatentRidge(path)
        block = {f.key: fm.predict(f.counts) for f in mv}
        res = evaluate_model(f"FA K={k}", block, lambda bs, p=path: fd.make_streaming_decoder(p, batch_size=bs), mv,
                             (4, 1) if k == 15 else (4,))
        L = b.model.fa.components_                 # K × 170, sui canali z-scorati (varianza totale = 170)
        row = dict(method="FA_top", k=k, alpha_mode="lodo", alpha=float(b.readout.alpha),
                   alpha_at_edge=bool(b.readout.alpha_at_edge), val_r2_calib=float(b.info["lodo_r2"]),
                   var_frac=float((L ** 2).sum() / L.shape[1]), n_features=H * k, **res)
        if k == 15:
            fz, nw = np.load(FA15_MODEL), np.load(path)
            assert sorted(fz.files) == sorted(nw.files)
            row["maxdiff_vs_frozen_npz"] = float(max(np.abs(fz[a].astype(float) - nw[a].astype(float)).max()
                                                     for a in fz.files))
            with open(frozen_bundle, "rb") as fh:
                b0 = pickle.load(fh)
            row["maxdiff_loadings_vs_frozen"] = float(np.abs(b0.model.fa.components_ - L).max())
            out(f"  controllo K = 15: rifatto contro congelato, diff. max npz {row['maxdiff_vs_frozen_npz']:.1e}, "
                f"loading {row['maxdiff_loadings_vs_frozen']:.1e}; α {row['alpha']:g} (congelato {b0.readout.alpha:g})")
            fzm = fd.FALatentRidge(FA15_MODEL)
            r0 = evaluate_model("FA K=15 congelato (models/fa15_ridge_h50.npz)", {f.key: fzm.predict(f.counts) for f in mv},
                                lambda bs: fd.make_streaming_decoder(FA15_MODEL, batch_size=bs), mv)
            row["r2_frozen_model"] = r0["r2"]
        add_row("fa", row)
        out(f"  FA K = {k}: α {row['alpha']:g}{' (AL BORDO)' if row['alpha_at_edge'] else ''}, R² LODO held-in "
            f"{row['val_r2_calib']:.4f}, minival {row['r2']:.4f}, {time.time() - t0:.0f} s")
    out(f"fase fa finita in {(time.time() - t_all) / 60:.1f} min")


# --------------------------------------------------------------------------------------------
# Fase channels (facoltativa): ridge su sottoinsiemi casuali di canali
# --------------------------------------------------------------------------------------------
def channel_draws():
    rng = np.random.default_rng(SEED_DRAWS)
    return [(n, d, np.sort(rng.choice(C, n, replace=False))) for n in N_CH_SUB for d in range(N_DRAWS)]


def cols_of(S):
    return (np.arange(H)[:, None] * C + np.asarray(S)[None, :]).ravel()   # ordine di decoding.lagged


def stage_channels():
    t_all = time.time()
    cal, mv = load()
    cut, tr, va = split_80_20(cal)
    draws = channel_draws()
    tune_file = WORK / "tune_channels.json"
    tune = json.loads(tune_file.read_text()) if tune_file.exists() else {}
    todo = [(n, d, S) for n, d, S in draws if f"{n}_{d}" not in tune]
    if todo:
        out("=" * 100)
        out("Sottoinsiemi di canali, scelta di α (80/20 per file del calib)")
        m = channel_model("tune", cal)
        zs = z_files(m, cal)
        for n, d, S in todo:
            t0 = time.time()
            cols = cols_of(S)
            sol = ridge(stats_subset(m.stats, cols), ALPHAS)
            sol_ch = {}
            for a, (W, b) in sol.items():
                Wc = np.zeros((H * C, 7))
                Wc[cols] = W
                sol_ch[a] = (Wc, b)
            cv = val_r2(sol_ch, zs, cal, cut, va)
            best = max(cv, key=cv.get)
            tune[f"{n}_{d}"] = dict(alpha=best, val_r2=cv[best], at_edge=best in (ALPHAS[0], ALPHAS[-1]),
                                    channels=S.tolist())
            out(f"  {n:3d} canali, estrazione {d}: α = {best:9.1f}  R² validazione {cv[best]:.4f}  {time.time() - t0:.0f} s")
            tune_file.write_text(json.dumps(tune, indent=1))
        del zs, m
    out("=" * 100)
    out("Sottoinsiemi di canali, modelli su tutto il calib e valutazione su minival")
    m = channel_model("final", cal)
    rh = dec.RidgeHistory(H)
    rh.mu, rh.sd = m.mu, m.sd
    for n, d, S in draws:
        if is_done("channels", n_channels=n, draw=d):
            continue
        tk = tune[f"{n}_{d}"]
        assert tk["channels"] == S.tolist()
        cols = cols_of(S)
        W, b = ridge(stats_subset(m.stats, cols), [tk["alpha"]])[float(tk["alpha"])]
        Wc = np.zeros((H * C, 7))
        Wc[cols] = W
        path = MODELS / f"chan_n{n}_d{d}.npz"
        dec.save_model(path, Wc, b, m.mu, m.sd, H)
        block = {f.key: rh.predict(f.counts, Wc, b) for f in mv}
        res = evaluate_model(f"{n} canali estr. {d}", block,
                             lambda bs, p=path: dec.make_streaming_decoder(p, batch_size=bs), mv)
        add_row("channels", dict(n_channels=n, draw=d, alpha=tk["alpha"], alpha_at_edge=bool(tk["at_edge"]),
                                 val_r2_calib=tk["val_r2"], channels=" ".join(map(str, S)), **res))
    out(f"fase channels finita in {(time.time() - t_all) / 60:.1f} min")


# --------------------------------------------------------------------------------------------
# Report: CSV, controlli, figura, riassunto
# --------------------------------------------------------------------------------------------
def _fig_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "pdf.fonttype": 42,
                         "svg.fonttype": "none"})
    return plt


def k_half(df_top, target):
    """Primo k "top" con R² ≥ target, e stima per interpolazione lineare in log k tra i due punti che lo racchiudono."""
    d = df_top.sort_values("k")
    ks, rs = d.k.to_numpy(), d.r2.to_numpy()
    above = np.flatnonzero(rs >= target)
    if not len(above):
        return None, None
    i = above[0]
    if i == 0:
        return int(ks[0]), float(ks[0])
    lk = np.interp(target, [rs[i - 1], rs[i]], np.log([ks[i - 1], ks[i]]))
    return int(ks[i]), float(np.exp(lk))


def stage_report():
    import pandas as pd
    from tesi_h1 import palette as pal
    df = pd.DataFrame(rows("pca") + rows("fa"))
    order = {"PCA_top": 0, "PCA_bottom": 1, "FA_top": 2}
    df = df.sort_values(["method", "k"], key=lambda s: s.map(order) if s.name == "method" else s)
    main = df[df.alpha_mode != "fixed"].copy()
    main["alpha_selection"] = main.alpha_mode.map({"tuned": "80/20 calib (as ridge_h50)",
                                                   "lodo": "leave-one-day-out held-in (as FA_d15)"})
    cols = ["method", "k", "r2", "r2_sd_days", "var_frac", "alpha", "alpha_selection", "alpha_at_edge",
            "val_r2_calib", "r2_block", "n_features"]
    main[cols].to_csv(OUT / "r2_vs_components.csv", index=False, float_format="%.6g")
    fixed = df[df.alpha_mode == "fixed"]
    fixed[["method", "k", "r2", "r2_sd_days", "alpha", "val_r2_calib"]].to_csv(
        OUT / "r2_vs_components_fixed_alpha.csv", index=False, float_format="%.6g")
    pf = np.load(WORK / "pca_final.npz")
    w, nn = pf["w"], int(pf["nn"])
    vf = pd.DataFrame(dict(k=K_PCA, var_frac_top=[w[:k].sum() / w.sum() for k in K_PCA],
                           var_frac_bottom=[w[nn - k:nn].sum() / w.sum() for k in K_PCA])).sort_values("k")
    vf.to_csv(OUT / "pca_variance_fractions.csv", index=False, float_format="%.6g")

    get = lambda meth, k, col="r2": float(main[(main.method == meth) & (main.k == k)][col].iloc[0])  # noqa: E731
    top = main[main.method == "PCA_top"].sort_values("k")
    bot = main[main.method == "PCA_bottom"].sort_values("k")
    fa = main[main.method == "FA_top"].sort_values("k")
    r175t, r175b, rfa15 = get("PCA_top", nn), get("PCA_bottom", nn), get("FA_top", 15)
    row175 = main[(main.method == "PCA_top") & (main.k == nn)].iloc[0]
    rowfa = main[(main.method == "FA_top") & (main.k == 15)].index[0]
    fa_raw = pd.DataFrame(rows("fa")).set_index("k").loc[15]
    pca_raw = pd.DataFrame(rows("pca"))
    p175 = pca_raw[(pca_raw.method == "PCA_top") & (pca_raw.k == nn) & (pca_raw.alpha_mode == "tuned")].iloc[0]
    dtop = np.diff(top.r2.to_numpy())
    chk = [
        "# Controlli",
        "",
        f"1. k = {nn} (tutte le PC non nulle; i canali sono 176, uno è muto nel calib): top {r175t:.6f}, bottom "
        f"{r175b:.6f}, |differenza| {abs(r175t - r175b):.1e}. α scelto: top {get('PCA_top', nn, 'alpha'):g}, bottom "
        f"{get('PCA_bottom', nn, 'alpha'):g}.",
        f"2. k = {nn} contro ridge_h50 (0.448332): {r175t:.6f}, differenza {r175t - R2_H50:+.1e}; pesi equivalenti sui "
        f"canali contro models/ridge_h50.npz: diff. max W {p175['maxdiff_W_vs_ridge_h50']:.1e}, b "
        f"{p175['maxdiff_b_vs_ridge_h50']:.1e}; batch 1 {p175['r2_batch1']:.6f}. R² validazione 80/20 "
        f"{row175.val_r2_calib:.4f} (05_ridge_tune_long.py: 0.3922).",
        f"3. FA K = 15 rifatta con la ricetta: {rfa15:.6f}; modello congelato models/fa15_ridge_h50.npz valutato ora: "
        f"{fa_raw['r2_frozen_model']:.6f} (tabella B: 0.100056); diff. max rifatto - congelato: npz "
        f"{fa_raw['maxdiff_vs_frozen_npz']:.1e}, loading {fa_raw['maxdiff_loadings_vs_frozen']:.1e}.",
        f"4. Curva top, incrementi tra k consecutivi ({', '.join(f'{a}→{b}' for a, b in zip(top.k[:-1], top.k[1:]))}): "
        f"{', '.join(f'{x:+.4f}' for x in dtop)}; "
        + ("monotona crescente." if (dtop > 0).all() else
           f"non monotona: calo massimo {dtop.min():+.4f}."),
        f"5. Ogni modello: streaming batch 4 = blocco alla 4a cifra; diff. max delle predizioni "
        f"{main.stream_block_maxdiff.max():.1e} (tutti i modelli).",
        f"6. α al bordo della griglia: "
        + (", ".join(f"{r.method} k={r.k} (α {r.alpha:g})" for r in main[main.alpha_at_edge.astype(bool)].itertuples())
           or "nessuno") + ".",
        "",
        "Nota: indice di riga della FA K = 15 nel CSV: %d." % rowfa,
    ]
    (OUT / "checks.md").write_text("\n".join(chk[:-2]) + "\n")
    for line in chk[:-2]:
        out(line)

    # ---- figura
    plt = _fig_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    pal.style_axes(ax)
    cP, cF = pal.color("PCA"), pal.color("FA")
    ax.plot(top.k, top.r2, color=cP, lw=2, marker="o", ms=6, label="PCA, top-k components (largest variance)",
            zorder=3)
    ax.plot(bot.k, bot.r2, color=cP, lw=2, ls=(0, (4, 2)), marker="o", ms=6, mfc="white", mew=1.6,
            label="PCA, bottom-k components (smallest variance)", zorder=3)
    ax.plot(fa.k, fa.r2, color=cF, lw=2, marker="s", ms=6, label="FA, k factors", zorder=3)
    for y, txt in ((R2_H50, f"ridge on all channels ({R2_H50:.3f})"),
                   (R2_FALCON_SAMPLE, f"FALCON example decoder ({R2_FALCON_SAMPLE:.3f})")):
        ax.axhline(y, color=pal.NEUTRAL, lw=1.2, ls=(0, (5, 3)), zorder=2)
        ax.text(4.3, y + 0.006, txt, color=pal.INK2, fontsize=8, va="bottom", ha="left")
    ax.set_xscale("log")
    ticks = [5, 10, 15, 25, 50, 100, nn]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(4.2, 215)
    ax.set_ylim(min(0.0, float(main.r2.min()) - 0.02), 0.5)
    ax.set_xlabel("Number of components (log scale)", color=pal.INK)
    ax.set_ylabel("Velocity R² (minival)", color=pal.INK)
    ax.set_title("Velocity R² vs number of components (minival, FALCON evaluator)", color=pal.INK, loc="left")
    leg = ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.95, edgecolor=pal.GRID)
    for t in leg.get_texts():
        t.set_color(pal.INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"r2_vs_components.{ext}", dpi=300)
    plt.close(fig)

    # ---- riassunto
    half = R2_H50 / 2
    k_first, k_interp = k_half(top, half)
    small = [k for k in sorted(top.k) if k <= 25]
    cmp_small = ", ".join(f"k={k}: top {get('PCA_top', k):.3f} / bottom {get('PCA_bottom', k):.3f}" for k in small)
    bottom_wins = [k for k in sorted(top.k) if get("PCA_bottom", k) > get("PCA_top", k)]
    summ = {"k_half_first": k_first, "k_half_interp": k_interp, "bottom_wins_at": bottom_wins, "cmp_small": cmp_small,
            "fa_vs_top": {int(k): (get("FA_top", k), get("PCA_top", k)) for k in K_FA}}
    (OUT / "summary_numbers.json").write_text(json.dumps(summ, indent=1))
    out(f"metà di 0.448 ({half:.3f}): primo k top che la supera {k_first}, interpolato in log k ≈ {k_interp:.1f}")
    out(f"top contro bottom per k piccoli: {cmp_small}; bottom > top per k = {bottom_wins}")
    out("FA contro PCA top: " + ", ".join(f"K={k}: FA {a:.3f} / PCA {b:.3f}" for k, (a, b) in summ["fa_vs_top"].items()))


def stage_report_channels():
    import pandas as pd
    from tesi_h1 import palette as pal
    d = pd.DataFrame(rows("channels")).sort_values(["n_channels", "draw"])
    d[["n_channels", "draw", "r2", "r2_sd_days", "alpha", "alpha_at_edge", "val_r2_calib", "r2_block",
       "channels"]].to_csv(OUT / "r2_vs_channels_draws.csv", index=False, float_format="%.6g")
    g = d.groupby("n_channels").r2.agg(r2_mean="mean", r2_std=lambda x: x.std(ddof=1), n_draws="count").reset_index()
    full = pd.DataFrame(dict(n_channels=[C], r2_mean=[R2_H50], r2_std=[np.nan], n_draws=[1]))
    g = pd.concat([g, full], ignore_index=True)
    g.to_csv(OUT / "r2_vs_channels.csv", index=False, float_format="%.6g")
    for r in g.itertuples():
        out(f"  {r.n_channels:3d} canali: R² {r.r2_mean:.4f} ± {r.r2_std:.4f} (n = {r.n_draws})")
    plt = _fig_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    pal.style_axes(ax)
    c = pal.color("ridge_channels")
    jit = (d.draw - (N_DRAWS - 1) / 2) * 0.6
    ax.scatter(d.n_channels + jit, d.r2, s=12, color=c, alpha=0.35, lw=0, zorder=2, label="single random draw")
    gs = g[g.n_channels < C]
    ax.errorbar(gs.n_channels, gs.r2_mean, yerr=gs.r2_std, color=c, lw=2, marker="o", ms=6, capsize=3, zorder=3,
                label=f"mean ± SD over {N_DRAWS} draws")
    ax.plot([C], [R2_H50], marker="D", ms=7, color=c, mfc="white", mew=1.6, ls="none", zorder=3,
            label=f"all {C} channels (ridge_h50, {R2_H50:.3f})")
    ax.axhline(R2_FALCON_SAMPLE, color=pal.NEUTRAL, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(183, R2_FALCON_SAMPLE + 0.006, f"FALCON example decoder ({R2_FALCON_SAMPLE:.3f})", color=pal.INK2,
            fontsize=8, ha="right")
    ax.set_xticks(N_CH_SUB + [C])
    ax.set_xlim(0, 186)
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("Number of channels (random subsets)", color=pal.INK)
    ax.set_ylabel("Velocity R² (minival)", color=pal.INK)
    ax.set_title("Velocity R² vs number of channels (minival, FALCON evaluator)", color=pal.INK, loc="left")
    leg = ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.95, edgecolor=pal.GRID)
    for t in leg.get_texts():
        t.set_color(pal.INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"r2_vs_channels.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pca", "fa", "report", "channels", "report_channels"])
    stage = ap.parse_args().stage
    out(f"##### fase {stage}, {time.strftime('%Y-%m-%d %H:%M')}, file temporanei in {TMP}")
    {"pca": stage_pca, "fa": stage_fa, "report": stage_report, "channels": stage_channels,
     "report_channels": stage_report_channels}[stage]()

"""Canali contro sottospazio: parti A, B e C di docs/canali_sottospazio/regole.md (commit c20247d).

A  profili per fase di 43 blocchi da 3 trial (S3-S12) con la FA K = 15 stimata su S0-S2; r di Pearson per segnale
   (canali, direzioni FA, basi casuali), tetto sulle coppie della stessa sessione, D, bootstrap sui giorni, caso, Mantel.
B  pendenza coi giorni di R²(metodo) − R²(ridge_channels) sulle held-out, dal registro (nessun calcolo nuovo).
C  CCA validata sulle fasi tra i profili FA dei blocchi (descrittiva).
Uscite in RESULTS/canali_sottospazio/ (pairs.csv, tabelle, figura, report.md, meta.json); registro esperimento
canali_sottospazio.

Uso: python scripts/cs_stability.py
"""
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tesi_h1 import canali_sottospazio as cs  # noqa: E402
from tesi_h1 import crosssession as xs  # noqa: E402
from tesi_h1 import io  # noqa: E402
from tesi_h1 import palette as pal  # noqa: E402
from tesi_h1 import results as res  # noqa: E402
from tesi_h1 import stability as st  # noqa: E402

OUT = res.RESULTS / "canali_sottospazio"
MODEL_DAYS = ("S0", "S1", "S2")
BLOCK = 3
RUN_KEYS = dict(esperimento="canali_sottospazio", decoder=None, bins="falcon", split="S0-S2_modello_blocchi3",
                fold=None, k_shot=BLOCK, H_ms=None, seed=0)
log = xs.log


def daynum(d):
    return int(d[1:])


# ============================================================================================
# dati
# ============================================================================================
def tagged_windows(data):
    """Per ogni sessione e trial, le finestre con la fase: [(fase, inizio, fine)] relative al trial.
    Controlla che coincidano con Trial.windows."""
    from falcon_challenge.config import FalconConfig, FalconTask
    cfg = FalconConfig(FalconTask.h1)
    out = {}
    for split in ("held-in-calib", "held-out-calib"):
        for f in sorted(xs.DATA.glob(f"sub-HumanPitt-{split}/*.nwb")):
            key = cfg.hash_dataset(f.stem)
            s = io.load_session(f, bins="falcon")
            wins = io.phase_windows(s, win_s=1.0, align="start")
            sess = data["sessions"][key]
            for (a, b), t in zip(io.trial_slices(s), sess.trials):
                assert int(s.trial_num[a]) == t.num
                tw = [(w["tag"], w["start"] - a, w["stop"] - a) for w in wins if w["start"] >= a and w["stop"] <= b]
                assert [(x, y) for _, x, y in tw] == list(t.windows), (key, t.num)
                out[(key, t.num)] = tw
    return out


def make_blocks(data):
    key = lambda s: (daynum(s.day), s.key)  # noqa: E731
    out = []
    for s in sorted(xs.heldin(data), key=key):
        if s.day in MODEL_DAYS:
            continue
        for j in range(len(s.trials) // BLOCK):
            out.append(dict(block=f"{s.key}#b{j}", session=s.key, block_index=j, day=s.day, group="held_in",
                            trials=s.trials[BLOCK * j:BLOCK * (j + 1)]))
    for s in sorted(xs.heldout(data), key=key):
        assert len(s.trials) == BLOCK
        out.append(dict(block=s.key, session=s.key, block_index=0, day=s.day, group="held_out", trials=list(s.trials)))
    assert len(out) == 43 and sum(b["group"] == "held_in" for b in out) == 29, len(out)
    return out


def day_dates():
    s = pd.read_csv(res.SESSIONS)
    d = s.groupby("giorno").data.first().map(pd.Timestamp)
    return {k: (v - d["S0"]).days for k, v in d.items()}


# ============================================================================================
# parte A e C
# ============================================================================================
def part_a(data):
    active = data["active"]
    p = len(active)
    assert p == 170
    tw = tagged_windows(data)
    model_trials = [t for s in xs.heldin(data, MODEL_DAYS) for t in s.trials]
    assert len(model_trials) == 82, len(model_trials)
    t0 = time.time()
    fa = xs.FAm(seed=0).fit(model_trials)
    log(f"FA K = 15 su S0-S2 ({len(model_trials)} trial): {time.time() - t0:.0f} s")
    sub = st.Sub.from_loadings(fa.fa.components_.T)
    Xm = np.concatenate([t.counts.astype(np.float64) for t in model_trials])
    C_model = np.cov((Xm - fa.mu) / fa.sd, rowvar=False)

    blocks = make_blocks(data)
    phases = [ph for ph in io.MOVEMENT_PHASES
              if all(any(tag == ph for t in b["trials"] for tag, _, _ in tw[(b["session"], t.num)]) for b in blocks)]
    n_repeat = sum(len([1 for tag, _, _ in tw[(b["session"], t.num)] if tag == ph]) > 1
                   for b in blocks for t in b["trials"] for ph in phases)
    log(f"fasi usate: {phases}; (trial, fase) con più di una finestra: {n_repeat}")
    profiles = [cs.block_profile([(t.counts, tw[(b["session"], t.num)]) for t in b["trials"]], fa.mu, fa.sd, phases)
                for b in blocks]
    missing = {b["block"]: [ph for ph in phases if not any(tag == ph for t in b["trials"]
                                                            for tag, _, _ in tw[(b["session"], t.num)][:])]
               for b in blocks}
    assert not any(missing.values())

    dates = day_dates()
    days = sorted({b["day"] for b in blocks}, key=daynum)
    di = {d: i for i, d in enumerate(days)}
    date_arr = np.array([dates[d] for d in days])
    pairs = [(i, j) for i in range(len(blocks)) for j in range(i + 1, len(blocks))]
    rows = []
    for i, j in pairs:
        a, b = blocks[i], blocks[j]
        rows.append(dict(a=a["block"], b=b["block"], day_a=a["day"], day_b=b["day"], group_a=a["group"],
                         group_b=b["group"], same_session=a["session"] == b["session"], same_day=a["day"] == b["day"],
                         ddays=abs(dates[a["day"]] - dates[b["day"]])))
    P = pd.DataFrame(rows)
    da, db = P.day_a.map(di).to_numpy(), P.day_b.map(di).to_numpy()
    ss, dd = P.same_session.to_numpy(), ~P.same_day.to_numpy()
    log(f"{len(blocks)} blocchi, {len(P)} coppie: stessa sessione {ss.sum()}, giorni diversi {dd.sum()}, "
        f"stesso giorno altro file {(P.same_day & ~P.same_session).sum()}")

    fam = {"canali": np.eye(p), "FA_k15": sub.basis(cs.K), "FA_k5": sub.basis(cs.K_SENS)}
    for name, W in fam.items():
        P[name], P[f"nan_{name}"] = cs.rbar_family(profiles, W, pairs)
    rng = np.random.default_rng(cs.SEED)
    t0 = time.time()
    draws = {"caso_unif": cs.rbar_draws(profiles, cs.uniform_bases(p, cs.K, cs.N_DRAWS, rng), pairs),
             "caso_cov": cs.rbar_draws(profiles, st.draw_bases(st.sampler(C_model), cs.K, cs.N_DRAWS, rng), pairs),
             "caso_unif_k5": cs.rbar_draws(profiles, cs.uniform_bases(p, cs.K_SENS, cs.N_DRAWS, rng), pairs)}
    log(f"basi casuali: {time.time() - t0:.0f} s")

    # parte C: CCA validata sulle fasi, profili FA
    Pfa = [Pr @ sub.basis(cs.K) for Pr in profiles]
    e, o = cs.phase_split(len(phases))
    P["CCA_FA_k15"] = [0.5 * (cs.cca_test_r(Pfa[i], Pfa[j], e, o) + cs.cca_test_r(Pfa[i], Pfa[j], o, e))
                       for i, j in pairs]
    # riferimenti sulle stesse fasi di test, direzioni fisse (per confronto con C)
    for name, W in (("canali", np.eye(p)), ("FA_k15", sub.basis(cs.K))):
        vals = []
        for i, j in pairs:
            rr = [np.nanmean(cs.pair_r(cs.standardize_cols((profiles[i] @ W)[idx]),
                                       cs.standardize_cols((profiles[j] @ W)[idx]))) for idx in (o, e)]
            vals.append(np.mean(rr))
        P[f"{name}_metafasi"] = vals

    # statistiche
    T = dict(phases=phases, n_blocks=len(blocks), n_pairs=len(P), n_same_session=int(ss.sum()),
             n_diff_day=int(dd.sum()), days=days, dates=date_arr.tolist(), n_repeat_windows=int(n_repeat))
    fams = {}
    for name in ["canali", "FA_k15", "FA_k5", "CCA_FA_k15", "canali_metafasi", "FA_k15_metafasi"]:
        D, C = cs.stability_D(P[name].to_numpy(), da, db, ss, dd)
        fams[name] = dict(D=float(D), C=float(C), rbar_diff_day=float(P.loc[dd, name].mean()),
                          nan_total=int(P[f"nan_{name}"].sum()) if f"nan_{name}" in P else 0)
    for name, R in draws.items():
        D, C = cs.stability_D(R, da, db, ss, dd)
        fams[name] = dict(D_median=float(np.median(D)), D_p5=float(np.percentile(D, 5)),
                          D_p95=float(np.percentile(D, 95)), C_median=float(np.median(C)),
                          rbar_diff_day_median=float(np.median(R[dd].mean(0))))
        draws[name] = (R, D)
    T["families"] = fams
    rx, ry = P.FA_k15.to_numpy(), P.canali.to_numpy()
    est, lo, hi, nok, nbad = cs.bootstrap_diff(rx, ry, da, db, ss, dd, len(days), n_boot=2000, seed=0)
    T["A1"] = dict(diff=est, ci95=[lo, hi], n_boot_ok=nok, n_boot_skipped=nbad, passes=bool(lo > 0))
    pA2 = cs.perm_p_above(fams["FA_k15"]["D"], draws["caso_unif"][1])
    T["A2"] = dict(D_FA=fams["FA_k15"]["D"], p=pA2, passes=bool(pA2 < 0.05))
    est5, lo5, hi5, nok5, nbad5 = cs.bootstrap_diff(P.FA_k5.to_numpy(), ry, da, db, ss, dd, len(days), seed=0)
    T["sens"] = dict(
        A1_k5=dict(diff=est5, ci95=[lo5, hi5], n_boot_ok=nok5),
        A2_k5_p=cs.perm_p_above(fams["FA_k5"]["D"], draws["caso_unif_k5"][1]),
        A2_cov_p=cs.perm_p_above(fams["FA_k15"]["D"], draws["caso_cov"][1]),
        rbar_diff_FA_minus_canali=float(P.loc[dd, "FA_k15"].mean() - P.loc[dd, "canali"].mean()),
        C_FA_minus_canali=fams["FA_k15"]["C"] - fams["canali"]["C"])
    # A3: Mantel e pendenze (coppie della stessa sessione escluse; C fisso)
    keep = ~ss
    mt = {}
    for name in ("canali", "FA_k15"):
        S = P[name].to_numpy() / fams[name]["C"]
        P[f"S_{name}"] = S
        rho, pv = st.mantel(S[keep], da[keep], db[keep], date_arr, n_perm=10_000, seed=0)
        sl, slo, shi, nb = st.slope_bootstrap(S[keep], da[keep], db[keep], date_arr, n_boot=2000, seed=0)
        mt[name] = dict(rho=rho, p=pv, slope=sl, ci95=[slo, shi])
    dS = (P.S_FA_k15 - P.S_canali).to_numpy()
    sl, slo, shi, nb = st.slope_bootstrap(dS[keep], da[keep], db[keep], date_arr, n_boot=2000, seed=0)
    mt["FA_meno_canali"] = dict(slope=sl, ci95=[slo, shi])
    T["A3"] = mt
    P.to_csv(OUT / "pairs.csv", index=False)
    np.savez_compressed(OUT / "draws.npz", **{k: v[0] for k, v in draws.items()})
    return T, P, draws


# ============================================================================================
# parte B
# ============================================================================================
def part_b():
    d = pd.read_csv(res.RUNS, low_memory=False)
    d = d[(d.esperimento == "crosssession") & (d.metrica == "r2") & (d.fold.astype(str) == "concat")
          & d.condition.isin(["zero_shot", "recenter"])]
    d = d[((d.method == "PCA") & (d.latent_dim == 25)) | ((d.method == "FA") & (d.latent_dim == 15))
          | ((d.method == "LFADS") & (d.latent_dim == 25)) | (d.method == "ridge_channels")]
    sess = pd.read_csv(res.SESSIONS).set_index("session")
    d = d[d.session.map(sess.gruppo) == "held_out"]
    d = d.sort_values("timestamp").drop_duplicates(["method", "session", "condition", "seed"], keep="last")
    R = d.groupby(["method", "condition", "session"]).valore.mean().unstack("method")
    rows = []
    for cond in ("zero_shot", "recenter"):
        X = R.loc[cond]
        assert len(X) == 14 and X.notna().all().all(), X
        x = X.index.map(sess.giorni_da_held_in).to_numpy(float)
        day = X.index.map(sess.giorno).to_numpy()
        for m in ("PCA", "FA", "LFADS"):
            y = (X[m] - X["ridge_channels"]).to_numpy()
            sl, lo, hi, nb = cs.slope_boot_days(x, y, day, n_boot=2000, seed=0)
            rho, pv = st.perm_spearman(x, y, n_perm=10_000, seed=0)
            rows.append(dict(condition=cond, method=m, mean_delta=float(y.mean()), slope_per_day=sl, ci_lo=lo,
                             ci_hi=hi, spearman_rho=rho, p=pv))
    B = pd.DataFrame(rows)
    B["p_holm"] = cs.holm(B.p.to_numpy())
    B.to_csv(OUT / "part_b.csv", index=False)
    R.to_csv(OUT / "part_b_r2.csv")
    return B


# ============================================================================================
# figura, report, registro
# ============================================================================================
def figure(T, P, draws):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    X = P[~P.same_session]
    for name, lab in (("canali", "canali"), ("FA_k15", "direzioni FA (15)")):
        col = pal.color("ridge_channels") if name == "canali" else pal.color("FA")
        g = X.groupby("ddays")[f"S_{name}"].mean()
        ax.scatter(X.ddays + (0.25 if name == "FA_k15" else -0.25), X[f"S_{name}"], s=5, color=col, alpha=0.25, lw=0)
        ax.plot(g.index, g.values, "-s" if name == "FA_k15" else "--h", ms=4, color=col, label=lab)
    ax.axhline(1, color=pal.INK2, lw=0.8, ls="--")
    ax.set_xlabel("distanza tra i giorni (giorni)", color=pal.INK2, fontsize=9)
    ax.set_ylabel("somiglianza normalizzata Ŝ = r̄ / C", color=pal.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    pal.style_axes(ax)
    ax = axs[1]
    Dr = draws["caso_unif"][1]
    ax.hist(Dr, bins=40, color=pal.NEUTRAL, alpha=0.7, label="basi casuali uniformi (15)")
    for name, lab in (("canali", "canali"), ("FA_k15", "FA (15)")):
        col = pal.color("ridge_channels") if name == "canali" else pal.color("FA")
        ax.axvline(T["families"][name]["D"], color=col, lw=2, ls="-" if name == "FA_k15" else "--",
                   label=f"{lab}: D = {T['families'][name]['D']:.3f}")
    ax.set_xlabel("D (media di Ŝ tra giorni diversi)", color=pal.INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    pal.style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_canali_sottospazio.png", dpi=160)
    plt.close(fig)


def phrase_a(T):
    if T["A1"]["passes"] and T["A2"]["passes"]:
        return ("La forma delle risposte nel sottospazio FA si conserva tra i giorni più di quella dei singoli canali, "
                "e più di quella di direzioni casuali della stessa dimensione.")
    if T["A1"]["passes"]:
        return ("Le direzioni di popolazione sono più stabili dei singoli canali, ma non più di direzioni casuali: il "
                "vantaggio viene dal mediare su molti canali, non da quel sottospazio.")
    return "Con questa misura il sottospazio FA non risulta più stabile dei singoli canali."


def phrase_b(B):
    ok = B[(B.condition == "recenter") & (B.slope_per_day > 0) & (B.p_holm < 0.05)]
    if len(ok):
        return "; ".join(f"Dopo la ricentratura il decoder su {m} peggiora coi giorni più lentamente di quello sui canali."
                         for m in ok.method)
    return "Non c'è differenza rilevabile nella velocità con cui i due decoder peggiorano."


def report(T, B):
    f = T["families"]
    L = ["# Canali contro sottospazio — risultati", "",
         "Regole: `docs/canali_sottospazio/regole.md` (commit c20247d), scritte prima dei calcoli.", "",
         f"Fasi usate: {', '.join(T['phases'])} ({len(T['phases'])} × 50 bin). {T['n_blocks']} blocchi, "
         f"{T['n_pairs']} coppie: {T['n_same_session']} della stessa sessione (tetto C), {T['n_diff_day']} di giorni "
         f"diversi (D). (trial, fase) con più di una finestra (si usa la prima): {T['n_repeat_windows']}.", "",
         "## Parte A", "",
         "| segnali | C (stessa sessione) | r̄ tra giorni diversi | D = media di r̄/C |", "|---|---|---|---|"]
    for name, lab in (("canali", "170 canali"), ("FA_k15", "15 direzioni FA"), ("FA_k5", "5 direzioni FA (sens.)")):
        L.append(f"| {lab} | {f[name]['C']:.3f} | {f[name]['rbar_diff_day']:.3f} | {f[name]['D']:.3f} |")
    for name, lab in (("caso_unif", "basi casuali uniformi (15), mediana [5°, 95° perc.]"),
                      ("caso_cov", "basi casuali con la forma della covarianza (15, sens.)"),
                      ("caso_unif_k5", "basi casuali uniformi (5, sens.)")):
        L.append(f"| {lab} | {f[name]['C_median']:.3f} | {f[name]['rbar_diff_day_median']:.3f} | "
                 f"{f[name]['D_median']:.3f} [{f[name]['D_p5']:.3f}, {f[name]['D_p95']:.3f}] |")
    a1, a2, s = T["A1"], T["A2"], T["sens"]
    L += ["", f"- **A1** D_FA − D_canali = {a1['diff']:+.3f}, IC 95% [{a1['ci95'][0]:+.3f}, {a1['ci95'][1]:+.3f}] "
          f"(bootstrap sui giorni, {a1['n_boot_ok']} validi, {a1['n_boot_skipped']} scartati): "
          f"**{'passa' if a1['passes'] else 'non passa'}**.",
          f"- **A2** D_FA contro le basi uniformi: p = {a2['p']:.4f}: **{'passa' if a2['passes'] else 'non passa'}**.",
          f"- Sensibilità: K = 5, D_FA − D_canali = {s['A1_k5']['diff']:+.3f} [{s['A1_k5']['ci95'][0]:+.3f}, "
          f"{s['A1_k5']['ci95'][1]:+.3f}], p contro il caso (5) = {s['A2_k5_p']:.4f}; contro il caso con la forma della "
          f"covarianza p = {s['A2_cov_p']:.4f}; senza normalizzare, r̄_FA − r̄_canali tra giorni = "
          f"{s['rbar_diff_FA_minus_canali']:+.3f} (C_FA − C_canali = {s['C_FA_minus_canali']:+.3f}).", "",
          "**A3 (secondario, C fisso, coppie della stessa sessione escluse)**", "",
          "| | Mantel ρ | p | pendenza di Ŝ per giorno [IC 95%] |", "|---|---|---|---|"]
    for name in ("canali", "FA_k15"):
        m = T["A3"][name]
        L.append(f"| {name} | {m['rho']:+.3f} | {m['p']:.4f} | {m['slope']:+.5f} [{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}] |")
    m = T["A3"]["FA_meno_canali"]
    L += [f"| FA − canali | | | {m['slope']:+.5f} [{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}] |", "",
          f"**Frase A:** {phrase_a(T)}", "",
          "## Parte C (descrittiva): CCA validata sulle fasi", "",
          "Fasi di stima e di test alternate; per confronto, le direzioni fisse sulle stesse fasi di test.", "",
          "| | C | D |", "|---|---|---|"]
    for name, lab in (("canali_metafasi", "canali (fasi di test)"), ("FA_k15_metafasi", "FA fisse (fasi di test)"),
                      ("CCA_FA_k15", "FA allineate con CCA")):
        L.append(f"| {lab} | {f[name]['C']:.3f} | {f[name]['D']:.3f} |")
    L += ["", "## Parte B: decodifica sulle held-out (run del 31/10)", "",
          "Δ = R²(metodo) − R²(ridge_channels); pendenza contro i giorni dalle held-in, IC bootstrap sui 7 giorni.", "",
          "| condizione | metodo | Δ medio | pendenza/giorno [IC 95%] | Spearman ρ | p | p Holm |",
          "|---|---|---|---|---|---|---|"]
    for r in B.itertuples():
        L.append(f"| {r.condition} | {r.method} | {r.mean_delta:+.3f} | {r.slope_per_day:+.4f} [{r.ci_lo:+.4f}, "
                 f"{r.ci_hi:+.4f}] | {r.spearman_rho:+.2f} | {r.p:.4f} | {r.p_holm:.4f} |")
    L += ["", f"**Frase B:** {phrase_b(B)} Con n = 14 sessioni la potenza è bassa.", "",
          "![](fig_canali_sottospazio.png)", ""]
    (OUT / "report.md").write_text("\n".join(L))


def register(T, B):
    f = T["families"]
    for name, method, dim in (("canali", "channels", 170), ("FA_k15", "FA", 15), ("FA_k5", "FA", 5),
                              ("CCA_FA_k15", "FA_CCA", 15)):
        res.log_run(dict(D=f[name]["D"], C=f[name]["C"], rbar_diff_day=f[name]["rbar_diff_day"]), method=method,
                    latent_dim=dim, session=None, condition="A_stabilita", **RUN_KEYS)
    for name, dim in (("caso_unif", 15), ("caso_cov", 15), ("caso_unif_k5", 5)):
        res.log_run({k: v for k, v in f[name].items()}, method=name, latent_dim=dim, session=None,
                    condition="A_stabilita", **RUN_KEYS)
    res.log_run(dict(diff=T["A1"]["diff"], ci_lo=T["A1"]["ci95"][0], ci_hi=T["A1"]["ci95"][1],
                     p_vs_caso_unif=T["A2"]["p"], diff_k5=T["sens"]["A1_k5"]["diff"],
                     p_vs_caso_unif_k5=T["sens"]["A2_k5_p"], p_vs_caso_cov=T["sens"]["A2_cov_p"]),
                method="FA_meno_canali", latent_dim=15, session=None, condition="A_test", **RUN_KEYS)
    kb = dict(RUN_KEYS, split="heldout", k_shot=None)
    for r in B.itertuples():
        res.log_run(dict(mean_delta=r.mean_delta, slope_per_day=r.slope_per_day, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                         spearman_rho=r.spearman_rho, p=r.p, p_holm=r.p_holm),
                    method=f"{r.method}_meno_ridge_channels", latent_dim=None, session=None,
                    condition=f"B_{r.condition}", **kb)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    data = xs.load_data()
    T, P, draws = part_a(data)
    B = part_b()
    figure(T, P, draws)
    report(T, B)
    T["phrase_A"], T["phrase_B"] = phrase_a(T), phrase_b(B)
    T["minutes"] = (time.time() - t0) / 60
    (OUT / "meta.json").write_text(json.dumps(T, indent=1, default=float))
    register(T, B)
    log(f"finito in {T['minutes']:.1f} min")
    print((OUT / "report.md").read_text())


if __name__ == "__main__":
    main()

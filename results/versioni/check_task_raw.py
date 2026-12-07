"""Controlli sul task di FALCON H1 fatti direttamente sui file NWB (12/11/2026).

Uso:  python results/versioni/check_task_raw.py data/raw
Serve solo h5py. Le fasi sono assegnate per EPOCH: un'epoch appartiene al trial in cui comincia
(TrialNum del suo primo bin). Non si usa "TrialNum == t e fase == Release", perche' l'epoch
Release sconfina di 2-5 bin nel trial successivo. Bin di FALCON: bin k = [t_k - 20 ms, t_k).
Riferimento: sessione 19250108T110520, file held-in-calib.
"""
import glob, os, sys
from collections import Counter, defaultdict
import h5py, numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
BIN = 0.02
PH = ["Reach", "Orient", "SnapTo", "Shape", "Grasp", "Carry", "Orient2", "Release"]
D = ["tx", "ty", "tz", "rx", "g1", "g2", "g3"]
dec = lambda x: x.decode() if isinstance(x, bytes) else str(x)

def load(fn):
    with h5py.File(fn, "r") as f:
        acq = f["acquisition"]
        kin = acq["OpenLoopKinematics/data"][:].astype(float)
        vel = acq["OpenLoopKinematicsVelocity/data"][:].astype(float)
        tn = acq["TrialNum/data"][:].astype(int).ravel()
        em = acq["eval_mask/data"][:].astype(bool).ravel()
        desc = dec(acq["OpenLoopKinematics"].attrs["description"])
        ep = f["intervals/epochs"]
        st, sp = ep["start_time"][:], ep["stop_time"][:]
        tags = [dec(x) for x in ep["tags"][:]]; ti = ep["tags_index"][:]
        tag = [tags[ti[i - 1] if i else 0] for i in range(len(ti))]
    c = np.arange(len(kin)) * BIN - BIN / 2            # centro del bin k
    lab = np.full(len(kin), "", dtype=object); eb = []
    for s0, s1, g in zip(st, sp, tag):
        m = np.flatnonzero((c >= s0) & (c < s1)); lab[m] = g; eb.append(m)
    return dict(kin=kin, vel=vel, tn=tn, em=em, lab=lab, tag=tag, eb=eb, desc=desc)

def trials(S):
    T = defaultdict(dict)
    for g, m in zip(S["tag"], S["eb"]):
        if len(m): T[int(S["tn"][m[0]])][g] = m
    return T

def cue_stats(S):
    cue = np.array([x.startswith("Presentation") for x in S["lab"]])
    sp = np.abs(S["vel"]); moving = (sp > 0.10 * sp.max(0)).any(1)
    return cue, moving, S["vel"] ** 2, S["em"]

sig = lambda v: "".join("+" if x > .05 else "-" if x < -.05 else "0" for x in v)
files = sorted(glob.glob(os.path.join(ROOT, "*", "*.nwb")))
ref = [f for f in files if "held-in-calib" in f and "19250108T110520" in f][0]
S = load(ref); T = trials(S); k = S["kin"]
print("file:", len(files), "| descrizione della cinematica nel file:", S["desc"])

print("\n1. Cue mancanti (riferimento)")
for g, nx in [("Presentation2", "Orient"), ("Presentation6", "Orient2")]:
    miss = [t for t in sorted(T) if g not in T[t]]
    print("  %s manca nei trial %s; bin di %s in quei trial: %s; trial con %s <= 3 bin: %s" % (
        g, miss, nx, [len(T[t].get(nx, [])) for t in miss], nx, [t for t in sorted(T) if len(T[t].get(nx, [])) <= 3]))

print("\n2. Epoch Release a cavallo del confine di trial (riferimento): bin nel proprio trial + bin nel successivo")
print("  ", ["%d+%d" % ((S["tn"][m] == S["tn"][m[0]]).sum(), (S["tn"][m] != S["tn"][m[0]]).sum()) for g, m in zip(S["tag"], S["eb"]) if g == "Release"])

print("\n3. Movimento dentro i cue")
cue, moving, v2, e = cue_stats(S)
print("  riferimento: bin di cue %d; con un DoF sopra il 10%% del suo picco di velocita': %.1f%%" % (cue.sum(), 100 * moving[cue].mean()))
print("  riferimento: quota della velocita' al quadrato (bin con eval_mask) nei bin di cue: %.1f%%; per DoF %s" % (
    100 * v2[cue & e].sum() / v2[e].sum(), dict(zip(D, (100 * v2[cue & e].sum(0) / v2[e].sum(0)).round(1).tolist()))))

rows, cs, rel = [], [], []
for fn in files:
    Sx = load(fn); Tx = trials(Sx); kx = Sx["kin"]
    cue, moving, v2, e = cue_stats(Sx); cs.append((cue.sum(), moving[cue].sum(), v2[cue & e].sum(), v2[e].sum()))
    rel += [((Sx["tn"][m] == Sx["tn"][m[0]]).sum(), (Sx["tn"][m] != Sx["tn"][m[0]]).sum()) for g, m in zip(Sx["tag"], Sx["eb"]) if g == "Release" and len(m)]
    for t, P in Tx.items():
        r = dict(ref=fn == ref, trial=t, odd=t % 2 == 1, n={p: len(P.get(p, [])) for p in PH})
        if "Reach" in P: r["reach"] = kx[P["Reach"][-1], :3] - kx[P["Reach"][0], :3]
        if "Orient" in P and "Shape" in P: r["rot"] = kx[P["Shape"][0], 3] - kx[P["Orient"][0], 3]
        if "Carry" in P: r["g1c"], r["g2c"] = kx[P["Carry"][-1], 4], kx[P["Carry"][-1], 5]
        if "Shape" in P and "Grasp" in P:
            tot = kx[P["Grasp"][0], 6] - kx[P["Shape"][0], 6]
            if abs(tot) > .3: r["sp_g3"] = (kx[P["Grasp"][0], 6] - kx[P["Shape"][-1], 6]) / tot
            r["g3_shape"] = (kx[P["Shape"][0], 6], kx[P["Shape"][-1], 6])
        if "Grasp" in P and "Carry" in P:
            for j, nm in [(4, "sp_g1"), (5, "sp_g2")]:
                tot = kx[P["Carry"][0], j] - kx[P["Grasp"][0], j]
                if abs(tot) > .3: r[nm] = (kx[P["Carry"][0], j] - kx[P["Grasp"][-1], j]) / tot
        if "Reach" in P and "Orient" in P:
            tot = kx[P["Orient"][0], :3] - kx[P["Reach"][0], :3]; aft = kx[P["Orient"][0], :3] - kx[P["Reach"][-1], :3]
            r["sp_reach"] = [a / b for a, b in zip(aft, tot) if abs(b) > .08]
        for ph in ["Grasp", "Release"]:
            if ph in P and len(P[ph]) > 20: r["g3_" + ph] = kx[P[ph], 6].mean()
        if "Release" in P and len(P["Release"]) > 20: r["rel_start"], r["rel_end"] = kx[P["Release"][0], 4:6], kx[P["Release"][-1], 4:6]
        rows.append(r)
cs = np.array(cs, float); rel = np.array(rel)
print("  tutti i file: bin di cue con un DoF sopra il 10%% del picco: %.1f%%; velocita' al quadrato nei cue: %.1f%%" % (100 * cs[:, 1].sum() / cs[:, 0].sum(), 100 * cs[:, 2].sum() / cs[:, 3].sum()))
print("  tutti i file: epoch Release %d, di cui a cavallo %d; bin nel trial successivo: mediana %d" % (len(rel), (rel[:, 1] > 0).sum(), np.median(rel[:, 1])))

def summary(R, name):
    print("\n4. Target dei trial e code dei movimenti:", name, "(%d trial)" % len(R))
    sg = [sig(r["reach"]) for r in R if "reach" in r]
    print("  reach con traslazione: %d in %d direzioni (segni di tx, ty, tz; soglia 0,05); senza traslazione: %d" % (sum(s != "000" for s in sg), len(set(sg) - {"000"}), sg.count("000")))
    rot = np.array([r["rot"] for r in R if "rot" in r]); no = np.abs(rot) < .1
    print("  rotazione netta del polso (da inizio Orient a inizio Shape): nessuna in %d su %d; modulo delle altre: %s" % (no.sum(), len(rot), dict(sorted(Counter(np.round(np.abs(rot[~no]), 1).tolist()).items()))))
    print("  fasi di al piu' 3 bin: Orient %d su %d; Orient2 %d su %d; Reach %d; Carry %d" % (
        sum(0 < r["n"]["Orient"] <= 3 for r in R), sum(r["n"]["Orient"] > 0 for r in R), sum(0 < r["n"]["Orient2"] <= 3 for r in R), sum(r["n"]["Orient2"] > 0 for r in R),
        sum(0 < r["n"]["Reach"] <= 3 for r in R), sum(0 < r["n"]["Carry"] <= 3 for r in R)))
    print("  tipo di presa (g1, g2 > 0,5 alla fine di Carry):", dict(Counter("g1+g2" if r["g1c"] > .5 and r["g2c"] > .5 else "g1" if r["g1c"] > .5 else "g2" if r["g2c"] > .5 else "nessuna" for r in R if "g1c" in r)))
    for nm, txt in [("sp_g3", "g3 dopo la fine di Shape"), ("sp_g1", "g1 dopo la fine di Grasp"), ("sp_g2", "g2 dopo la fine di Grasp")]:
        x = np.array([r[nm] for r in R if nm in r]); print("  quota del movimento di %s: mediana %.0f%% (IQR %.0f-%.0f%%, n = %d)" % (txt, 100 * np.median(x), 100 * np.percentile(x, 25), 100 * np.percentile(x, 75), len(x)))
    x = np.array(sum([r.get("sp_reach", []) for r in R], [])); print("  quota della traslazione dopo la fine di Reach: mediana %.0f%% (n = %d)" % (100 * np.median(x), len(x)))
    for par, l in [(True, "dispari"), (False, "pari")]:
        Q = [r for r in R if r["odd"] == par]
        print("  trial %s: g3 a inizio e fine Shape %.3f -> %.3f; media di g3 in Grasp %.3f, in Release %.3f; g1 e g2 a inizio Release %.2f, %.2f, a fine Release %.2f, %.2f" % (
            l, *np.mean([r["g3_shape"] for r in Q if "g3_shape" in r], 0), np.mean([r["g3_Grasp"] for r in Q if "g3_Grasp" in r]), np.mean([r["g3_Release"] for r in Q if "g3_Release" in r]),
            *np.mean([r["rel_start"] for r in Q if "rel_start" in r], 0), *np.mean([r["rel_end"] for r in Q if "rel_end" in r], 0)))
summary([r for r in rows if r["ref"]], "sessione di riferimento")
summary(rows, "tutti i file")

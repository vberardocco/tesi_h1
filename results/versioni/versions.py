import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1] + "/src")
from tesi_h1 import io
from pathlib import Path
files = sorted(Path(sys.argv[2]).rglob("*.nwb"))
rows = []
for f in files:
    s = io.load_session(f)
    ph = io.phase_per_bin(s)
    split = "held-out" if "held-out" in f.name else ("minival" if "minival" in f.name else "held-in")
    for t in np.unique(s.trial_num):
        m_t = s.trial_num == t
        for p in io.MOVEMENT_PHASES:
            m = m_t & (ph == p)
            if m.sum() == 0: continue
            idx = np.flatnonzero(m)
            for j, d in enumerate(io.KIN_LABELS):
                rows.append(dict(file=f.stem.split("ses-")[1], split=split, trial=int(t), version="odd" if t % 2 else "even",
                                 phase=p, dof=d, pos_mean=s.kin[idx, j].mean(), pos_start=s.kin[idx[0], j],
                                 pos_end=s.kin[idx[-1], j], disp=s.kin[idx[-1], j] - s.kin[idx[0], j],
                                 vel_mean=s.vel[idx, j].mean(), n=len(idx)))
df = pd.DataFrame(rows)
df.to_csv(sys.argv[3], index=False)
print(len(files), "files", df.trial.nunique(), df.shape)

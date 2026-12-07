import pandas as pd, numpy as np
df = pd.read_csv("versions_raw.csv")
PH = ["Reach","Orient","SnapTo","Shape","Grasp","Carry","Orient2","Release"]
D = ["tx","ty","tz","rx","g1","g2","g3"]
pd.set_option("display.width", 250)
for metric in ["pos_mean","disp"]:
    print(f"\n===== {metric}: mean odd / mean even  [Cohen d] (sessions with same sign / sessions)")
    out = {}
    for d in D:
        col = {}
        for p in PH:
            x = df[(df.dof==d)&(df.phase==p)]
            o, e = x[x.version=="odd"][metric], x[x.version=="even"][metric]
            sd = np.sqrt((o.var()+e.var())/2) + 1e-12
            dd = (o.mean()-e.mean())/sd
            g = x.groupby(["file","version"])[metric].mean().unstack()
            g = g.dropna()
            sgn = np.sign(g["odd"]-g["even"])
            same = int((sgn == np.sign(o.mean()-e.mean())).sum())
            col[p] = f"{o.mean():+.2f}/{e.mean():+.2f} [{dd:+.1f}] {same}/{len(g)}"
        out[d] = col
    print(pd.DataFrame(out).T.to_string())
# DoF range overall
print("\nrange of position per DoF (min..max over all bins of all trials, phase means):")
print(df[df.dof.isin(D)].groupby("dof").pos_mean.agg(["min","max"]).round(2).T.to_string())

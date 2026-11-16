"""03 rieseguito con i bin di FALCON (notte del 16/11, Passo 3d): numeri dei † A8-A10 della stesura, e registro.

Legge dalle uscite della copia eseguita stanotte (~/tesi_h1_work/rep/notte_16_11/nb/03_geometric_figen.out.ipynb) e,
per confronto, dal notebook originale (notebooks/03_geometric.ipynb, bin vecchi):
- la tabella della fase riconosciuta per Isomap e PCA a d = 2, 3, 5, 10, 25 (cella originale 33);
- la tabella dei vicini conservati per PCA, Isomap, UMAP a d = 2 e 3, dati veri (UMAP: media di 5 semi) e gemelli
  (media di 5) (cella originale 57).
Uso: python registro_03.py [--registro]   (con --registro scrive i valori nuovi: esperimento "replica_03", S1_set_1,
bins "falcon")
"""
import json
import re
import sys
from pathlib import Path

GIT = Path.home() / "tesi_h1_git"
W = Path.home() / "tesi_h1_work"
OLD = GIT / "notebooks/03_geometric.ipynb"
NEW = W / "rep/notte_16_11/nb/03_geometric_figen.out.ipynb"


def out_with(path, *marks):
    nb = json.load(open(path))
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            t = "".join(o.get("text", "")) if "text" in o else "".join(o.get("data", {}).get("text/plain", ""))
            if all(m in t for m in marks):
                return t
    raise KeyError(f"{path}: nessuna uscita con {marks}")


FASE = re.compile(r"dimensioni d\s+2\s+3\s+5\s+10\s+25\s*\nIsomap(\s+[\d.]+){5}\s*\nPCA(\s+[\d.]+){5}")


def fase(path):
    nb = json.load(open(path))
    t = next(x for c in nb["cells"] for o in c.get("outputs", [])
             for x in ["".join(o.get("text", "")) if "text" in o else "".join(o.get("data", {}).get("text/plain", ""))]
             if FASE.search(x))
    t = FASE.search(t).group(0)
    head = re.search(r"dimensioni d\s+([\d\s]+?)\n", t).group(1).split()
    out = {}
    for meth in ("Isomap", "PCA"):
        vals = re.search(rf"^{meth}\s+([\d.\s]+)$", t, re.M).group(1).split()
        out.update({(meth.lower(), int(d)): float(v) for d, v in zip(head, vals)})
    return out


def vicini(path):
    t = out_with(path, "dati veri (5 semi)", "gemelli (5)", "UMAP − PCA")
    out = {}
    for d in (2, 3):
        for cond, lab in (("dati", r"dati veri \(5 semi\)"), ("gemelli", r"gemelli \(5\)")):
            m = re.search(rf"d = {d}, {lab}\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", t)
            for meth, v in zip(("pca", "isomap", "umap"), m.groups()):
                out[(meth, d, cond)] = float(v)
    return out


def main(registro=False):
    fo, fn = fase(OLD), fase(NEW)
    vo, vn = vicini(OLD), vicini(NEW)
    print("| fase riconosciuta (%) | d | originale | bin di FALCON |\n|---|---|---|---|")
    for k in sorted(fn, key=lambda k: (k[0], k[1])):
        print(f"| {k[0]} | {k[1]} | {fo[k]} | {fn[k]} |")
    print("\n| vicini conservati (%) | d | dati / gemelli | originale | bin di FALCON |\n|---|---|---|---|---|")
    for k in sorted(vn):
        print(f"| {k[0]} | {k[1]} | {k[2]} | {vo[k]} | {vn[k]} |")
    if registro:
        sys.path.insert(0, str(W / "src"))
        from tesi_h1 import results
        n = 0
        for (meth, d), v in fn.items():
            results.log_run({"fase_pct": v}, esperimento="replica_03", method=meth, latent_dim=d, decoder="knn10",
                            session="S1_set_1", bins="falcon", split=None, condition="fase_trial_mai_visti", fold=None,
                            k_shot=None, H_ms=None, seed=None)
            n += 1
        for (meth, d, cond), v in vn.items():
            results.log_run({"vicini_conservati_pct": v}, esperimento="replica_03", method=meth, latent_dim=d,
                            decoder=None, session="S1_set_1", bins="falcon", split=None,
                            condition=f"vicini_{cond}", fold=None, k_shot=None, H_ms=None, seed=None)
            n += 1
        print(f"scritte nel registro {n} righe")


if __name__ == "__main__":
    main(registro="--registro" in sys.argv)

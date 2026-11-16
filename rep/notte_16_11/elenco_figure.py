"""Figure _en dei notebook e delle repliche, ed elenco docs/figures_en/ELENCO.md (notte del 16/11, Passi 3c-3f).

Per ogni figura italiana del repo (figures/, rep/<sid>/figures/) si sceglie l'esecuzione di stanotte che l'ha rifatta
(il suo pickle in ~/tesi_h1_work/fig_en/<run>/), si rende la versione inglese accanto all'originale e si confronta la
gemella italiana rifatta (il PNG che l'esecuzione ha salvato nella sua cartella) con l'originale: se sono identiche al
pixel, i numeri della _en sono quelli della figura italiana accanto; se no, la _en ha i numeri dell'esecuzione nuova
(bin di FALCON) e l'ELENCO dice dov'è la gemella italiana con gli stessi numeri.

Regole (scelte dell'utente, prompt del 16/11, Passo 3):
- figures/01_*, 02new_*, 03_*: dalle copie dei .ipynb (run_01, run_02new, run_03), bin di FALCON;
- figures/04_*: dal 04 esteso (04_rep_estesa_S1, bin di FALCON), tranne le figure del §2, §3, §10 e §11, che vengono
  dalla copia del 04 originale (run_04_legacy, bin vecchi o dati sintetici);
- rep/<sid>/figures/02new_*: dal 02_rep rieseguito (02_rep_<sid>); rep/<sid>/figures/04_*: S1 dal 04 esteso, S2 e S5
  dal 04_rep rieseguito (04_rep_<sid>).
Uso: python elenco_figure.py [--render]   (senza --render scrive solo l'elenco con quello che c'è)
"""
import json
import sys
from pathlib import Path

import numpy as np

GIT = Path.home() / "tesi_h1_git"
W = Path.home() / "tesi_h1_work"
sys.path.insert(0, str(GIT / "src"))
sys.path.insert(0, str(GIT / "rep"))
from tesi_h1 import fig_en  # noqa: E402

DIC = GIT / "docs/figures_en/dizionario_it_en.json"
OUT = GIT / "docs/figures_en/ELENCO.md"
SIDS = {"19250108T110520": "S1", "19250113T120811": "S2", "19250120T115044": "S5"}


def sezioni_04():
    """{nome della figura: indice della cella del sorgente del 04 che la salva}."""
    from build_nb import parse
    import re
    cells = parse(GIT / "notebooks/.src_04_deep.py")
    out = {}
    for i, (k, t) in enumerate(cells):
        for m in re.finditer(r'savefig\(FIGS / "([^"]+)\.png"', t):
            out[m.group(1)] = i
    return out


LEGACY_04 = set(range(20, 36)) | set(range(37, 51)) | set(range(113, 134)) | set(range(134, 155))   # §2, §3, §10, §11


def meta(run, stem):
    p = fig_en.BASE / run / f"{stem}.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def piano():
    sec = sezioni_04()
    rows = []
    for p in sorted((GIT / "figures").glob("*.png")):
        if p.stem.endswith("_en"):
            continue
        s = p.stem
        if s.startswith("01_"):
            run, bins = "run_01", "FALCON"
        elif s.startswith("02new_"):
            run, bins = "run_02new", "FALCON"
        elif s.startswith("03_"):
            run, bins = "run_03", "FALCON"
        elif s.startswith("04_"):
            i = sec.get(s)
            if i is not None and i in LEGACY_04:
                run = "run_04_legacy"
                bins = "sintetica" if (20 <= i < 36 or 113 <= i < 134) else "legacy"
            else:
                run, bins = "04_rep_estesa_S1", "FALCON"
        else:
            run, bins = None, "?"
        rows.append(dict(orig=p, run=run, bins=bins))
    for sid, name in SIDS.items():
        for p in sorted((GIT / "rep" / sid / "figures").glob("*.png")):
            if p.stem.endswith("_en"):
                continue
            if p.stem.startswith("02new_"):
                run = f"02_rep_{sid}"
            elif name == "S1":
                run = "04_rep_estesa_S1"
            else:
                run = f"04_rep_{sid}"
            rows.append(dict(orig=p, run=run, bins="FALCON"))
    return rows


def uguali(a, b):
    import matplotlib.image as im
    try:
        x, y = im.imread(a), im.imread(b)
    except Exception:
        return None
    if x.shape != y.shape:
        return False
    return bool(np.array_equal(x, y))


def main(render=False):
    dic = json.load(open(DIC, encoding="utf-8"))
    rows = piano()
    lines = []
    for r in rows:
        orig, run = r["orig"], r["run"]
        m = meta(run, orig.stem) if run else None
        en = orig.with_name(f"{orig.stem}_en.png")
        nota = ""
        if m is None:
            stato = "manca il pickle (esecuzione non fatta o figura non salvata)"
        elif not m.get("pickle"):
            stato = "figura non serializzabile: " + m.get("errore_pickle", "")[:80]
        else:
            if render:
                recs = fig_en.render(run, dic, dest=lambda o, en=en: en, names=[orig.stem])
                rec = recs[0] if recs else {}
                if not rec.get("ok"):
                    stato = "render fallito: " + rec.get("errore", "")[:80]
                elif rec.get("missing"):
                    stato = f"render con {len(rec['missing'])} stringhe senza traduzione"
                else:
                    stato = "ok"
            else:
                stato = "ok" if en.exists() else "da rendere"
            twin = Path(m["orig"])
            same = uguali(twin, orig)
            if same is True:
                nota = "no (la gemella italiana rifatta è identica all'originale)"
            elif same is False:
                nota = f"possibile: la gemella italiana rifatta differisce dall'originale; gemella con gli stessi numeri: `{twin}`"
            else:
                nota = "non confrontabile"
        rel = orig.relative_to(GIT)
        lines.append(f"| `{rel}` | `{rel.with_name(rel.stem + '_en.png').name}` | {run or '—'} | {r['bins']} | {nota} | {stato} |")
    # figure degli script e delle analisi delle repliche (rifatte dai dati salvati, render già fatti) e figure già in inglese
    extra = [("results/soglia", "soglia", "FALCON"), ("results/soglia/slide", "soglia", "FALCON"),
             ("rep/angles/figures", "rep_varie", "FALCON"), ("rep/fasi/figures", "rep_varie", "legacy"),
             ("rep/kin", "rep_varie", "legacy (solo cinematica)")]
    for d, run, bins in extra:
        for p in sorted((GIT / d).glob("*.png")):
            if p.stem.endswith("_en"):
                continue
            m = meta(run, p.stem)
            en = p.with_name(f"{p.stem}_en.png")
            if m is None:
                continue
            same = uguali(Path(m["orig"]), p)
            nota = "no (la figura italiana rifatta è identica all'originale)" if same else \
                "no, ma la figura italiana rifatta differisce dall'originale (vedi resoconto)"
            rel = p.relative_to(GIT)
            lines.append(f"| `{rel}` | `{en.name}` | {run} (dai dati salvati) | {bins} | {nota} | "
                         f"{'ok' if en.exists() else 'da rendere'} |")
    for p in ["results/crosssession/fig_A_conditions_by_days.png", "results/crosssession/fig_B_fewshot_by_days.png",
              "results/crosssession/fig_C_lambda_curves.png", "results/crosssession/fig_D_moment_matching_diagnostic.png",
              "results/crosssession/stability/fig_E_stability_by_days_k15.png",
              "results/crosssession/stability/fig_E_stability_by_days_k5.png",
              "results/crosssession/stability/fig_F_alignment_vs_zero_shot.png",
              "results/curva_componenti/r2_vs_channels.png", "results/curva_componenti/r2_vs_components.png",
              "results/replica/fig_latent_structure.png"]:
        lines.append(f"| `{p}` | — (già in inglese) | — | FALCON | — | nessuna _en |")
    head = ["# Figure in inglese: elenco", "",
            "Generato da `rep/notte_16_11/elenco_figure.py`. Una riga per figura: originale → `_en` (accanto "
            "all'originale), esecuzione di stanotte da cui viene (cartella dei pickle in ~/tesi_h1_work/fig_en/), bin, "
            "se i numeri visibili possono differire dalla versione italiana accanto (criterio: la gemella italiana "
            "rifatta dalla stessa esecuzione è identica al pixel all'originale oppure no), stato del render.", "",
            "| originale | `_en` | esecuzione | bin | numeri diversi dall'italiana? | stato |", "|---|---|---|---|---|---|"]
    OUT.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print(OUT, len(lines), "righe")


if __name__ == "__main__":
    main(render="--render" in sys.argv)

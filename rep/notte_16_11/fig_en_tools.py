"""Strumenti per le figure inglesi (notte del 16/11). Uso: python fig_en_tools.py COMANDO [argomenti]

- mancanti [RUN ...]: stringhe raccolte (tutti i run, o quelli indicati) senza traduzione nel dizionario; scrive
  docs/figures_en/da_tradurre.json ({stringa: ""}) e stampa quante sono. Le stringhe senza lettere (numeri, simboli)
  non servono: le traduce Translator (virgola decimale) da solo. Una stringa su più righe è coperta se ogni sua riga
  lo è.
- unisci FILE.json: aggiunge al dizionario le voci di FILE.json (stringa -> traduzione non vuota); non sovrascrive.
- render RUN DEST [NOMI...]: rende le _en del run; DEST = "accanto" (accanto all'originale), oppure una cartella.
- render_map RUN RADICE_ORIGINALI RADICE_USCITE [NOMI...]: come render, con l'uscita in RADICE_USCITE/<percorso relativo
  dell'originale sotto RADICE_ORIGINALI>/<nome>_en.png (per le figure rifatte in una cartella temporanea).
- provini OUT.png FILE...: foglio di provini (3 × 3) delle immagini date, con il nome sotto ciascuna.
"""
import json
import re
import sys
from pathlib import Path

GIT = Path.home() / "tesi_h1_git"
sys.path.insert(0, str(GIT / "src"))
from tesi_h1 import fig_en  # noqa: E402

DIC = GIT / "docs/figures_en/dizionario_it_en.json"
TODO = GIT / "docs/figures_en/da_tradurre.json"
LETTER = re.compile(r"[A-Za-zÀ-ÿ]")


def load_dic():
    return json.load(open(DIC, encoding="utf-8")) if DIC.exists() else {}


def save_dic(d):
    with open(DIC, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(d.items(), key=lambda kv: kv[0].lower())), f, ensure_ascii=False, indent=1)


def covered(s, d):
    if s in d or not fig_en.has_words(s):
        return True
    s2 = fig_en.decimal_point(s)
    if s2 in d or not fig_en.has_words(s2):
        return True
    if "\n" in s2:
        return all(p in d or not fig_en.has_words(p) for p in s2.split("\n"))
    return False


def mancanti(runs):
    d = load_dic()
    base = fig_en.BASE
    runs = runs or sorted(p.name for p in base.iterdir() if p.is_dir())
    miss = {}
    for r in runs:
        for fig, strings in fig_en.collected(r).items():
            for s in strings:
                if not covered(s, d):
                    miss.setdefault(s, []).append(f"{r}/{fig}")
    with open(TODO, "w", encoding="utf-8") as f:
        json.dump({s: "" for s in sorted(miss)}, f, ensure_ascii=False, indent=1)
    print(f"{len(miss)} stringhe senza traduzione -> {TODO}")
    return miss


def unisci(path):
    d = load_dic()
    new = json.load(open(path, encoding="utf-8"))
    n = 0
    for k, v in new.items():
        if v and k not in d:
            d[k] = v; n += 1
    save_dic(d)
    print(f"aggiunte {n} voci; dizionario: {len(d)} voci")


def render(run, dest, names=None):
    d = load_dic()
    if dest == "accanto":
        dest = None
    elif isinstance(dest, str):
        dest = Path(dest)
    recs = fig_en.render(run, d, dest=dest, names=names)
    bad = [r for r in recs if not r["ok"] or r.get("missing")]
    for r in recs:
        print(("ok " if r["ok"] and not r.get("missing") else "!! ") + r["fig"], r.get("out", r.get("errore")),
              ("mancano: " + str(r.get("missing"))) if r.get("missing") else "")
    log = fig_en.BASE / run / "render.jsonl"
    with open(log, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return recs, bad


def provini(out, files, ncol=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    files = list(files)
    nrow = (len(files) + ncol - 1) // ncol
    fig, axs = plt.subplots(nrow, ncol, figsize=(6.5 * ncol, 4.6 * nrow))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, f in zip(axs.ravel(), files):
        ax.imshow(mpimg.imread(f))
        ax.set_title(Path(f).name, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)
    print("provini ->", out)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "mancanti":
        mancanti(args)
    elif cmd == "unisci":
        unisci(args[0])
    elif cmd == "render":
        render(args[0], args[1], args[2:] or None)
    elif cmd == "render_map":                           # render_map RUN RADICE_ORIGINALI RADICE_USCITE [NOMI...]
        src_root, dst_root = Path(args[1]).resolve(), Path(args[2])
        def _dest(orig, src_root=src_root, dst_root=dst_root):
            rel = Path(orig).resolve().relative_to(src_root)
            return dst_root / rel.parent / f"{rel.stem}_en{rel.suffix}"
        render(args[0], _dest, args[3:] or None)
    elif cmd == "provini":
        provini(args[0], args[1:])
    else:
        raise SystemExit(cmd)

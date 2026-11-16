"""Versioni inglesi delle figure (`<nome>_en.png`), senza rifare i calcoli.

Due funzioni:

- `install(run)` sostituisce `matplotlib.figure.Figure.savefig`: la figura si salva come prima e, in più, si salva il
  suo pickle in ~/tesi_h1_work/fig_en/<run>/ (fuori dal repo) con i parametri del salvataggio, e tutte le sue
  stringhe visibili si aggiungono al file di raccolta `stringhe.jsonl` della stessa cartella. Un errore nel pickle o
  nella raccolta non ferma mai il salvataggio vero: si annota in `errori.jsonl`.
- `render(run, dizionario)` ricarica i pickle, sostituisce i testi con il dizionario e salva `<nome>_en.png` accanto
  all'originale (o in un'altra cartella), con lo stesso dpi e lo stesso bbox.

Testi coperti: titoli, suptitle, etichette degli assi, legende, annotazioni, testi liberi, etichette delle colorbar,
celle delle tabelle (tutti oggetti `Text`), e le etichette dei tick, che non bastano come `Text`: quelle fisse stanno
nei formatter (`FixedFormatter.seq`), quelle degli assi categoriali nelle unità (`UnitData._mapping`).

Numeri: la virgola decimale dentro le stringhe diventa punto solo nella forma cifre,cifre isolata (non preceduta da
"cifra," e non seguita da ",cifra"): "0,5" -> "0.5", ma "4,7,10,12" resta (gli elenchi vanno nel dizionario).
"""
from __future__ import annotations

import json
import os
import pickle
import re
import time
from pathlib import Path

WORK = Path.home() / "tesi_h1_work"
BASE = Path(os.environ.get("TESI_FIG_EN", WORK / "fig_en"))

_ORIG_SAVEFIG = None
_RUN = None
_DEC = re.compile(r"(?<![\d,.])(\d+),(\d+)(?![\d]|,\d)")


# --------------------------------------------------------------------------------------------
# Raccolta delle stringhe
# --------------------------------------------------------------------------------------------
def _formatters(fig):
    """(asse, quale, formatter) di tutti gli assi della figura, colorbar comprese."""
    out = []
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
            if axis is None:
                continue
            for which in ("major", "minor"):
                fmt = axis.get_major_formatter() if which == "major" else axis.get_minor_formatter()
                out.append((axis, which, fmt))
    return out


def _tick_dict(fmt):
    """Il dizionario posizione -> etichetta dietro un FuncFormatter di set_ticklabels (matplotlib >= 3.5), o None."""
    import functools
    func = getattr(fmt, "func", None)
    if isinstance(func, functools.partial) and getattr(func.func, "__name__", "") == "_format_with_dict" and func.args:
        return func.args[0] if isinstance(func.args[0], dict) else None
    return None


def _texts(fig):
    """Gli oggetti Text della figura, ognuno una volta sola, comprese le celle delle tabelle."""
    from matplotlib.table import Table
    from matplotlib.text import Text
    seen, out = set(), []
    objs = list(fig.findobj(Text))
    for tab in fig.findobj(Table):
        objs += [c.get_text() for c in tab.get_celld().values()]
    for t in objs:
        if id(t) not in seen:
            seen.add(id(t)); out.append(t)
    return out


def strings_of(fig) -> list[str]:
    """Tutte le stringhe visibili di una figura già disegnata (testi, tick fissi, categorie)."""
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter
    seen, out = set(), []

    def add(s):
        if isinstance(s, str) and s.strip() and s not in seen:
            seen.add(s); out.append(s)

    for t in _texts(fig):
        try:
            if t.get_visible():
                add(t.get_text())
        except Exception:
            pass
    for axis, _, fmt in _formatters(fig):
        if isinstance(fmt, FixedFormatter):
            for s in fmt.seq:
                add(str(s))
        td = _tick_dict(fmt)
        if td:
            for s in td.values():
                add(str(s))
        units = getattr(axis, "units", None)
        mapping = getattr(units, "_mapping", None)
        if mapping:
            for s in mapping:
                add(str(s))
    return out


# --------------------------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------------------------
def _log(name, rec):
    try:
        d = BASE / _RUN
        d.mkdir(parents=True, exist_ok=True)
        with open(d / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


_RC_SKIP = ("backend", "interactive", "webagg.", "keymap.", "toolbar", "savefig.directory", "figure.max_open_warning",
            "timezone", "date.", "animation.", "_internal")


def _rc_snapshot():
    """I parametri di stile attivi (rcParams) che si possono salvare in JSON: dal font.size dipendono anche i tick."""
    import matplotlib as mpl
    out = {}
    for k, v in mpl.rcParams.items():
        if k.startswith(_RC_SKIP):
            continue
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            pass
    return out


def _after_save(fig, fname, kwargs):
    import matplotlib as mpl
    if not isinstance(fname, (str, os.PathLike)):
        return                                              # salvataggi su buffer: niente versione inglese
    path = Path(fname).expanduser().resolve()
    stem = path.stem
    if stem.endswith("_en"):
        return
    d = BASE / _RUN
    d.mkdir(parents=True, exist_ok=True)
    dpi = kwargs.get("dpi", mpl.rcParams["savefig.dpi"])
    if dpi == "figure" or dpi is None:
        dpi = fig.dpi
    meta = {"orig": str(path), "dpi": float(dpi), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "kwargs": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v))
                       for k, v in kwargs.items() if k != "dpi"},
            "rc": _rc_snapshot()}                           # lo stile attivo al salvataggio: il render lo rimette
    try:
        strings = strings_of(fig)
    except Exception as e:                                  # pragma: no cover
        strings = []
        _log("errori.jsonl", {"fig": stem, "fase": "stringhe", "errore": repr(e)})
    _log("stringhe.jsonl", {"fig": stem, "orig": str(path), "strings": strings})
    try:
        with open(d / f"{stem}.pkl", "wb") as f:
            pickle.dump(fig, f)
        meta["pickle"] = True
    except Exception as e:
        meta["pickle"] = False
        meta["errore_pickle"] = repr(e)[:500]
        _log("errori.jsonl", {"fig": stem, "fase": "pickle", "errore": repr(e)[:500]})
        try:
            (d / f"{stem}.pkl").unlink(missing_ok=True)
        except Exception:
            pass
    with open(d / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


def install(run: str):
    """Da chiamare all'inizio di un notebook o di uno script: ogni savefig salva anche pickle e stringhe."""
    global _ORIG_SAVEFIG, _RUN
    import functools
    import matplotlib.pyplot  # noqa: F401  (pyplot controlla il nome di Figure.savefig quando si importa: prima del cambio)
    from matplotlib.figure import Figure
    _RUN = run
    (BASE / run).mkdir(parents=True, exist_ok=True)
    if _ORIG_SAVEFIG is None:
        _ORIG_SAVEFIG = Figure.savefig

    @functools.wraps(_ORIG_SAVEFIG)
    def savefig(self, fname, *args, **kwargs):
        out = _ORIG_SAVEFIG(self, fname, *args, **kwargs)
        try:
            _after_save(self, fname, kwargs)
        except Exception as e:                              # mai fermare il notebook per la versione inglese
            _log("errori.jsonl", {"fig": str(fname), "fase": "after_save", "errore": repr(e)[:500]})
        return out

    Figure.savefig = savefig
    return BASE / run


def uninstall():
    from matplotlib.figure import Figure
    if _ORIG_SAVEFIG is not None:
        Figure.savefig = _ORIG_SAVEFIG


# --------------------------------------------------------------------------------------------
# Traduzione
# --------------------------------------------------------------------------------------------
def load_dictionary(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def decimal_point(s: str) -> str:
    return _DEC.sub(r"\1.\2", s)


_MATH_CMD = re.compile(r"\\(mathdefault|mathregular|times|cdot|minus|mathrm|mathit|,|;|!)")


def has_words(s: str) -> bool:
    """Vero se la stringa contiene lettere fuori dai comandi di formato del mathtext ($\\mathdefault{10^{2}}$: no)."""
    return bool(re.search(r"[A-Za-zÀ-ÿ]", _MATH_CMD.sub("", s)))


class Translator:
    """Traduce una stringa: prima il dizionario sulla stringa intera, poi la virgola decimale, poi riga per riga."""

    def __init__(self, dictionary: dict):
        self.d = dictionary
        self.done = set(dictionary.values())                # già tradotte (un oggetto visto due volte)
        self.missing: set[str] = set()
        self.decimals: list[tuple[str, str]] = []

    def __call__(self, s):
        if not isinstance(s, str) or not s.strip():
            return s
        if s in self.d:
            return self.d[s]
        if s in self.done:
            return s
        s2 = decimal_point(s)
        if s2 != s:
            self.decimals.append((s, s2))
            if s2 in self.d:
                return self.d[s2]
        if not has_words(s2):
            return s2                                       # solo numeri e simboli
        if "\n" in s2:
            parts = s2.split("\n")
            if all((p in self.d) or not has_words(p) for p in parts):
                return "\n".join(self.d.get(p, p) for p in parts)
        self.missing.add(s)
        return s2


def translate_figure(fig, tr: Translator):
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter
    for t in _texts(fig):
        txt = t.get_text()
        if txt:
            new = tr(txt)
            if new != txt:
                t.set_text(new)
    done_fmt, done_units = set(), set()
    for axis, which, fmt in _formatters(fig):
        if isinstance(fmt, FixedFormatter) and id(fmt) not in done_fmt:
            done_fmt.add(id(fmt))
            fmt.seq = [tr(str(x)) for x in fmt.seq]
        td = _tick_dict(fmt)
        if td and id(td) not in done_fmt:
            done_fmt.add(id(td))
            for k in list(td):
                td[k] = tr(str(td[k]))
        units = getattr(axis, "units", None)
        mapping = getattr(units, "_mapping", None)
        if mapping and id(mapping) not in done_units:      # stesso dizionario del formatter e del locator: si cambia sul posto
            done_units.add(id(mapping))
            items = list(mapping.items())
            mapping.clear()
            for k, v in items:
                mapping[tr(str(k))] = v
    return fig


def render(run: str, dictionary, dest=None, names=None, base=None, suffix="_en") -> list[dict]:
    """Ricarica i pickle di `run`, traduce e salva `<nome>_en.png`.

    dest: None = accanto all'originale; una cartella = lì; una funzione Path -> Path = percorso di uscita.
    names: solo queste figure (stem). Restituisce un elenco di record (figura, uscita, testi senza traduzione).
    """
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    uninstall()
    d = Path(base or BASE) / run
    dic = dictionary if isinstance(dictionary, dict) else load_dictionary(dictionary)
    out = []
    for meta_p in sorted(d.glob("*.json")):
        stem = meta_p.stem
        if names is not None and stem not in names:
            continue
        meta = json.load(open(meta_p, encoding="utf-8"))
        pk = d / f"{stem}.pkl"
        rec = {"fig": stem, "orig": meta["orig"], "ok": False}
        if not meta.get("pickle") or not pk.exists():
            rec["errore"] = meta.get("errore_pickle", "pickle mancante")
            out.append(rec); continue
        orig = Path(meta["orig"])
        if dest is None:
            target = orig.with_name(f"{orig.stem}{suffix}{orig.suffix}")
        elif callable(dest):
            target = Path(dest(orig))
        else:
            target = Path(dest) / f"{orig.stem}{suffix}{orig.suffix}"
        try:
            with open(pk, "rb") as f:
                fig = pickle.load(f)
            tr = Translator(dic)
            translate_figure(fig, tr)
            kw = {k: v for k, v in meta.get("kwargs", {}).items()
                  if k in ("bbox_inches", "pad_inches", "facecolor", "edgecolor", "transparent")}
            if kw.get("bbox_inches") not in (None, "tight"):
                kw.pop("bbox_inches", None)
            target.parent.mkdir(parents=True, exist_ok=True)
            rc = {}
            for k, v in meta.get("rc", {}).items():           # lo stile del salvataggio originale (font, tick, griglie)
                try:
                    matplotlib.rcParams.validate[k](v)
                    rc[k] = v
                except Exception:
                    pass
            with matplotlib.rc_context(rc):
                fig.savefig(target, dpi=meta["dpi"], **kw)
            plt.close(fig)
            rec.update(ok=True, out=str(target), missing=sorted(tr.missing), decimals=tr.decimals)
        except Exception as e:
            rec["errore"] = repr(e)[:500]
        out.append(rec)
    return out


def collected(run: str, base=None) -> dict[str, list[str]]:
    """{figura: stringhe} dall'ultimo salvataggio di ogni figura del run."""
    d = Path(base or BASE) / run
    res = {}
    p = d / "stringhe.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
                res[r["fig"]] = r["strings"]
            except Exception:
                pass
    return res

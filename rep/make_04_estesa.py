"""Notebook del 04 esteso sulla sessione di riferimento (notte del 16/11). Uso: python make_04_estesa.py [--prova]

Come make_04.py (che non si tocca), con queste differenze:
- sorgente ~/tesi_h1_git/notebooks/.src_04_deep.py (stesse 235 celle, stessi tipi della sorgente del 29/10);
- bin di FALCON da io.load_session (`bins="falcon"` al posto di `bins="legacy"` nella cella del caricamento e in
  quella delle sessioni EXTRA del §14d); intestazione SENZA falcon_patch.py (superato: con io.py nuovo sposterebbe i
  bin una seconda volta);
- celle tolte: S2 | S3 | S10 | S11 | S6_ITER, cioè si rimettono il §7-§8 (S7_8) e il §13.5-§15 (S13B_15);
- valori fissati come nella replica: N_ITER 1000, N_ITER_BEH 1000, BEST_CFG (0.05, 0.3, 0.0), N_EP_LF 200, 6 processi
  per LFADS; il §3 e la griglia del §11b NON si rifanno (scelti con i bin vecchi);
- tolti due inserimenti di make_04.py che con il §7 dentro sarebbero sbagliati: GP_7B (il §7b c'è) e la riga
  HI_ACC = {("PCA", 7): ...} di FIX_11B (sovrascriverebbe la tabella completa del §7a);
- uscite con nomi nuovi: 04_rep_estesa.ipynb / .out.ipynb / .pkl e figure in figures_estesa/;
- aggancio delle figure inglesi (tesi_h1.fig_en.install) nella prima cella aggiunta, prima di ogni figura.
--verifica-cache (Passo 0e): lo stesso notebook senza il §7-§8 e il §13.5-§15 (come la replica del 29/10, con GP_7B e
HI_ACC di make_04.py), che NON allena niente: se nelle celle già eseguite dalla replica c'è un modello CEBRA, LFADS o
GPFA da allenare si ferma con "VERIFICA CACHE" e il numero; le impronte non cambiano (si tocca solo il codice che
lancia gli allenamenti, che non entra nelle impronte). Uscite 04_verifica_cache.*, nessuna figura nel repo.
--prova: cache a parte (cache_prova_estesa), 20 passi di CEBRA (anche per le varianti con 500-5000 passi del §7a),
3 epoche di LFADS, 3 iterazioni della GPFA (anche quella del §7b), uscite 04_prova_estesa.*.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from build_nb import build, parse
from cfg04 import S2, S3, S6_ITER, S10, S11
import ast

W = Path.home() / "tesi_h1_work"
REP = W / "rep"
SRC = Path.home() / "tesi_h1_git" / "notebooks" / ".src_04_deep.py"
SID = "19250108T110520"
SMOKE = "--prova" in sys.argv
CHECK = "--verifica-cache" in sys.argv
NAME = "04_prova_estesa" if SMOKE else "04_verifica_cache" if CHECK else "04_rep_estesa"
FIGDIR = "figures_prova_estesa" if SMOKE else "figures_verifica_cache" if CHECK else "figures_estesa"
FIG_RUN = "prova_04_estesa" if SMOKE else "verifica_cache_04" if CHECK else "04_rep_estesa_S1"
SKIP = S2 | S3 | S10 | S11 | S6_ITER
if CHECK:
    from cfg04 import S7_8, S13B_15
    SKIP = SKIP | S7_8 | S13B_15

cells = parse(SRC)
assert len(cells) == 235, len(cells)
lines = open(SRC, encoding="utf-8").read().split("\n")


def stmt(i, name):                                     # l'istruzione della cella i che assegna name (come in make_04.py)
    text = cells[i][1]
    for nd in ast.parse(text).body:
        if isinstance(nd, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in nd.targets):
            return ast.get_source_segment(text, nd)
    raise KeyError(name)


def block(first, last):                                # le righe del sorgente da quella che inizia con first a quella che inizia con last
    a = next(k for k, l in enumerate(lines) if l.startswith(first))
    b = next(k for k in range(a, len(lines)) if lines[k].startswith(last))
    return "\n".join(lines[a:b + 1])


# Come in make_04.py, testo identico (le impronte dei modelli non dipendono da queste celle, ma i valori sì)
LF_GLOBALS = "\n".join([
    "# REPLICA: le impostazioni di LFADS definite nelle celle tolte del §10 (stessi valori)",
    "from joblib.externals.loky import ProcessPoolExecutor",
    "POOL_LF = ProcessPoolExecutor(max_workers=6)                # REPLICA: 6 processi invece di 4 (un thread ciascuno, come nel 04): stessi risultati, più core",
    stmt(124, "CACHE_LF"), "CACHE_LF.mkdir(parents=True, exist_ok=True)", stmt(124, "CLIP_LF"),
    "N_NEU = N_CH                                                # REPLICA: serve solo a costruire SYN_HP; n_in, n_out e il KL li sostituisce REAL_HP",
    stmt(119, "SYN_HP"),
    "if SMOKE:\n    lfads_fit.__defaults__ = (None, 3, 200, 64, CLIP_LF, 'cpu', None, None)   # PROVA: 3 epoche"
    "\n    SYN_HP = dict(SYN_HP, ramp_epochs=1)                     # PROVA: rampe di 1 epoca, sennò con 3 epoche non c'è una versione migliore",
])
# Come in make_04.py, SENZA la riga HI_ACC = {("PCA", 7): ...}: con il §7a dentro, HI_ACC è la sua tabella completa
FIX_11B = "\n".join([
    "# REPLICA: le scelte del §11b, senza rifare la griglia",
    "BEST_CFG = (0.05, 0.3, 0.0)                                 # dropout 0.05, KL × 0.3, CD 0.0",
    "N_EP_LF = 3 if SMOKE else 200                               # epoche per il §12",
    block("SM_RATE = io.smooth_rates(s.spikes", "t_w = (win_ - a0_)"),
])

HEADER = f'''# ===== REPLICA ESTESA (aggiunta, notte del 16/11): sessione {SID}, bin di FALCON =====
# I bin di FALCON vengono da io.load_session(bins="falcon") (io.py dal 30/10); niente falcon_patch.py.
SID = "{SID}"
REP = Path("{REP}") / SID                                  # risultati e figure di questa sessione
REP.mkdir(parents=True, exist_ok=True)
SESS = ROOT / f"data/raw/sub-HumanPitt-held-in-calib/sub-HumanPitt-held-in-calib_ses-{{SID}}.nwb"
FIGS = REP / "{FIGDIR}"; FIGS.mkdir(exist_ok=True)          # figure nuove: le figure del 29/10 restano intatte
OUT_NAME = "{NAME}"
SMOKE = {SMOKE}
from tesi_h1 import fig_en                                  # versioni inglesi: pickle e stringhe di ogni figura salvata
print("fig_en:", fig_en.install("{FIG_RUN}"))
assert "bins" in io.load_session.__code__.co_varnames, "io.py senza il parametro bins"'''

SMOKE_CEBRA = '''if SMOKE:                                                   # PROVA: anche le varianti con 500-5000 passi del §7a fanno 20 passi
    _run_cebra_cached_full = run_cebra_cached
    def run_cebra_cached(jobs, fn=None):
        jobs = [dict(j, cfg=dict(j["cfg"], max_iterations=min(j["cfg"].get("max_iterations", 20), 20))) for j in jobs]
        return _run_cebra_cached_full(jobs, fn)'''

# Memoria (aggiunto il 16/11 dopo la prima prova): i processi del gruppo di CEBRA (POOL, 2) e di LFADS (POOL_LF, 6)
# restano vivi per tutto il notebook e crescono a ogni allenamento (nella prova ~3 GB ciascuno per CEBRA, finiti nello
# swap, che sta sullo stesso disco). Qui si rinnovano a blocchi: stessi allenamenti, stesso ordine dei risultati,
# stesse impronte (run_cebra e run_lfads_cached non entrano in job_key / lf_key).
POOL_CEBRA_RENEW = """# REPLICA ESTESA (notte del 16/11): i 2 processi di CEBRA si rinnovano ogni 30 allenamenti (memoria)
_run_cebra_pool = run_cebra
def run_cebra(jobs, fn=None):
    global POOL
    out = []
    for i_ in range(0, len(jobs), 30):
        out += _run_cebra_pool(jobs[i_:i_ + 30], fn)
        POOL.shutdown(wait=True)
        POOL = ProcessPoolExecutor(max_workers=2)
    return out"""
POOL_LF_RENEW = """# REPLICA ESTESA (notte del 16/11): i 6 processi di LFADS si rinnovano ogni 60 allenamenti (memoria)
_run_lfads_cached_pool = run_lfads_cached
def run_lfads_cached(jobs):
    global POOL_LF
    out = []
    for i_ in range(0, len(jobs), 60):
        out += _run_lfads_cached_pool(jobs[i_:i_ + 60])
        POOL_LF.shutdown(wait=True)
        POOL_LF = ProcessPoolExecutor(max_workers=6)
    return out"""

ins = {3: [HEADER],
       27: [POOL_CEBRA_RENEW],
       135: [POOL_LF_RENEW],
       51: ["N_ITER = 20 if SMOKE else 1000                            # REPLICA: il numero di passi del §3.2"],
       76: ["N_ITER_BEH = 20 if SMOKE else 1000                        # REPLICA: il numero di passi del §6.2"],
       85: [SMOKE_CEBRA],
       134: [LF_GLOBALS],
       155: [FIX_11B],
       158: ["if SMOKE:\n    gpfa_cached.__defaults__ = (K_PCA, 3)                # PROVA: 3 iterazioni della GPFA"]}

replace = {
    0: [("# **Bin di prima del 30/10/2026 (`bins=\"legacy\"`).** Questo notebook carica i dati con",
         "# **Bin di prima del 30/10/2026 (`bins=\"legacy\"`).** *(Nella replica estesa del 16/11 no: qui i dati si caricano "
         "con `bins=\"falcon\"`; il paragrafo vale per il 04 originale.)* Il 04 originale carica i dati con")],
    4: [('s = io.load_session(SESS, bins="legacy")', 's = io.load_session(SESS, bins="falcon")')],
    38: [('CACHE = Path.home() / "tesi_h1_work" / "cache_04"',
          'CACHE = (REP / "cache_prova_estesa") if SMOKE else Path.home() / "tesi_h1_work" / "cache_04"  # REPLICA: in prova, cache a parte')],
    90: [("x_dim=K_PCA, bin_width=20.0, em_max_iters=500, tau_init=100.0)",
          "x_dim=K_PCA, bin_width=20.0, em_max_iters=(3 if SMOKE else 500), tau_init=100.0)  # REPLICA: 3 iterazioni in prova")],
    224: [('SESS.name.replace("19250108T110520", sid), bins="legacy")',
           'SESS.name.replace("19250108T110520", sid), bins="falcon")')],
}

if CHECK:
    GP_7B = ("# VERIFICA CACHE: dal §7b, solo la GPFA per blocco (X_GP), come GP_7B di make_04.py\n"
             + block("Zc = StandardScaler().fit_transform(s.spikes", 'print(f"Fattori GPFA:'))
    NO_CEBRA = """# VERIFICA CACHE: nessun allenamento CEBRA (run_cebra non entra nelle impronte)
def run_cebra(jobs, fn=None):
    if len(jobs):
        raise RuntimeError(f"VERIFICA CACHE: {len(jobs)} allenamenti CEBRA da fare")
    return []"""
    NO_LFADS = """# VERIFICA CACHE: nessun allenamento LFADS (POOL_LF non entra nelle impronte)
class _NoPool:
    def submit(self, *a, **k):
        raise RuntimeError("VERIFICA CACHE: allenamento LFADS da fare")
POOL_LF = _NoPool()"""
    ins[39] = [NO_CEBRA]
    ins[99] = [GP_7B]
    ins[135] = [NO_LFADS]
    ins[155] = [FIX_11B + '\nHI_ACC = {("PCA", 7): decode_map(INP_PC, emb_pca(7))}       # come in make_04.py']
    replace[157] = [("fits = Parallel(n_jobs=3)(delayed(gpfa_fit_whole)(seg_sets[i], x_dim, iters) for i in todo)",
                     "assert not todo, f'VERIFICA CACHE: {len(todo)} GPFA da stimare'; fits = []")]

# Il FOOTER di build_nb salva in un solo pkl numeri, tabelle, dizionari e array (~0,8-1 GB). Nella prova del 16/11 il
# disco si è riempito proprio lì e il notebook eseguito non si è salvato. Qui: prima un pkl piccolo (numeri, tabelle e
# i dizionari che pesano meno di 50 MB), poi il pkl completo come nel FOOTER, solo se dopo resterebbero almeno 2 GB
# liberi; se la scrittura fallisce si cancella il file parziale, così run_nb.py può salvare il notebook eseguito.
FOOTER_SAFE = '''# ===== REPLICA ESTESA (aggiunta): salva i numeri e le tabelle del notebook (prima il pkl piccolo, poi quello completo) =====
import pickle, numbers, os, shutil
_num = {k: float(v) for k, v in globals().items() if not k.startswith("_") and isinstance(v, numbers.Real) and not isinstance(v, bool)}
_tabs = {k: v for k, v in globals().items() if not k.startswith("_") and isinstance(v, pd.DataFrame)}
_dicts, _big = {}, []
for k, v in list(globals().items()):                         # dizionari di risultati (accuratezze, misure): solo se si salvano
    if not k.startswith("_") and isinstance(v, dict) and k.isupper():
        try:
            _b = pickle.dumps(v)
        except Exception:
            continue
        (_dicts.__setitem__(k, v) if len(_b) < 50_000_000 else _big.append(k))
        del _b
with open(REP / f"{OUT_NAME}_numeri.pkl", "wb") as f:
    pickle.dump(dict(numbers=_num, tables=_tabs, dicts=_dicts, dizionari_grandi_esclusi=_big), f)
print(f"pkl piccolo: {len(_num)} numeri, {len(_tabs)} tabelle, {len(_dicts)} dizionari (esclusi perché > 50 MB: {_big})")
_arrs = {k: v for k, v in globals().items() if not k.startswith("_") and isinstance(v, np.ndarray) and v.size <= 2_000_000}
_need = (sum(v.nbytes for v in _arrs.values()) + 50e6 * len(_big)) / 1e9 + 0.3
_free = shutil.disk_usage(REP).free / 1e9
_path = REP / f"{OUT_NAME}.pkl"
if _free - _need < 2.0:
    print(f"pkl completo NON scritto: liberi {_free:.1f} GB, ne servirebbero circa {_need:.1f} lasciando almeno 2 GB")
else:
    try:
        _dicts_all = {**_dicts, **{k: globals()[k] for k in _big}}
        with open(_path, "wb") as f:
            pickle.dump(dict(numbers=_num, tables=_tabs, arrays=_arrs, dicts=_dicts_all), f)
        print(f"salvati {len(_num)} numeri, {len(_tabs)} tabelle, {len(_arrs)} array, {len(_dicts_all)} dizionari in {_path}")
    except OSError as e:
        if _path.exists():
            _path.unlink()
        print(f"pkl completo NON scritto ({e}); file parziale cancellato")
'''

if __name__ == "__main__":
    from build_nb import FOOTER
    out = REP / SID / f"{NAME}.ipynb"
    n = build(SRC, out, skip=SKIP, replace=replace, insert_before=ins, append=[FOOTER_SAFE],
              title=f"# REPLICA ESTESA del 04 sulla sessione {SID}\n\nBin di FALCON (io.load_session, `bins=\"falcon\"`); "
                    "stessi iperparametri del 04 e della replica del 29/10, senza le sweep del §3 e del §11b; con il §7-§8 e "
                    "il §13.5-§15. Generato da rep/make_04_estesa.py (notte del 16/11).")
    print(SID, n, "celle ->", out)

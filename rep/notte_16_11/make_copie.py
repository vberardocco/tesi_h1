"""Copie da eseguire per le figure inglesi (notte del 16/11, Passi 3c e 3d). Uso: python make_copie.py NOME [NOME ...]

Ogni copia ha l'aggancio delle figure (tesi_h1.fig_en.install) prima di ogni figura e salva le figure in una cartella
nuova: le figure esistenti (figures/, rep/<sid>/figures/) non si toccano. Nessuna copia scrive nel registro.

- nb01, nb02, nb03: copie dei .ipynb del repo (notebooks/01_dataset_exploration, 02_new, 03_geometric), non dei .src,
  perché l'utente modifica i .ipynb a mano. Bin di FALCON (default di io.load_session dal 30/10). Prima cella
  aggiunta: fig_en.install("run_<nb>"); dopo la cella di setup: FIGS = ~/tesi_h1_work/fig_en/run_<nb>/.
- nb04leg: copia di notebooks/04_deep.ipynb (bins="legacy", dalla cache_04, RETRAIN False) per le figure del §2, §3,
  §10 e §11; con guardie che fermano il notebook se un modello CEBRA, LFADS o GPFA non è già su disco.
- rep02_<sid>: il 02_rep di make_02.py (stessa sorgente, stesse celle) con un'intestazione SENZA falcon_patch.py
  (con io.py nuovo sposterebbe i bin due volte), FIGS nuova, senza FOOTER.
- rep04_<sid> (S2, S5): il 04_rep di make_04.py come sopra, con le guardie "niente da allenare".
"""
import ast
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_nb import build, parse  # noqa: E402
from cfg04 import skip as skip04  # noqa: E402

W = Path.home() / "tesi_h1_work"
REP = W / "rep"
GIT = Path.home() / "tesi_h1_git"
OUT = REP / "notte_16_11" / "nb"
FIGEN = W / "fig_en"
SIDS = ["19250108T110520", "19250113T120811", "19250120T115044"]

HOOK = '''# ===== COPIA PER LE FIGURE INGLESI (notte del 16/11): aggancio di tesi_h1.fig_en =====
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P.home() / "tesi_h1_work" / "src"))
from tesi_h1 import fig_en as _fig_en
print("fig_en:", _fig_en.install("{run}"))'''

FIGS_REDIRECT = '''# COPIA (notte del 16/11): figure in una cartella nuova, figures/ non si tocca
FIGS = Path.home() / "tesi_h1_work" / "fig_en" / "{run}"
FIGS.mkdir(parents=True, exist_ok=True)
print("FIGS ->", FIGS)'''

NO_CEBRA = """# GUARDIA (notte del 16/11): niente allenamenti CEBRA (run_cebra non entra nelle impronte)
def run_cebra(jobs, fn=None):
    if len(jobs):
        raise RuntimeError(f"GUARDIA: {len(jobs)} allenamenti CEBRA da fare")
    return []"""
NO_LFADS = """# GUARDIA (notte del 16/11): niente allenamenti LFADS (POOL_LF non entra nelle impronte)
class _NoPool:
    def submit(self, *a, **k):
        raise RuntimeError("GUARDIA: allenamento LFADS da fare")
POOL_LF = _NoPool()"""
# Per la copia del 04 originale (nb04leg): il §2 e il §10 allenano CEBRA e LFADS sui dati sintetici fuori dalla cache
# a ogni esecuzione (run_cebra e POOL_LF.submit diretti, come nel notebook). Le guardie controllano solo le vie con la
# cache: se un modello che il notebook rilegge dalla cache_04 non c'è, si fermano.
KEY_CEBRA = """# GUARDIA (notte del 16/11): niente allenamenti CEBRA dalla cache (si ferma se un modello non è su disco)
_run_cebra_cached_guard = run_cebra_cached
def run_cebra_cached(jobs, fn=None):
    miss = [j for j in jobs if RETRAIN or not (CACHE / f"{job_key(j, fn)}.npz").exists()]
    if miss:
        raise RuntimeError(f"GUARDIA: {len(miss)} allenamenti CEBRA da fare")
    return _run_cebra_cached_guard(jobs, fn)"""
KEY_LFADS = """# GUARDIA (notte del 16/11): niente allenamenti LFADS dalla cache (si ferma se un modello non è su disco)
_run_lfads_cached_guard = run_lfads_cached
def run_lfads_cached(jobs):
    miss = [j for j in jobs if RETRAIN or not (CACHE_LF / f"{lf_key(j)}.npz").exists()]
    if miss:
        raise RuntimeError(f"GUARDIA: {len(miss)} allenamenti LFADS da fare")
    return _run_lfads_cached_guard(jobs)"""
# Per la copia del 02_new (nb02): l'ultima cella indicizza la durata delle fasi con round(start_time / BIN_S), che è
# l'indice di io.phase_windows solo con i bin vecchi; con i bin di FALCON le finestre cominciano un bin più avanti e la
# cella si ferma con KeyError (3 tentativi della notte, 01:33-02:12). io.time_to_bin è la funzione che usa
# io.phase_windows: con i bin vecchi dà lo stesso indice di prima, con quelli di FALCON quello giusto.
DUR_OLD = "dur_at = {int(round(e.start_time / BIN_S)): e.dur"
DUR_NEW = "dur_at = {io.time_to_bin(s, e.start_time): e.dur"
DUR_NOTE = "# COPIA (notte del 16/11): indice del bin di inizio con io.time_to_bin, come in io.phase_windows (bin di FALCON)\n"
GP_OLD = "fits = Parallel(n_jobs=3)(delayed(gpfa_fit_whole)(seg_sets[i], x_dim, iters) for i in todo)"
GP_NEW = "assert not todo, f'GUARDIA: {len(todo)} GPFA da stimare'; fits = []"


def nb_copy(name, src, run, guards=False):
    nb = nbformat.read(src, as_version=4)
    cells = nb.cells
    setup = next(i for i, c in enumerate(cells) if c.cell_type == "code" and 'FIGS = ROOT / "figures"' in c.source)
    new = []
    for i, c in enumerate(cells):
        if i == 0 or (i == setup and not new):
            pass
        new.append(c)
        if i == setup:
            new.append(new_code_cell(FIGS_REDIRECT.format(run=run)))
        if guards and c.cell_type == "code":
            if c.source.startswith("import hashlib, inspect, json"):
                new.append(new_code_cell(KEY_CEBRA))
            if "def run_lfads_cached(jobs)" in c.source:
                new.append(new_code_cell(KEY_LFADS))
    first_code = next(i for i, c in enumerate(new) if c.cell_type == "code")
    new.insert(first_code, new_code_cell(HOOK.format(run=run)))
    if guards:
        hits = 0
        for c in new:
            if c.cell_type == "code" and GP_OLD in c.source:
                c.source = c.source.replace(GP_OLD, GP_NEW); hits += 1
            if c.cell_type == "code" and "RETRAIN = True" in c.source:
                raise SystemExit(f"{name}: RETRAIN = True nel notebook")
        assert hits == 1, hits
        assert sum("niente allenamenti LFADS dalla cache" in c.source for c in new) == 1 and sum("niente allenamenti CEBRA dalla cache" in c.source for c in new) == 1
    if name == "02_new_figen":
        hit = [c for c in new if c.cell_type == "code" and DUR_OLD in c.source]
        assert len(hit) == 1, len(hit)
        hit[0].source = DUR_NOTE + hit[0].source.replace(DUR_OLD, DUR_NEW)
    for c in new:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    nb.cells = new
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{name}.ipynb"
    nbformat.write(nb, out)
    print(name, len(new), "celle ->", out)


def header(sid, run, out_name):
    return f'''# ===== COPIA PER LE FIGURE INGLESI (notte del 16/11): sessione {sid}, bin di FALCON da io.py =====
# Come l'intestazione di build_nb.header, ma SENZA falcon_patch.py (con io.py nuovo sposterebbe i bin una seconda volta).
SID = "{sid}"
REP = Path("{REP}") / SID
SESS = ROOT / f"data/raw/sub-HumanPitt-held-in-calib/sub-HumanPitt-held-in-calib_ses-{{SID}}.nwb"
FIGS = Path("{FIGEN}") / "{run}"; FIGS.mkdir(parents=True, exist_ok=True)   # figure nuove; rep/<sid>/figures resta intatta
OUT_NAME = "{out_name}"
SMOKE = False
from tesi_h1 import fig_en
print("fig_en:", fig_en.install("{run}"))'''


def rep02(sid):
    src = W / "notebooks/.src_02_new.py"                  # la sorgente di make_02.py (identica a quella del repo)
    SKIP = {29, 30, 43, 44, 51, 52, 59, 60, 61, 62, 63, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83}
    run = f"02_rep_{sid}"
    out = REP / sid / "02_rep_figen.ipynb"
    n = build(src, out, skip=SKIP,
              insert_before={3: [header(sid, run, "02_rep_figen")],
                             45: ["K_FA = 15                                               # REPLICA: il K scelto nel 02_new (§9.1), senza rifare la CV"],
                             55: ["K_GRID = [10]                                           # REPLICA: il K* del 02_new §9.6 (10), senza rifare la CV"],
                             64: ["D_GP = 25                                               # REPLICA: i fattori scelti nel 02_new (§10.2), senza rifare la CV"]},
              replace={7: [("edges = offset + np.arange(n_bins + 1) * BIN_S",
                            "edges = offset + (np.arange(n_bins + 1) - 1) * BIN_S    # REPLICA: bordi di FALCON, il bin k copre [t_k - 20 ms, t_k)")],
                       66: [("D_TAB = [10, 15, 20, 25, 30]", "D_TAB = [D_GP]                                          # REPLICA: solo il valore scelto")]},
              title=f"# COPIA del 02_rep sulla sessione {sid} per le figure inglesi (notte del 16/11)\n\n"
                    "Come rep/make_02.py, con l'intestazione senza falcon_patch.py e senza il FOOTER.")
    print("rep02", sid, n, "celle ->", out)


def rep04(sid):
    src = W / "notebooks/.src_04_deep.py"                 # la sorgente di make_04.py (quella del 29/10)
    cells = parse(src)
    lines = open(src, encoding="utf-8").read().split("\n")

    def stmt(i, name):
        text = cells[i][1]
        for nd in ast.parse(text).body:
            if isinstance(nd, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in nd.targets):
                return ast.get_source_segment(text, nd)
        raise KeyError(name)

    def block(first, last):
        a = next(k for k, l in enumerate(lines) if l.startswith(first))
        b = next(k for k in range(a, len(lines)) if lines[k].startswith(last))
        return "\n".join(lines[a:b + 1])

    GP_7B = ("# REPLICA: dal §7b, solo la GPFA per blocco (X_GP), che il §12.2 usa come termine di confronto\n"
             + block("Zc = StandardScaler().fit_transform(s.spikes", 'print(f"Fattori GPFA:'))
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
    FIX_11B = "\n".join([
        "# REPLICA: le scelte del §11b, senza rifare la griglia",
        "BEST_CFG = (0.05, 0.3, 0.0)                                 # dropout 0.05, KL × 0.3, CD 0.0",
        "N_EP_LF = 3 if SMOKE else 200                               # epoche per il §12",
        "HI_ACC = {(\"PCA\", 7): decode_map(INP_PC, emb_pca(7))}       # REPLICA: dal §7a, solo la riga della PCA che il §12.2 usa",
        block("SM_RATE = io.smooth_rates(s.spikes", "t_w = (win_ - a0_)"),
    ])
    run = f"04_rep_{sid}"
    ins = {3: [header(sid, run, "04_rep_figen")],
           39: [NO_CEBRA],
           51: ["N_ITER = 20 if SMOKE else 1000                            # REPLICA: il numero di passi del §3.2"],
           99: [GP_7B],
           134: [LF_GLOBALS],
           135: [NO_LFADS],
           155: [FIX_11B],
           158: ["if SMOKE:\n    gpfa_cached.__defaults__ = (K_PCA, 3)                # PROVA: 3 iterazioni della GPFA"]}
    out = REP / sid / "04_rep_figen.ipynb"
    n = build(src, out, skip=skip04(False), replace={157: [(GP_OLD, GP_NEW)]}, insert_before=ins,
              title=f"# COPIA del 04_rep sulla sessione {sid} per le figure inglesi (notte del 16/11)\n\n"
                    "Come rep/make_04.py, con l'intestazione senza falcon_patch.py, senza il FOOTER e con guardie che "
                    "fermano il notebook se un modello non è già su disco.")
    print("rep04", sid, n, "celle ->", out)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "nb01":
            nb_copy("01_dataset_exploration_figen", GIT / "notebooks/01_dataset_exploration.ipynb", "run_01")
        elif name == "nb02":
            nb_copy("02_new_figen", GIT / "notebooks/02_new.ipynb", "run_02new")
        elif name == "nb03":
            nb_copy("03_geometric_figen", GIT / "notebooks/03_geometric.ipynb", "run_03")
        elif name == "nb04leg":
            nb_copy("04_deep_legacy_figen", GIT / "notebooks/04_deep.ipynb", "run_04_legacy", guards=True)
        elif name.startswith("rep02_"):
            rep02(name.split("_", 1)[1])
        elif name.startswith("rep04_"):
            rep04(name.split("_", 1)[1])
        else:
            raise SystemExit(f"nome sconosciuto: {name}")

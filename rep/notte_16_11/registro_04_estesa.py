"""Numeri della slide 10 segnati "bin legacy" e VAE del §14.5: valore vecchio → nuovo, e registro (notte del 16/11, Passo 2d).

Vecchio: le uscite di notebooks/04_deep.ipynb (bin vecchi), lette con le stesse espressioni di scripts/soglia_slide_dati.py.
Nuovo: le uscite del 04 esteso (rep/19250108T110520/04_rep_estesa.out.ipynb, bin di FALCON), con le stesse espressioni.
Il picco dello spettro (ctrl_hz) è già nel registro (picco_18hz.py, 18.08 Hz con entrambi i bin).

Uso: python registro_04_estesa.py NUOVO.out.ipynb [--registro]
Senza --registro stampa soltanto la tabella (markdown); con --registro scrive i valori nuovi con results.log_run
(esperimento "replica_04_estesa", session "S1_set_1", bins "falcon"; medie tra i semi, seed vuoto).
"""
import json
import re
import sys
from pathlib import Path

GIT = Path.home() / "tesi_h1_git"
OLD = GIT / "notebooks/04_deep.ipynb"


def nb_out(path, *marcatori):
    nb = json.load(open(path))
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            t = "".join(o.get("text", "")) if "text" in o else "".join(o.get("data", {}).get("text/plain", ""))
            if all(m in t for m in marcatori):
                return t
    raise KeyError(f"{path}: nessuna uscita con {marcatori}")


def cerca(testo, regex, fonte):
    m = re.search(regex, testo, re.S)
    if not m:
        raise KeyError(f"{fonte}: non trovo {regex!r}")
    return float(m.group(1))


def estrai(path):
    """{chiave: valore} dalle uscite di un 04 (stesse espressioni di scripts/soglia_slide_dati.py)."""
    v = {}
    t = nb_out(path, "fase riconosciuta (%), a caso 12.5", "tetto, 12 + 16 trial")
    v["l28_fase_gpfa"] = cerca(t, r"GPFA alla pari\s+[\d.]+\s+([\d.]+)", path)
    v["l28_fase_lfads"] = cerca(t, r"LFADS \(3 semi\)\s+[\d.]+ \([^)]*\)\s+([\d.]+)", path)
    t = nb_out(path, "12 + 16 trial", "bit per spike, 40 nascosti")
    b28 = t[t.index("12 + 16 trial"):]
    v["l28_bps_lfads"] = cerca(b28, r"LFADS \(3 semi\)\s+([\d.]+)", path)
    v["l28_bps_gpfa"] = cerca(b28, r"GPFA alla pari\s+([\d.]+)", path)
    v["l28_bps_smooth"] = cerca(b28, r"smoothing \+ GLM\s+([\d.]+)", path)
    t = nb_out(path, "LFADS con il controller, la sua uscita")
    v["ctrl_bps"] = cerca(t, r"LFADS con il controller, la sua uscita[^\n]*?\s(0\.\d+) \[", path)
    t = nb_out(path, "LFADS con il controller (§14b)", "VAE per bin")
    v["ctrl_fase"] = cerca(t, r"LFADS con il controller \(§14b\)\s+([\d.]+)", path)
    t = nb_out(path, "fase, tetto (%)", "VAE per bin (3 semi)", "nuovi / visti")   # la tabella del §14.5
    vae = [float(x) for x in re.findall(r"VAE per bin \(3 semi\)\s+([\d.]+)", t)]
    if len(vae) != 4:
        raise KeyError(f"{path}: tabella del §14.5 con {len(vae)} valori del VAE invece di 4")
    v["vae_fase_tetto"], v["vae_fase_primi3"], v["vae_bps"], v["vae_nuovi_visti"] = vae
    return v


# chiave: (cifre, method, condition, metrica)
REG = {
    "l28_fase_gpfa": (1, "gpfa_alla_pari", "14d_12+16_trial", "fase_tetto_pct"),
    "l28_fase_lfads": (1, "lfads", "14d_12+16_trial", "fase_tetto_pct"),
    "l28_bps_lfads": (4, "lfads", "14d_12+16_trial", "bps_nascosti"),
    "l28_bps_gpfa": (4, "gpfa_alla_pari", "14d_12+16_trial", "bps_nascosti"),
    "l28_bps_smooth": (4, "smoothing_glm", "14d_12+16_trial", "bps_nascosti"),
    "ctrl_bps": (4, "lfads_controller", "14b_controller", "bps_nascosti"),
    "ctrl_fase": (1, "lfads_controller", "14b_controller", "fase_tetto_pct"),
    "vae_fase_tetto": (1, "vae_per_bin", "14.5_vae_per_bin", "fase_tetto_pct"),
    "vae_fase_primi3": (1, "vae_per_bin", "14.5_vae_per_bin", "fase_primi3_pct"),
    "vae_bps": (4, "vae_per_bin", "14.5_vae_per_bin", "bps_nascosti"),
    "vae_nuovi_visti": (2, "vae_per_bin", "14.5_vae_per_bin", "nuovi_su_visti"),
}
# i valori vecchi come sono in results/soglia/tracciabilita.md (controllo della lettura)
TRACC = {"l28_fase_gpfa": 51.1, "l28_fase_lfads": 51.7, "l28_bps_lfads": 0.0460, "l28_bps_gpfa": 0.0449,
         "l28_bps_smooth": 0.0495, "ctrl_bps": 0.0631, "ctrl_fase": 41.8}


def it(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def main(new, registro=False):
    old, nw = estrai(OLD), estrai(new)
    for k, x in TRACC.items():
        if round(old[k], REG[k][0]) != x:
            sys.exit(f"{k}: il vecchio letto ({old[k]}) non è quello di tracciabilita.md ({x})")
    print("| chiave | vecchio (bin legacy) | nuovo (bin di FALCON) | differenza |")
    print("|---|---|---|---|")
    for k, (nd, *_r) in REG.items():
        print(f"| `{k}` | {it(old[k], nd)} | {it(nw[k], nd)} | {'+' if nw[k] >= old[k] else '−'}{it(abs(nw[k] - old[k]), nd)} |")
    if registro:
        sys.path.insert(0, str(Path.home() / "tesi_h1_work" / "src"))
        from tesi_h1 import results
        for k, (nd, method, cond, metrica) in REG.items():
            results.log_run({metrica: nw[k]}, esperimento="replica_04_estesa", method=method, latent_dim=None, decoder=None,
                            session="S1_set_1", bins="falcon", split=None, condition=cond, fold=None, k_shot=None,
                            H_ms=None, seed=None)
        print(f"scritte nel registro {len(REG)} righe")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    main(Path(a[0]), registro="--registro" in sys.argv)

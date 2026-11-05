"""Passo 1 (R9): gli stimatori di dimensione intrinseca del repo sono corretti?

Genera dati con dimensione nota, senza rumore, immersi in 160 dimensioni, e confronta
le funzioni del repo con tre riferimenti indipendenti:
  - DADApy (gruppo di Laio, autori di TwoNN): Data.compute_id_2NN
  - scikit-dimension: skdim.id.TwoNN e skdim.id.MLE
  - implementazioni di riferimento in questo file (Facco 2017; Levina & Bickel 2005)

Test 1 · Casi con dimensione nota (punti indipendenti).
Test 2 · Finestra di Theiler, su dati in ordine temporale smussati come H1 (sigma 2,5 bin):
         - 3 segnali lenti: la finestra non conta, la stima resta vicina a 3;
         - 160 canali di rumore lento: senza finestra i 10 vicini sono gli istanti
           consecutivi, la MLE misura la traiettoria e scende sotto 2; con la finestra
           sale a valori che non c'entrano con 160. Qui si confronta solo repo contro
           riferimento: il valore "vero" non è stimabile.

Uso (dal repo, con l'ambiente attivo):
    PYTHONPATH=$HOME/tesi_h1_git/src python scripts/verifica_stimatori_id.py --out <cartella>

Prima di lanciarlo, collega le funzioni del repo nell'ADATTATORE qui sotto.
Se una funzione non è collegata, lo script stampa solo i riferimenti.

Librerie esterne: facoltative. Le implementazioni di riferimento di questo file sono
state collaudate il 5/11 contro DADApy 0.3.1 e scikit-dimension 0.5.0 e coincidono alla
seconda cifra decimale (collaudo_riferimenti.md). Non installare DADApy nell'ambiente
della tesi: richiede numpy < 2 e farebbe retrocedere numpy.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from sklearn.neighbors import NearestNeighbors

# =====================================================================
# ADATTATORE: collega qui le funzioni del repo (fase 2, R9).
# Ogni funzione riceve X con forma (n_punti, n_dimensioni) e restituisce un float.
# Lascia "raise NotImplementedError" per le funzioni che il repo non ha.
# =====================================================================


# Collegati a src/tesi_h1/soglia2.py: stima_id (R9) e stime_theiler (R9b).
from tesi_h1 import soglia2  # noqa: E402

_cache_theiler = {}


def _theiler(X, w):
    # stime_theiler calcola TwoNN, MLE10, MLE20 e CorrInt insieme: una chiamata per (X, w), riusata da TwoNN e MLE.
    # Un solo gruppo (una sola "prova"), tempo = indice di riga.
    chiave = (id(X), w)
    if chiave not in _cache_theiler:
        _cache_theiler[chiave] = soglia2.stime_theiler(X, np.zeros(len(X)), np.arange(len(X)), [w])
    return _cache_theiler[chiave]


def twonn_repo(X):
    """TwoNN del repo, senza finestra di Theiler."""
    return soglia2.stima_id(X, "TwoNN")


def mle_repo(X, k=10):
    """MLE (Levina & Bickel) del repo con k vicini, senza finestra di Theiler."""
    if k not in (10, 20):
        raise NotImplementedError  # il repo ha solo MLE10 e MLE20
    return soglia2.stima_id(X, f"MLE{k}")


def twonn_repo_theiler(X, w):
    """TwoNN del repo con finestra di Theiler di w bin (X in ordine temporale)."""
    return _theiler(X, w)[(w, "TwoNN")]


def mle_repo_theiler(X, w, k=10):
    """MLE del repo con finestra di Theiler di w bin (X in ordine temporale)."""
    if k not in (10, 20):
        raise NotImplementedError
    return _theiler(X, w)[(w, f"MLE{k}")]


# =====================================================================
# Riferimenti
# =====================================================================

D_AMBIENTE = 160


def _vicini(X, n_vicini):
    nn = NearestNeighbors(n_neighbors=n_vicini + 1, algorithm="brute").fit(X)
    dist, idx = nn.kneighbors(X)
    return dist[:, 1:], idx[:, 1:]  # tolgo il punto stesso


def _vicini_theiler(X, n_vicini, w):
    """Primi n_vicini a distanza temporale > w (indici di riga = tempo)."""
    if w <= 0:
        return _vicini(X, n_vicini)
    q = n_vicini + 2 * w + 1
    nn = NearestNeighbors(n_neighbors=q + 1, algorithm="brute").fit(X)
    dist, idx = nn.kneighbors(X)
    righe = np.arange(len(X))[:, None]
    fuori = np.abs(idx - righe) > w
    out_d = np.empty((len(X), n_vicini))
    for i in range(len(X)):
        out_d[i] = dist[i, fuori[i]][:n_vicini]
    return out_d, None


def twonn_facco(dist, scarto=0.1):
    """Facco et al. 2017: retta per l'origine su -log(1-F) contro log(mu), scartando il 10% più alto."""
    r1, r2 = dist[:, 0], dist[:, 1]
    ok = r1 > 0
    mu = np.sort(r2[ok] / r1[ok])
    n = len(mu)
    F = np.arange(1, n + 1) / n
    tieni = int(np.floor(n * (1 - scarto)))
    x, y = np.log(mu[:tieni]), -np.log(1 - F[:tieni])
    return float(np.dot(x, y) / np.dot(x, x))


def twonn_massima_verosimiglianza(dist):
    """Variante: stima di massima verosimiglianza di d per f(mu) = d mu^(-d-1)."""
    r1, r2 = dist[:, 0], dist[:, 1]
    ok = r1 > 0
    return float((ok.sum() - 1) / np.log(r2[ok] / r1[ok]).sum())


def mle_levina_bickel(dist, k=10):
    """Levina & Bickel 2005: media delle stime locali, normalizzazione k-1."""
    T = dist[:, :k]
    ok = T[:, 0] > 0
    T = T[ok]
    s = np.log(T[:, k - 1:k] / T[:, : k - 1]).sum(axis=1)
    return float(np.mean((k - 1) / s))


def mle_mackay_ghahramani(dist, k=10):
    """MacKay & Ghahramani 2005: inverso della media degli inversi delle stime locali."""
    T = dist[:, :k]
    ok = T[:, 0] > 0
    T = T[ok]
    s = np.log(T[:, k - 1:k] / T[:, : k - 1]).sum(axis=1)
    return float(1.0 / np.mean(s / (k - 1)))


def dadapy_twonn(X):
    from dadapy import Data

    d = Data(np.ascontiguousarray(X, dtype=float), verbose=False)
    out = d.compute_id_2NN()
    return float(out[0])


def skdim_twonn(X):
    import skdim

    return float(skdim.id.TwoNN().fit(X).dimension_)


def skdim_mle(X, k=10):
    import skdim

    return float(skdim.id.MLE().fit(X, n_neighbors=k).dimension_)


# =====================================================================
# Dati con dimensione nota
# =====================================================================


def immergi(Z, rng, D=D_AMBIENTE):
    """Rotazione casuale: da R^m a R^D senza cambiare le distanze."""
    Q, _ = np.linalg.qr(rng.standard_normal((D, Z.shape[1])))
    return Z @ Q.T


def sfera(n, d, rng):
    """Punti uniformi sulla sfera S^d (dimensione d, immersa in R^(d+1))."""
    Z = rng.standard_normal((n, d + 1))
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)


def casi_noti(n, rng):
    t = rng.uniform(0, 3 * np.pi, n)
    swiss = np.c_[t * np.cos(t), rng.uniform(0, 10, n), t * np.sin(t)]
    return [
        ("cerchio", 1, sfera(n, 1, rng)),
        ("piano (quadrato)", 2, rng.uniform(0, 1, (n, 2))),
        ("swiss roll (curvo)", 2, swiss),
        ("sfera S^3", 3, sfera(n, 3, rng)),
        ("ipercubo 5D", 5, rng.uniform(0, 1, (n, 5))),
        ("sfera S^6 (d di Altan)", 6, sfera(n, 6, rng)),
        ("ipercubo 10D", 10, rng.uniform(0, 1, (n, 10))),
    ]


def traiettoria_lenta(T, d, sigma_bin, rng):
    """d segnali lenti indipendenti (rumore gaussiano smussato), in ordine temporale."""
    from scipy.ndimage import gaussian_filter1d

    Z = gaussian_filter1d(rng.standard_normal((T, d)), sigma_bin, axis=0, mode="wrap")
    return Z / Z.std(axis=0)


# =====================================================================
# Esecuzione
# =====================================================================


_avvisati = set()


def prova(f, *args, **kw):
    try:
        return f(*args, **kw)
    except NotImplementedError:
        return None
    except ImportError as e:  # libreria di riferimento non installata: avviso una volta sola
        if e.name not in _avvisati:
            _avvisati.add(e.name)
            print(f"  (libreria {e.name} non installata: colonna vuota)", file=sys.stderr)
        return None


def fmt(v):
    return "—" if v is None else f"{v:.2f}"


def scarto_rel(a, b):
    if a is None or b is None:
        return None
    return abs(a - b) / max(abs(b), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000, help="punti per caso (test 1)")
    ap.add_argument("--k", type=int, default=10, help="vicini per MLE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".", help="cartella per verifica_id.csv e .md")
    ap.add_argument("--tol", type=float, default=0.05, help="scarto relativo ammesso dai riferimenti")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    righe = []
    print(f"== Test 1 · casi con dimensione nota (n = {a.n}, D = {D_AMBIENTE}, k = {a.k}, seme {a.seed})")
    print(f"{'caso':26s} {'d':>3s} | {'Facco':>6s} {'DADApy':>6s} {'skdim':>6s} {'repo':>6s} | "
          f"{'LB':>6s} {'MG':>6s} {'skdim':>6s} {'repo':>6s} | esito")
    for nome, d_vero, Z in casi_noti(a.n, rng):
        X = immergi(Z, rng)
        dist, _ = _vicini(X, max(a.k, 2))
        r = dict(
            test="1", caso=nome, d_vero=d_vero, w="",
            twonn_facco=twonn_facco(dist),
            twonn_mv=twonn_massima_verosimiglianza(dist),
            twonn_dadapy=prova(dadapy_twonn, X),
            twonn_skdim=prova(skdim_twonn, X),
            twonn_repo=prova(twonn_repo, X),
            mle_lb=mle_levina_bickel(dist, a.k),
            mle_mg=mle_mackay_ghahramani(dist, a.k),
            mle_skdim=prova(skdim_mle, X, a.k),
            mle_repo=prova(mle_repo, X, k=a.k),
        )
        esiti = []
        if r["twonn_repo"] is not None:
            rif = [v for v in (r["twonn_facco"], r["twonn_dadapy"], r["twonn_skdim"], r["twonn_mv"]) if v is not None]
            esiti.append("TwoNN ok" if min(scarto_rel(r["twonn_repo"], v) for v in rif) <= a.tol else "TwoNN DIVERSO")
        if r["mle_repo"] is not None:
            rif = [v for v in (r["mle_lb"], r["mle_mg"], r["mle_skdim"]) if v is not None]
            esiti.append("MLE ok" if min(scarto_rel(r["mle_repo"], v) for v in rif) <= a.tol else "MLE DIVERSO")
        r["esito"] = ", ".join(esiti) if esiti else "solo riferimenti"
        righe.append(r)
        print(f"{nome:26s} {d_vero:3d} | {fmt(r['twonn_facco']):>6s} {fmt(r['twonn_dadapy']):>6s} "
              f"{fmt(r['twonn_skdim']):>6s} {fmt(r['twonn_repo']):>6s} | {fmt(r['mle_lb']):>6s} "
              f"{fmt(r['mle_mg']):>6s} {fmt(r['mle_skdim']):>6s} {fmt(r['mle_repo']):>6s} | {r['esito']}")

    # 12.000 bin come una sessione H1; sigma 2,5 bin = 50 ms con bin da 20 ms
    T, sigma = 12000, 2.5
    scenari = [
        ("3 segnali lenti", 3, immergi(traiettoria_lenta(T, 3, sigma, rng), rng)),
        ("160 canali di rumore lento", 160, traiettoria_lenta(T, D_AMBIENTE, sigma, rng)),
    ]
    print(f"\n== Test 2 · finestra di Theiler (T = {T} bin in ordine temporale, sigma = {sigma} bin)")
    print(f"{'scenario':28s} {'w':>3s} | {'Facco':>6s} {'MV':>6s} {'repo':>6s} | "
          f"{'LB':>6s} {'MG':>6s} {'repo':>6s} | esito")
    for nome, d_vero, X in scenari:
        for w in (0, 1, 3, 5, 10, 20, 40):
            dist, _ = _vicini_theiler(X, max(a.k, 2), w)
            r = dict(
                test="2", caso=nome, d_vero=d_vero, w=w,
                twonn_facco=twonn_facco(dist), twonn_mv=twonn_massima_verosimiglianza(dist),
                twonn_dadapy=None, twonn_skdim=None,
                twonn_repo=prova(twonn_repo_theiler, X, w),
                mle_lb=mle_levina_bickel(dist, a.k), mle_mg=mle_mackay_ghahramani(dist, a.k),
                mle_skdim=None,
                mle_repo=prova(mle_repo_theiler, X, w, k=a.k),
            )
            esiti = []
            if r["twonn_repo"] is not None:
                esiti.append("TwoNN ok" if min(scarto_rel(r["twonn_repo"], r["twonn_facco"]),
                                               scarto_rel(r["twonn_repo"], r["twonn_mv"])) <= a.tol
                             else "TwoNN DIVERSO")
            if r["mle_repo"] is not None:
                esiti.append("MLE ok" if min(scarto_rel(r["mle_repo"], r["mle_lb"]),
                                             scarto_rel(r["mle_repo"], r["mle_mg"])) <= a.tol
                             else "MLE DIVERSO")
            r["esito"] = ", ".join(esiti) if esiti else "solo riferimenti"
            righe.append(r)
            print(f"{nome:28s} {w:3d} | {fmt(r['twonn_facco']):>6s} {fmt(r['twonn_mv']):>6s} "
                  f"{fmt(r['twonn_repo']):>6s} | {fmt(r['mle_lb']):>6s} {fmt(r['mle_mg']):>6s} "
                  f"{fmt(r['mle_repo']):>6s} | {r['esito']}")

    campi = ["test", "caso", "d_vero", "w", "twonn_facco", "twonn_mv", "twonn_dadapy", "twonn_skdim",
             "twonn_repo", "mle_lb", "mle_mg", "mle_skdim", "mle_repo", "esito"]
    with open(os.path.join(a.out, "verifica_id.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=campi)
        wr.writeheader()
        for r in righe:
            wr.writerow({c: ("" if r[c] is None else r[c]) for c in campi})

    diversi = [r for r in righe if "DIVERSO" in r["esito"]]
    collegati = any(r["twonn_repo"] is not None or r["mle_repo"] is not None for r in righe)
    if not collegati:
        verdetto = "Nessuna funzione del repo collegata: stampati solo i riferimenti."
    elif diversi:
        verdetto = (f"Il repo si discosta dai riferimenti in {len(diversi)} righe su {len(righe)} "
                    f"(tolleranza {a.tol:.0%}): controllare l'implementazione prima di interpretare R9.")
    else:
        verdetto = (f"Il repo coincide con almeno un riferimento in tutte le righe (tolleranza {a.tol:.0%}): "
                    "il mancato replicare Altan non dipende da un errore negli stimatori.")
    with open(os.path.join(a.out, "verifica_id.md"), "w") as f:
        f.write("# Verifica degli stimatori di dimensione intrinseca (passo 1, R9)\n\n")
        f.write(f"Parametri: n = {a.n}, D = {D_AMBIENTE}, k = {a.k}, seme {a.seed}, tolleranza {a.tol:.0%}.\n\n")
        f.write("| test | caso | d vero | w | TwoNN Facco | TwoNN DADApy | TwoNN skdim | TwoNN repo | "
                "MLE LB | MLE MG | MLE skdim | MLE repo | esito |\n|" + "---|" * 13 + "\n")
        for r in righe:
            f.write(f"| {r['test']} | {r['caso']} | {r['d_vero']} | {r['w']} | {fmt(r['twonn_facco'])} | "
                    f"{fmt(r['twonn_dadapy'])} | {fmt(r['twonn_skdim'])} | {fmt(r['twonn_repo'])} | "
                    f"{fmt(r['mle_lb'])} | {fmt(r['mle_mg'])} | {fmt(r['mle_skdim'])} | "
                    f"{fmt(r['mle_repo'])} | {r['esito']} |\n")
        f.write(f"\n**Verdetto.** {verdetto}\n")
    print(f"\nVerdetto: {verdetto}")
    print(f"File: {os.path.join(a.out, 'verifica_id.csv')} e .md ({time.time() - t0:.0f} s)")
    print("== FINE")


if __name__ == "__main__":
    main()

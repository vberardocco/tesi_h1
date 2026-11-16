"""Confronto delle uscite stampate tra due notebook eseguiti, cella per cella (notte del 16/11, Passi 2a e 3c).

Per ogni cella di codice del notebook nuovo che ha una cella con lo stesso codice nel notebook di riferimento, confronta
il testo stampato e le tabelle (text/plain). Le righe che dicono solo quanti modelli sono stati allenati o riletti
("Allenamenti: …", "GPFA: … stimate ora") si confrontano a parte: possono cambiare senza che cambino i numeri.

Uso: python confronta_uscite.py RIFERIMENTO.out.ipynb NUOVO.out.ipynb [--fino CELLA_DEL_RIFERIMENTO]
Stampa: celle uguali, celle diverse (con le righe che differiscono), celle senza corrispondente.
"""
import difflib
import re
import sys

import nbformat

CONTA = re.compile(r"^(Allenamenti( LFADS)?: \d+ eseguiti ora, \d+ riletti dal disco|GPFA: \d+ stimate ora, \d+ rilette dal disco)\s*$")


def outs(c):
    r = []
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream":
            r.append(o["text"])
        elif "data" in o and "text/plain" in o["data"]:
            r.append(o["data"]["text/plain"])
        elif o.get("output_type") == "error":
            r.append(f"ERRORE {o.get('ename')}: {o.get('evalue')}")
    return [l for l in "\n".join(r).split("\n") if l.strip()]


def main(ref, new, fino=None):
    a = nbformat.read(ref, 4)
    b = nbformat.read(new, 4)
    A = {}
    for i, c in enumerate(a.cells):
        if c.cell_type == "code" and (fino is None or i <= fino):
            A.setdefault(c.source, (i, outs(c)))
    same = diff = 0
    report = []
    for j, c in enumerate(b.cells):
        if c.cell_type != "code" or c.source not in A:
            continue
        i, la = A[c.source]
        lb = outs(c)
        na = [l for l in la if not CONTA.match(l)]
        nb_ = [l for l in lb if not CONTA.match(l)]
        if na == nb_:
            same += 1
        else:
            diff += 1
            d = [l for l in difflib.unified_diff(na, nb_, lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
            report.append((i, j, c.source.split("\n")[0][:80], d))
    print(f"celle in comune: {same + diff}; uguali (a parte i conteggi degli allenamenti): {same}; diverse: {diff}")
    for i, j, head, d in report:
        print(f"\n== cella {i} del riferimento / {j} del nuovo: {head}")
        print("\n".join(d[:40]) + ("\n…" if len(d) > 40 else ""))
    return same, diff, report


if __name__ == "__main__":
    args = sys.argv[1:]
    fino = None
    if "--fino" in args:
        k = args.index("--fino")
        fino = int(args[k + 1])
        args = args[:k] + args[k + 2:]
    main(args[0], args[1], fino)

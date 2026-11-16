"""Controllo dei file scritti stanotte in cache_04 (notte del 16/11): nessuno troncato dal disco pieno.

I .npz di numpy e i .pt di torch sono archivi zip: si apre ognuno e si verifica il CRC di ogni membro (testzip),
senza caricare torch. Stampa quanti file per tipo, quanti illeggibili e i loro nomi.
Uso: python controlla_cache.py [DA "AAAA-MM-GG HH:MM"]   (predefinito: 2026-11-16 16:30)
"""
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

CACHE = Path.home() / "tesi_h1_work" / "cache_04"
da = datetime.strptime(sys.argv[1] if len(sys.argv) > 1 else "2026-11-16 16:30", "%Y-%m-%d %H:%M").timestamp()
tipi, cattivi = Counter(), []
for f in CACHE.rglob("*"):
    if not f.is_file() or f.stat().st_mtime < da:
        continue
    tipi[f.suffix] += 1
    if f.suffix not in (".npz", ".pt"):
        continue
    try:
        with zipfile.ZipFile(f) as z:
            bad = z.testzip()
        if bad is not None:
            cattivi.append((f, f"membro rovinato: {bad}"))
    except Exception as e:  # noqa: BLE001
        cattivi.append((f, f"{type(e).__name__}: {e}"))
print("file scritti dal", datetime.fromtimestamp(da), dict(tipi))
print("illeggibili:", len(cattivi))
for f, why in cattivi:
    print(" ", f.relative_to(CACHE), "→", why)

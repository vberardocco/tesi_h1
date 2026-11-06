# Slide 10, variante causale: orologio + GPFA con latenti online

Accuratezza bilanciata (%) del classificatore a 10 vicini sulle 8 fasi di movimento, 5 blocchi da 3 trial, caso 12,5%. Offline: latenti F_GP12 del notebook 04 (pezzi da 600 ms, anche bin futuri). Online: stessi parametri GPFA, media a posteriori dai soli 100 bin passati (2 s), sessione come segmento unico. Nullo: latenti scambiati tra i 3 trial di test di ogni blocco; mediana e 95° percentile sui 7776 scambi; p200 = (1 + #{nullo ≥ oss.}) / 201 con il seme 0; p esatto = #{nullo ≥ oss.} / 7776, identità compresa (minimo 1/7776 = 0,00013).

| Sessione | canali | orologio | + GPFA offline | + GPFA online | diff. offline | diff. online | online − offline | nullo offline: mediana [95°] | nullo online: mediana [95°] | p200 offline | p200 online | p esatto offline | p esatto online |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 160 | 50.1 | 71.3 | 69.1 | +21.2 | +19.0 | -2.2 | 51.2 [61.2] | 51.2 [60.3] | 0.0100 | 0.0100 | 0.00051 (4/7776) | 0.00051 (4/7776) |
| S2 | 166 | 47.2 | 73.5 | 72.1 | +26.3 | +25.0 | -1.4 | 47.0 [58.5] | 47.2 [58.1] | 0.0100 | 0.0100 | 0.00013 (1/7776) | 0.00013 (1/7776) |
| S5 | 165 | 63.8 | 75.4 | 72.9 | +11.6 | +9.2 | -2.4 | 61.5 [69.0] | 59.7 [67.8] | 0.0100 | 0.0149 | 0.00026 (2/7776) | 0.00167 (13/7776) |

GPFA da sola (b): S1 49.9 offline, 44.9 online; S2 54.4 offline, 52.3 online; S5 42.6 offline, 43.3 online.
Peso dell'orologio per blocco (offline | online): S1 0.5 4 2 0.5 1 | 1 4 1 1 1; S2 2 2 0.5 1 1 | 1 1 1 1 1; S5 4 2 4 4 4 | 4 4 1 8 4.

**R7** (differenza > 0 e p < 0,05 in tutte e tre le sessioni, sia p200 sia p esatto): offline sì, online sì.

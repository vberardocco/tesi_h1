# Step 1g · Truffatore e Frankenstein (esplorativa, a posteriori)

Commit f46b6c5. Aggiunta il 3/11 dopo aver visto i risultati: non cambia nessun verdetto R1-R7 e non è nelle regole committate. Pipeline 1a; nullo a circular shift, 20 surrogati per estrazione; valori in % della varianza (R1 = primi 12 PC).

## Truffatore (canali scelti solo dalla varianza; non sono valori di H1)

| Sessione | Gruppo | quota dei 12 più variabili (%) | max/min varianza | R1 dati | R1 nullo | dati − nullo |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | A | 79.0 | 131.3 | 79.5 | 79.3 | +0.2 |
| S1 | B | 24.9 | 2.8 | 39.0 | 28.6 | +10.3 |
| S2 | A | 82.4 | 105.0 | 83.0 | 82.7 | +0.3 |
| S2 | B | 25.0 | 2.7 | 38.6 | 28.4 | +10.2 |
| S5 | A | 81.5 | 95.5 | 82.1 | 81.7 | +0.4 |
| S5 | B | 25.3 | 2.5 | 45.1 | 29.5 | +15.6 |

Estrazioni casuali di 66 canali (200): r² tra la quota dei 12 più variabili e R1 sui dati: S1 0.84 (mediane: quota 43.7%, R1 51.6%); S2 0.84 (mediane: quota 44.6%, R1 52.3%); S5 0.66 (mediane: quota 43.5%, R1 54.6%)

## Frankenstein (66 canali, 20 estrazioni; mediana [min-max])

### R1 senza z-score

| Sessione | dati | fasi da trial diversi | nullo | dati − nullo | mescolati − nullo | quota |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 51.4 [47.9-55.2] | 46.8 [42.2-50.6] | 45.3 [40.8-49.0] | +6.2 [+4.6-+7.3] | +1.4 [+0.8-+2.4] | 24% [14%-33%] |
| S2 | 51.7 [49.1-55.4] | 48.4 [44.2-51.8] | 46.0 [42.2-50.2] | +6.1 [+4.2-+7.2] | +2.2 [+1.0-+3.0] | 35% [16%-54%] |
| S5 | 55.0 [50.7-57.2] | 48.6 [43.7-51.2] | 46.6 [41.4-49.3] | +8.6 [+6.5-+11.3] | +2.0 [+1.0-+2.9] | 23% [13%-29%] |

Frankenstein (22 canali da ciascuna sessione, struttura di S1): 46.9 [40.8-50.2]; suo nullo 45.1 [39.1-49.0]; differenza +1.7 [+1.1-+3.0].

### R1 con z-score

| Sessione | dati | fasi da trial diversi | nullo | dati − nullo | mescolati − nullo | quota |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | 31.2 [29.6-33.5] | 27.1 [26.1-28.2] | 24.4 [24.2-24.8] | +6.7 [+5.2-+8.7] | +2.7 [+1.8-+3.5] | 40% [29%-49%] |
| S2 | 31.4 [30.5-33.2] | 28.0 [27.3-29.2] | 24.5 [24.3-24.7] | +7.0 [+6.1-+8.5] | +3.5 [+2.8-+4.6] | 49% [41%-61%] |
| S5 | 32.9 [30.7-35.0] | 27.3 [26.4-28.7] | 24.8 [24.5-25.3] | +8.0 [+6.1-+10.1] | +2.5 [+1.5-+3.6] | 30% [20%-43%] |

Frankenstein (22 canali da ciascuna sessione, struttura di S1): 27.2 [26.5-28.0]; suo nullo 24.4 [24.2-24.5]; differenza +2.8 [+2.2-+3.6].

Casi (canale × segmento, somma sulle 20 estrazioni). Fasi da trial diversi: S1 stessa chiave 283800, stessa fase 1320, trial stesso 0; S2 stessa chiave 277200, stessa fase 1320, trial stesso 0; S5 stessa chiave 278520, stessa fase 1320, trial stesso 0. Frankenstein: stessa chiave 285120, stessa fase 0, media del canale 0.

La quota non è lineare: nel collaudo uno scenario a metà tra compito e struttura interna dà circa il 30%. Le dimensioni sopra il nullo non si contano nelle versioni mescolate (canali che pescano lo stesso trial conservano una piccola correlazione). Mescolando i trial si perde la parte che richiede la registrazione simultanea, ma anche il segnale specifico di ogni condizione; la deriva lenta comune e il rumore comune tra canali restano possibili.

## Controllo: cov(media pari, media dispari) / varianza del singolo trial (mediana tra canali)

| Sessione | fase per fase | dal solo inizio del trial |
| --- | --- | --- |
| S1 | 2.5% | 1.3% |
| S2 | 3.9% | 1.3% |
| S5 | 2.5% | 1.1% |

L'allineamento dal solo inizio del trial non si usa per il Frankenstein.

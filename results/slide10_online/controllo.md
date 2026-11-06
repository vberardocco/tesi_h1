# Controllo di convenzione: gpfa_smooth contro i latenti offline del test (F_GP12)

Catena del notebook 04 rifatta con `clock_gpfa_online.gpfa_smooth`: radice dei conteggi, pezzi da 30 bin sovrapposti di 10 (SEG_START del notebook), media a posteriori esatta su ogni pezzo, ortonormalizzazione con la SVD di C, ricucitura con le rampe. Parametri GP12[k] del notebook, senza conversioni (gamma di elephant = (bin / tau)², la stessa convenzione del modulo). 3 trial per sessione (primo, centrale, ultimo) × 5 blocchi.

| Sessione | trial | max \|diff\| (su 5 blocchi) | max \|latente\| | correlazione minima |
| --- | --- | --- | --- | --- |
| S1 | 1 | 2.3e-11 | 1.79 | 1.000000000 |
| S1 | 8 | 4.0e-11 | 2.30 | 1.000000000 |
| S1 | 15 | 2.3e-11 | 1.36 | 1.000000000 |
| S2 | 1 | 2.6e-11 | 2.11 | 1.000000000 |
| S2 | 8 | 2.2e-11 | 2.15 | 1.000000000 |
| S2 | 15 | 2.0e-11 | 2.14 | 1.000000000 |
| S5 | 1 | 3.8e-11 | 2.76 | 1.000000000 |
| S5 | 8 | 2.4e-11 | 1.91 | 1.000000000 |
| S5 | 15 | 2.1e-11 | 1.68 | 1.000000000 |

**Esito**: coincidono (soglia: max |diff| < 1e-5 oppure correlazione > 0,999).

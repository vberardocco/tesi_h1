# Fase 2 · R9 · Stimatori di dimensione intrinseca (alla Altan 2021)

Commit 880a3fc. Regole: docs/soglia/regole_decisione.md (commit 1aa7c5d), precisazioni P1, P2, P6, P7. skdim 0.5.0. Durata del blocco: 104 min; DANCo con 5 estrazioni per n (riduzione P7).

Valori con tutti i punti; tra parentesi il cambio della mediana da n_min a tutti i punti e l'IQR massimo relativo (criterio: entrambi sotto il 20%).

| Sessione | Stimatore | (a) dati | gemelli [min, max] | (a) stabile | (a) distinguibile | (b) GPFA | (b) stabile | (c) medie | (c) stabile | TME [min, max] | previsione di Altan |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | TwoNN | 20,1 (1062%, 6%) | [28,4, 29,5] | no | sì | 5,9 (274%, 5%) | no | 28,0 (1294%, 3%) | no | [24,2, 27,6] | non torna |
| S1 | MLE10 | 1,7 (87%, 6%) | [1,7, 1,7] | no | no | 1,6 (71%, 3%) | no | 1,6 (28%, 1%) | no | [1,6, 1,6] | non torna |
| S1 | MLE20 | 2,8 (82%, 3%) | [2,7, 2,7] | no | sì | 2,1 (66%, 2%) | no | 2,4 (34%, 2%) | no | [2,5, 2,7] | non torna |
| S1 | CorrInt | 16,9 (23%, 3%) | [7,9, 8,5] | no | sì | 3,7 (57%, 1%) | no | 6,3 (49%, 8%) | no | [7,6, 9,0] | non torna |
| S1 | DANCo | 1,9 (70%, 70%) | [1,9, 1,9] | no | sì | 1,9 (51%, 1%) | no | 1,8 (11%, 0%) | sì | [1,8, 1,8] | non torna |
| S2 | TwoNN | 20,5 (1104%, 6%) | [29,5, 30,1] | no | sì | 8,0 (439%, 3%) | no | 28,6 (1323%, 3%) | no | [23,6, 28,5] | non torna |
| S2 | MLE10 | 1,7 (87%, 4%) | [1,6, 1,6] | no | sì | 1,5 (70%, 3%) | no | 1,7 (28%, 1%) | no | [1,7, 1,7] | non torna |
| S2 | MLE20 | 2,8 (82%, 2%) | [2,6, 2,7] | no | sì | 2,0 (67%, 1%) | no | 2,5 (33%, 2%) | no | [2,6, 2,7] | non torna |
| S2 | CorrInt | 15,3 (31%, 4%) | [7,7, 8,2] | no | sì | 3,2 (63%, 2%) | no | 6,1 (54%, 3%) | no | [7,4, 9,7] | non torna |
| S2 | DANCo | 1,8 (70%, 2%) | [1,8, 1,8] | no | sì | 1,9 (51%, 1%) | no | 1,8 (11%, 0%) | sì | [1,8, 1,8] | non torna |
| S5 | TwoNN | 20,8 (1063%, 4%) | [28,7, 29,2] | no | sì | 7,7 (379%, 3%) | no | 26,8 (1233%, 3%) | no | [24,1, 26,4] | non torna |
| S5 | MLE10 | 1,7 (88%, 8%) | [1,6, 1,7] | no | sì | 1,6 (72%, 6%) | no | 1,7 (26%, 1%) | no | [1,7, 1,7] | non torna |
| S5 | MLE20 | 2,8 (83%, 3%) | [2,6, 2,7] | no | sì | 2,2 (66%, 2%) | no | 2,4 (33%, 1%) | no | [2,6, 2,8] | non torna |
| S5 | CorrInt | 14,9 (34%, 3%) | [7,7, 8,5] | no | sì | 4,1 (50%, 3%) | no | 5,3 (53%, 4%) | no | [6,5, 7,8] | non torna |
| S5 | DANCo | 1,8 (71%, 41%) | [1,8, 1,8] | no | sì | 1,9 (53%, 1%) | no | 1,8 (11%, 0%) | sì | [1,8, 1,8] | non torna |

**R9**: previsione P2 non confermata. La previsione P2, che abbiamo derivato da Altan 2021, non è confermata in nessuna delle 15 celle (5 stimatori × 3 sessioni). [Testo corretto il 5/11: Altan non ha una tabella con queste celle, la griglia è nostra.]

Dove non torna:

- S1, TwoNN: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S1, MLE10: (b) instabile, (c) instabile
- S1, MLE20: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S1, CorrInt: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S1, DANCo: (a) distinguibile dai gemelli, (b) instabile
- S2, TwoNN: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S2, MLE10: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S2, MLE20: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S2, CorrInt: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S2, DANCo: (a) distinguibile dai gemelli, (b) instabile
- S5, TwoNN: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S5, MLE10: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S5, MLE20: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S5, CorrInt: (a) distinguibile dai gemelli, (b) instabile, (c) instabile
- S5, DANCo: (a) distinguibile dai gemelli, (b) instabile

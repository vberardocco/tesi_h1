# Regole di decisione (Step 0) - fissate il 3/11/2026, prima dei risultati degli Step 1-3

R1 - Gallego 2018: varianza dei primi 12 PC su 66 canali (radice quadrata, bin 20 ms, gaussiana 50 ms, trial concatenati, PCA senza z-score), 20 estrazioni per sessione. "in linea" se la mediana e' >= 60%, altrimenti "sotto". Si riporta anche se cade in 73,4 +/- 2 x 6,5% (60,4-86,4%).
R2 - Silvernagel 2026: componenti per l'80% su 96 canali (gaussiana 30 ms, senza z-score). "in linea" se la mediana cade in 31-38; "piu' alta" se > 38; "piu' bassa" se < 31.
R3 - Oby 2019 e Degenhart 2020: dimensioni FA per il 95% della varianza condivisa (bin 45 ms, conteggi grezzi, K per cross-validation). "in linea" se la mediana cade in 5-11 (90 canali) e in 4-8 (75 canali).
R4 - Degenhart 2020: quota condivisa di popolazione trace(WW^T)/trace(WW^T + Psi), riportata accanto al 32%, senza verdetto.
R5 - Parallel Analysis con circular shift (spostamento minimo 2 s, esclusi +/-2 s attorno ai multipli della durata mediana del trial): esistenza nel senso debole se k_PA >= 1 in S1, S2 e S5 con entrambe le pipeline. E' una soglia minima: in tesi e in slide si riportano k_PA e k_PA/N.
R6 - Saturazione (solo S1, N = 20-160): "satura" se il modello con plateau ha AIC piu' basso di almeno 2 rispetto a lineare e potenza; altrimenti "non satura nel range osservato" (esito atteso).
R7 - Orologio + neuroni: i neuroni aggiungono informazione oltre il tempo se (orologio + GPFA) - (solo orologio) > 0 in 3 sessioni su 3, con p < 0,05 (permutazione dei latenti tra trial) in ciascuna.

# Clock + GPFA online come decoder di velocità su FALCON H1 (minival, test locale)

R² come l'evaluator ufficiale di FALCON (`Held In R2 Mean`: R² pesato per varianza sui bin con eval_mask, per giorno, media sui 6 giorni held-in), evaluator di falcon_challenge 1.0.2 in streaming, batch 1. Nessun invio a EvalAI.

**API**: per H1 l'evaluator è *continual*: non chiama mai `on_done` né `observe`. Il decoder riceve solo `reset(dataset_tags)` all'inizio di ogni gruppo di file e `predict(conteggi)` a ogni bin da 20 ms, bin tra i trial compresi. Niente confini dei trial, quindi c) e d) non si possono valutare.

**GPFA**: GPFA_d25_heldin_s0 del cross-sessione, riusata senza refit (d = 25, √conteggi dei 170 canali attivi, 13 file calib held-in, stimata sulle finestre da 1 s all'inizio delle fasi di movimento). Latenti online con `gpfa_online` e `default_window`: W = 100 bin = 2000 ms (tetto di default_window; 3·τ_max sarebbe 474 bin). τ da 72 a 3157 ms (mediana 235 ms; 6 latenti oltre 1 s). Latenti ortonormalizzati, file intero = un segmento.

**Ridge sui latenti**: lag 0..49 (1000 ms), z-score per latente, stima sui bin con eval_mask; α scelto come per ridge_h50 (80/20 per file, griglia 10^0..10^6).

| Variante | R² minival | SD tra giorni | S0 | S1 | S2 | S3 | S4 | S5 | R² validazione calib 80/20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a) ridge sui canali | **0.4483** | 0.0427 | 0.521 | 0.439 | 0.461 | 0.445 | 0.449 | 0.375 | 0.3922 |
| b) GPFA online | **0.2614** | 0.0300 | 0.289 | 0.274 | 0.291 | 0.262 | 0.202 | 0.250 | 0.2787 |
| c) orologio + GPFA online | non valutabile | |  |  |  |  |  |  | |
| d) orologio da solo | non valutabile | |  |  |  |  |  |  | |

R² per grado di libertà (media sui giorni): a) ridge sui canali: tx 0.299, ty 0.136, tz 0.317, rx 0.433, g1 0.547, g2 0.424, g3 0.367; b) GPFA online: tx 0.130, ty -0.031, tz 0.142, rx 0.316, g1 0.296, g2 0.222, g3 0.227.

**Controlli**
- a) evaluator ufficiale 0.448332 (atteso 0.448332); streaming − blocco max |diff| 5.6e-10.
- b) batch 1 0.261442, batch 4 0.261442; wrapper in streaming − blocco max |diff| 2.6e-17 (batch 1), 2.6e-17 (batch 4).
- Punto 4: `StreamingClockGPFA` bin per bin contro la versione batch (`gpfa_online` + `design_matrix` + ridge) su S1_set_1 (19250108T110520), 1691 bin: max |diff| 2.0e-17 (< 1e-9, ok).
- Filtri causali ricalcolati all'avvio del wrapper in 36 s.

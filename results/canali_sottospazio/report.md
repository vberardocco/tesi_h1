# Canali contro sottospazio — risultati

Regole: `docs/canali_sottospazio/regole.md` (commit c20247d), scritte prima dei calcoli.

Fasi usate: Reach, Orient, SnapTo, Shape, Grasp, Carry, Orient2 (7 × 50 bin). 43 blocchi, 903 coppie: 56 della stessa sessione (tetto C), 770 di giorni diversi (D). (trial, fase) con più di una finestra (si usa la prima): 0.

## Parte A

| segnali | C (stessa sessione) | r̄ tra giorni diversi | D = media di r̄/C |
|---|---|---|---|
| 170 canali | 0.123 | 0.078 | 0.634 |
| 15 direzioni FA | 0.321 | 0.225 | 0.701 |
| 5 direzioni FA (sens.) | 0.483 | 0.351 | 0.727 |
| basi casuali uniformi (15), mediana [5°, 95° perc.] | 0.186 | 0.096 | 0.523 [0.441, 0.598] |
| basi casuali con la forma della covarianza (15, sens.) | 0.217 | 0.124 | 0.570 [0.498, 0.641] |
| basi casuali uniformi (5, sens.) | 0.179 | 0.093 | 0.518 [0.364, 0.665] |

- **A1** D_FA − D_canali = +0.067, IC 95% [+0.007, +0.120] (bootstrap sui giorni, 1944 validi, 56 scartati): **passa**.
- **A2** D_FA contro le basi uniformi: p = 0.0010: **passa**.
- Sensibilità: K = 5, D_FA − D_canali = +0.093 [-0.016, +0.173], p contro il caso (5) = 0.0040; contro il caso con la forma della covarianza p = 0.0020; senza normalizzare, r̄_FA − r̄_canali tra giorni = +0.147 (C_FA − C_canali = +0.198).

**A3 (secondario, C fisso, coppie della stessa sessione escluse)**

| | Mantel ρ | p | pendenza di Ŝ per giorno [IC 95%] |
|---|---|---|---|
| canali | -0.395 | 0.0880 | -0.01068 [-0.02951, -0.00134] |
| FA_k15 | -0.264 | 0.1716 | -0.00741 [-0.03097, +0.00727] |
| FA − canali | | | +0.00328 [-0.00318, +0.01021] |

**Frase A:** La forma delle risposte nel sottospazio FA si conserva tra i giorni più di quella dei singoli canali, e più di quella di direzioni casuali della stessa dimensione.

## Parte C (descrittiva): CCA validata sulle fasi

Fasi di stima e di test alternate; per confronto, le direzioni fisse sulle stesse fasi di test.

| | C | D |
|---|---|---|
| canali (fasi di test) | 0.115 | 0.649 |
| FA fisse (fasi di test) | 0.302 | 0.724 |
| FA allineate con CCA | 0.070 | 0.849 |

## Parte B: decodifica sulle held-out (run del 31/10)

Δ = R²(metodo) − R²(ridge_channels); pendenza contro i giorni dalle held-in, IC bootstrap sui 7 giorni.

| condizione | metodo | Δ medio | pendenza/giorno [IC 95%] | Spearman ρ | p | p Holm |
|---|---|---|---|---|---|---|
| zero_shot | PCA | +0.153 | -0.0073 [-0.0337, +0.0113] | -0.27 | 0.3573 | 1.0000 |
| zero_shot | FA | +0.111 | -0.0032 [-0.0307, +0.0160] | -0.14 | 0.6277 | 1.0000 |
| zero_shot | LFADS | +0.178 | -0.0073 [-0.0311, +0.0092] | -0.37 | 0.1892 | 1.0000 |
| recenter | PCA | -0.030 | +0.0021 [-0.0103, +0.0093] | +0.13 | 0.6579 | 1.0000 |
| recenter | FA | -0.100 | +0.0007 [-0.0171, +0.0109] | +0.08 | 0.7883 | 1.0000 |
| recenter | LFADS | -0.020 | +0.0022 [-0.0107, +0.0098] | +0.10 | 0.7520 | 1.0000 |

**Frase B:** Non c'è differenza rilevabile nella velocità con cui i due decoder peggiorano. Con n = 14 sessioni la potenza è bassa.

![](fig_canali_sottospazio.png)
## Note di lettura (non fanno parte delle regole)

- **A1 passa di poco**: il limite basso dell'IC è +0,007. Nella sensibilità con 5 direzioni la differenza è più grande
  (+0,093) ma l'IC comprende lo 0. 56 ricampionamenti su 2000 sono scartati perché non contengono nessuno dei giorni
  S3-S5, gli unici con coppie della stessa sessione.
- **Valori assoluti bassi**: con blocchi da 3 trial, anche dentro la stessa sessione la forma di un canale si
  ripete poco (C = 0,12); quella delle direzioni FA di più (0,32). D è un rapporto e va letto insieme a C.
- **Le basi casuali sono meno stabili dei canali** (D 0,52 contro 0,63): mediare su molti canali, da solo, non rende
  più stabili. Il vantaggio dell'FA riguarda le sue direzioni, non la media.
- **Deriva coi giorni (A3)**: i canali calano, l'FA un po' meno, ma la differenza delle pendenze non è distinguibile da
  0. La curva non è monotona (coppie a distanza 2 giorni molto basse, a 22-25 giorni alte).
- **Parte C non interpretabile**: con 15 dimensioni stimate su 4 fasi di blocchi da 3 trial la CCA sovradatta; il tetto
  dentro la sessione (0,07) è più basso di quello delle direzioni fisse, e D = 0,85 è un rapporto tra numeri piccoli.
- **Parte B**: nessuna differenza nella velocità del calo; dopo la ricentratura il decoder sui canali resta in media
  sopra quelli sul sottospazio (Δ da −0,02 a −0,10).

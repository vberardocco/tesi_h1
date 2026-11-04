# Tracciabilità dei numeri delle slide (Step 7)

Generato da `scripts/soglia_slide_dati.py` (commit 9170a0c). Ogni numero delle slide passa da `results/soglia/slide/slide_dati.json`; qui ogni valore ha la sua fonte. Colonna "registro": sì = la riga è in `results/h1_runs.csv`. I valori segnati "bin legacy" vengono dai notebook con i vecchi bin (prima del 30/10) e vanno etichettati così in slide. Slide 100-105 = slide di riserva.

| chiave | valore (come in slide) | slide | fonte | registro | nota |
| --- | --- | --- | --- | --- | --- |
| `unita` | 176 | 3 | README.md (dati: 176 unità multi-unit) | no |  |
| `unita_falcon` | 172 | 3 | docs/soglia/prompt.md (paper FALCON) | no |  |
| `array_n` | 2 | 3 | src/tesi_h1/io.py (descrizione del dataset) | no |  |
| `dof` | 7 | 3, 11 | src/tesi_h1/io.py (descrizione del dataset) | no |  |
| `fasi` | 8 | 3, 9 | registro: soglia / 3_orologio / n_classi | sì |  |
| `caso` | 12,5 | 9 | registro: soglia / 3_orologio / caso | sì |  |
| `condizioni` | 16 | 3 | results/soglia/step4_robustezza.md | no |  |
| `held_in` | 13 | 3 | results/sessions.csv (gruppo held_in) | no |  |
| `held_out` | 14 | 3 | results/sessions.csv (gruppo held_out) | no |  |
| `giorni_min` | 6 | 3 | results/sessions.csv (giorni_da_held_in) | no |  |
| `giorni_max` | 20 | 3 | results/sessions.csv (giorni_da_held_in) | no |  |
| `durata_trial` | 15,6 | 3 | registro: soglia / 1a_gallego / durata_trial_s | sì |  |
| `trial_sessione` | 15 | 3 | docs/soglia/prompt.md (dal notebook 01) | no |  |
| `canali` | 160 / 166 / 165 | 3, 5 | rep/tabelle/confronto.csv (canali attivi) | no |  |
| `pr` | 106,1 | 5, 14 | registro: soglia / controllo / PR | sì |  |
| `pr_rip` | 1 / 2 / 4 / 7 | 5 | rep/19250108T110520/02_rep.out.ipynb (par. 8) | no |  |
| `pr_allineate` | 50,1 / 41,9 / 29,7 / 20,6 | 5 | rep/19250108T110520/02_rep.out.ipynb (par. 8, bin FALCON) | no |  |
| `pr_casuali` | 49,5 / 50,4 / 52,1 / 51,6 | 5 | rep/19250108T110520/02_rep.out.ipynb (par. 8, bin FALCON) | no |  |
| `dim95_fa` | 14 / 14 / 14 | 5 | rep/tabelle/confronto.csv (FA, K* = 15) | no |  |
| `quota_conteggi` | 3,8 | 5 | notebooks/02_new.ipynb (par. 9.5) | no | bin legacy |
| `quota_sigma50` | 16,7 | 5 | notebooks/02_new.ipynb (par. 9.5) | no | bin legacy |
| `kpa_02` | 19 / 17 / 15 | 6, 14, 101 | registro: soglia / 2_pa_02_shift / k_seq | sì |  |
| `kpaN_02` | 11,9 / 10,2 / 9,1 | 6, 101 | registro: soglia / 2_pa_02_shift / k_seq_su_N | sì |  |
| `kpa_gal` | 11 / 9 / 11 | 6, 101 | registro: soglia / 2_pa_gallego_shift / k_seq | sì |  |
| `kpaN_gal` | 6,9 / 5,4 / 6,7 | 101 | registro: soglia / 2_pa_gallego_shift / k_seq_su_N | sì |  |
| `kpa_02_shuffle` | 50 / 51 / 47 | 101 | registro: soglia / 2_pa_02_shuffle / k_seq | sì |  |
| `kpa_gal_shuffle` | 18 / 11 / 12 | 101 | registro: soglia / 2_pa_gallego_shuffle / k_seq | sì |  |
| `durata_trial_3` | 15,6 / 15,0 / 15,7 | 101 | registro: soglia / 1a_gallego / durata_trial_s | sì |  |
| `esclusi_3` | 25,1 / 26,3 / 25,4 | 101 | registro: soglia / 2_pa_02_shift / frazione_esclusi | sì |  |
| `angoli_sotto` | 42 | 6, 14 | rep/tabelle/confronto.md (par. 4) | no |  |
| `angoli_tot` | 42 | 6, 14 | rep/tabelle/confronto.md (par. 4) | no |  |
| `indice_stesso` | 0,50 | 6, 13 | results/crosssession/stability/report.md (stessa sessione, k = 15) | no |  |
| `indice_caso_min` | 0,10 | 6, 13 | results/crosssession/stability/report.md (95° percentile del caso) | no |  |
| `indice_caso_max` | 0,18 | 6, 13 | results/crosssession/stability/report.md (95° percentile del caso) | no |  |
| `gemelli_min` | 11,9 | 6 | rep/tabelle/confronto.csv (CEBRA-Time 3D e LFADS sui gemelli) | no |  |
| `gemelli_max` | 14,1 | 6 | rep/tabelle/confronto.csv (CEBRA-Time 3D e LFADS sui gemelli) | no |  |
| `pa_ranghi` | 30 valori | 6 | results/soglia/step2_spettri.csv | no |  |
| `pa_dati` | 30 valori | 6 | results/soglia/step2_spettri.csv (S1, pipeline 02) | no |  |
| `pa_soglia_shift` | 30 valori | 6 | results/soglia/step2_spettri.csv (95° percentile, circular shift) | no |  |
| `pa_soglia_shuffle` | 30 valori | 6 | results/soglia/step2_spettri.csv (95° percentile, shuffle) | no |  |
| `r1` | 51,4 / 52,0 / 54,4 | 7, 14, 100 | registro: soglia / 1a_gallego / var12 | sì |  |
| `r1_nullo` | 45,2 / 46,0 / 45,2 | 7 | registro: soglia / 1a_gallego / var12_nullo | sì |  |
| `r2` | 35,0 / 35,0 / 33,5 | 7, 100 | registro: soglia / 1b_silvernagel / n80 | sì |  |
| `r2_nullo` | 37,0 / 36,5 / 35,5 | 7 | registro: soglia / 1b_silvernagel / n80_nullo | sì |  |
| `r3_oby` | 11 / 8 / 9 | 7, 100 | registro: soglia / 1c_oby / dim95_Kstar | sì |  |
| `r3_deg` | 9 / 8 / 9 | 7, 100 | registro: soglia / 1c_degenhart / dim95_Kstar | sì |  |
| `r4` | 14,3 / 13,8 / 15,9 | 100 | registro: soglia / 1c_degenhart / quota_pop | sì |  |
| `n60` | 16 / 16 / 15 | 7 | registro: soglia / 1a_gallego / n60 | sì |  |
| `n60_nullo` | 19 / 18 / 18 | 7 | registro: soglia / 1a_gallego / n60_nullo | sì |  |
| `gallego_soglia` | 60 | 7, 100 | docs/soglia/prompt.md (R1) | no |  |
| `gallego_media` | 73,4 | 7 | docs/soglia/prompt.md (Gallego 2018, p. 3) | no |  |
| `gallego_m` | 12 | 7 | docs/soglia/prompt.md (Gallego 2018, p. 9) | no |  |
| `silv_min` | 31 | 7, 100 | docs/soglia/prompt.md (R2) | no |  |
| `silv_max` | 38 | 7, 100 | docs/soglia/prompt.md (R2) | no |  |
| `silv_60` | 16 / 13 | 7 | docs/soglia/prompt.md (Silvernagel 2026, p. 7) | no |  |
| `oby_min` | 5 | 7, 100 | docs/soglia/prompt.md (R3) | no |  |
| `oby_max` | 11 | 7, 100 | docs/soglia/prompt.md (R3) | no |  |
| `deg_min` | 4 | 7, 100 | docs/soglia/prompt.md (R3) | no |  |
| `deg_max` | 8 | 7, 100 | docs/soglia/prompt.md (R3) | no |  |
| `deg_32` | 32 | 100 | docs/soglia/prompt.md (Degenhart 2020, suppl. p. 11) | no |  |
| `sat_N` | 20 / 40 / 60 / 80 / 100 / 120 / 140 / 160 | 7 | results/soglia/step1d_estrazioni.csv | no |  |
| `sat_n80` | 8,0 / 16,0 / 23,5 / 29,0 / 37,0 / 44,5 / 51,5 / 58,0 | 7 | results/soglia/step1d_estrazioni.csv (mediana, 10 estrazioni) | no |  |
| `r6_n80` | 0 | 7, 100 | registro: soglia / 1d_saturazione_n80 | sì |  |
| `r6_var12` | 0 | 7, 100 | registro: soglia / 1d_saturazione_var12 | sì |  |
| `r6_dim95` | 0 | 7, 100 | registro: soglia / 1d_saturazione_dim95 | sì |  |
| `iso_d` | 1 / 2 / 3 / 4 / 5 / 6 / 7 / 8 / 9 / 10 | 8 | notebooks/03_geometric.ipynb | no |  |
| `iso_dati` | 3,4 / 3,6 / 3,6 / 2,0 / 1,7 / 1,3 / 0,3 / −0,6 / −1,4 / −1,4 | 8 | notebooks/03_geometric.ipynb (vantaggio di Isomap, punti) | no | bin legacy |
| `iso_gemelli` | −4,2 / −6,9 / −9,6 / −12,1 / −12,9 / −14,3 / −15,5 / −16,1 / −16,9 / −17,7 | 8 | notebooks/03_geometric.ipynb (gemelli, media dei 5) | no | bin legacy |
| `iso3` | +3,6 | 8 | notebooks/03_geometric.ipynb (d = 3) | no | bin legacy |
| `iso3_gem` | −9,6 | 8 | notebooks/03_geometric.ipynb (d = 3, media dei 5 gemelli) | no | bin legacy |
| `iso3_gem_max` | −5,3 | 8 | notebooks/03_geometric.ipynb (d = 3, il gemello migliore) | no | bin legacy |
| `twonn_min` | 7,5 | 8 | notebooks/03_geometric.ipynb (TwoNN, dati veri) | no | bin legacy |
| `twonn_max` | 67,7 | 8 | notebooks/03_geometric.ipynb (TwoNN, dati veri) | no | bin legacy |
| `twonn_gem_min` | 7,9 | 8 | notebooks/03_geometric.ipynb (TwoNN, gemello) | no | bin legacy |
| `twonn_gem_max` | 72,7 | 8 | notebooks/03_geometric.ipynb (TwoNN, gemello) | no | bin legacy |
| `fase_gpfa` | 49,9 / 54,4 / 42,6 | 9 | rep/tabelle/confronto.csv (par. 12, tetto) | no |  |
| `fase_lfads` | 45,7 / 52,3 / 42,5 | 9 | rep/tabelle/confronto.csv (par. 12, tetto, media 5 semi) | no |  |
| `fase_pc25` | 41,4 / 46,7 / 36,9 | 9 | rep/tabelle/confronto.csv (par. 12) | no |  |
| `fase_cebra4` | 40,3 / 44,0 / 34,9 | 9 | rep/tabelle/confronto.csv (media 5 semi) | no |  |
| `fase_fa` | 21,2 / 28,0 / 22,4 | 9 | rep/tabelle/confronto.csv (par. 12) | no |  |
| `fase_orologio` | 50,1 / 47,2 / 63,8 | 9 | registro: soglia / 3_orologio / acc_a | sì |  |
| `fase_c` | 71,3 / 73,5 / 75,4 | 9, 14 | registro: soglia / 3_orologio / acc_c | sì |  |
| `fase_c_diff` | +21,2 / +26,3 / +11,6 | 9, 14 | registro: soglia / 3_orologio / diff_c_a | sì |  |
| `fase_c_p` | 0,010 / 0,010 / 0,010 | 9 | registro: soglia / 3_orologio / p | sì |  |
| `fase_c_nullo` | 51,1 / 47,0 / 61,1 | 9 | registro: soglia / 3_orologio / nullo_c_mediana | sì |  |
| `fase_b_check` | 49,9 / 54,4 / 42,6 | 9 | registro: soglia / 3_orologio / acc_b (= GPFA della replica) | sì |  |
| `bps_smooth` | 0,0417 / 0,0247 / 0,0563 | 10 | rep/tabelle/confronto.csv (par. 12) | no |  |
| `bps_fa` | 0,0357 / 0,0227 / 0,0368 | 10 | rep/tabelle/confronto.csv (par. 12) | no |  |
| `bps_gpfa` | 0,0426 / 0,0294 / 0,0602 | 10 | rep/tabelle/confronto.csv (par. 12) | no |  |
| `bps_lfads` | 0,0389 / 0,0292 / 0,0575 | 10 | rep/tabelle/confronto.csv (par. 12, media 5 semi) | no |  |
| `l28_fase_gpfa` | 51,1 | 10 | notebooks/04_deep.ipynb (par. 14.8) | no | bin legacy |
| `l28_fase_lfads` | 51,7 | 10 | notebooks/04_deep.ipynb (par. 14.8) | no | bin legacy |
| `l28_bps_lfads` | 0,0460 | 10 | notebooks/04_deep.ipynb (par. 14.8) | no | bin legacy |
| `l28_bps_gpfa` | 0,0449 | 10 | notebooks/04_deep.ipynb (par. 14.8) | no | bin legacy |
| `l28_bps_smooth` | 0,0495 | 10 | notebooks/04_deep.ipynb (par. 14.8) | no | bin legacy |
| `ctrl_bps` | 0,0631 | 10 | notebooks/04_deep.ipynb (par. 14b) | no | bin legacy |
| `ctrl_fase` | 41,8 | 10 | notebooks/04_deep.ipynb (par. 14b) | no | bin legacy |
| `ctrl_hz` | 18 | 10 | notebooks/04_deep.ipynb (par. 14b, picco dello spettro) | no | bin legacy |
| `nlb_maze` | 0,187 / 0,211 | 10 | docs/soglia/prompt.md (NLB'21, MC_Maze: GPFA, smoothing) | no |  |
| `nlb_maze_s` | 0,217 / 0,191 | 10 | docs/soglia/prompt.md (NLB'21, MC_Maze-S: GPFA, smoothing) | no |  |
| `pand18` | 0,91 / 0,66 / 0,61 | 10 | docs/soglia/prompt.md (Pandarinath 2018: LFADS, smoothing, GPFA) | no |  |
| `pand18_trial` | 2300 | 10 | docs/soglia/prompt.md (Pandarinath 2018) | no |  |
| `dec_storia` | 1000 | 11 | registro: tabella_b / minival / counts / H_ms | sì |  |
| `falcon_storia` | 600 | 11 | docs/soglia/prompt.md (FALCON, p. 33) | no |  |
| `dec_ridge` | 0,448 | 11 | registro: tabella_b / minival / counts / r2 (results/table_B.md) | sì |  |
| `dec_fa` | 0,100 | 11 | registro: tabella_b / minival / FA / r2 (results/table_B.md) | sì |  |
| `dec_esempio` | 0,195 | 11 | ~/tesi_h1_work/falcon-challenge/README.md (sklearn_sample) e prova locale del 30/10 (0.1953, non nel registro) | no |  |
| `wf_heldin` | 0,24 | 11 | docs/soglia/prompt.md (FALCON, Tabella 1: Wiener filter held-in) | no |  |
| `falcon_wf_zs` | 0,16 | 12 | docs/soglia/prompt.md (FALCON, Tabella 1) | no |  |
| `falcon_cyclegan` | 0,12 | 12 | docs/soglia/prompt.md (FALCON, Tabella 1) | no |  |
| `falcon_nomad` | 0,13 | 12 | docs/soglia/prompt.md (FALCON, Tabella 1) | no |  |
| `deg_trial` | 16 / 128 | 12 | docs/soglia/prompt.md (Degenhart 2020, suppl. p. 11) | no |  |
| `mantel_rho` | −0,50 | 13 | results/crosssession/stability/report.md (Mantel, k = 15) | no |  |
| `mantel_p` | 0,0008 | 13 | results/crosssession/stability/report.md (Mantel, k = 15) | no |  |
| `indice_giorni` | 0,49 / 0,46 / 0,41 / 0,37 | 13 | results/conclusions_crosssession.md (par. 7, mediane per distanza) | no |  |
| `indice_11_20` | 0,40 / 0,42 | 13 | results/conclusions_crosssession.md (par. 7) | no |  |
| `deg_76` | 76 | 13 | docs/soglia/prompt.md (Degenhart 2020, p. 8) | no |  |
| `deg_17` | 17 | 13 | docs/soglia/prompt.md (Degenhart 2020, p. 8) | no |  |
| `g_quota` | 24 / 35 / 23 | 104 | registro: soglia / 1g_frankenstein_sessione / quota | sì |  |
| `g_dati` | 51,4 / 51,7 / 55,0 | 104 | registro: soglia / 1g_frankenstein_sessione / dati | sì |  |
| `g_mesc` | 46,8 / 48,4 / 48,6 | 104 | registro: soglia / 1g_frankenstein_sessione / mescolati | sì |  |
| `g_nullo` | 45,3 / 46,0 / 46,6 | 104 | registro: soglia / 1g_frankenstein_sessione / nullo | sì |  |
| `g_frank` | 46,9 | 104 | registro: soglia / 1g_frankenstein / frank | sì |  |
| `g_frank_nullo` | 45,1 | 104 | registro: soglia / 1g_frankenstein / frank_nullo | sì |  |
| `g_r2` | 0,84 / 0,84 / 0,66 | 104 | registro: soglia / 1g_truffatore / r2 | sì |  |
| `g_A` | 79,5 / 83,0 / 82,1 | 104 | registro: soglia / 1g_truffatore / A_dati | sì |  |
| `g_A_nullo` | 79,3 / 82,7 / 81,7 | 104 | registro: soglia / 1g_truffatore / A_nullo | sì |  |
| `g_ctrl_fase` | 2,5 / 3,9 / 2,5 | 104 | registro: soglia / 1g_controllo / controllo_fase | sì |  |
| `g_ctrl_inizio` | 1,3 / 1,3 / 1,1 | 104 | registro: soglia / 1g_controllo / controllo_inizio | sì |  |
| `cca_norm` | 0,99 / 0,95 / 0,96 | 105 | registro: soglia / 5a_cca_* / allineate_norm | sì |  |
| `cca_non_norm` | 0,73 / 0,51 / 0,49 | 105 | registro: soglia / 5a_cca_* / non_allineate_norm | sì |  |
| `cca_gallego` | 0,93 | 105 | docs/soglia/prompt.md (Gallego 2020) | no |  |
| `cca_gallego_non` | 0,38 | 105 | docs/soglia/prompt.md (Gallego 2020) | no |  |
| `gp61` | 20 / 25 | 105 | registro: soglia / 5d_gpfa_61canali / d_scelto | sì |  |
| `yu_p` | 10 | 105 | docs/soglia/prompt.md (Yu 2009, p. 626) | no |  |
| `xs_ridge` | −0,073 / 0,146 / — / 0,150 | 12, 102 | results/crosssession/table_conditions.csv (ridge sui canali; mediana su 14 sessioni) | no |  |
| `xs_pca` | 0,079 / 0,118 / 0,108 / 0,108 | 12, 102 | results/crosssession/table_conditions.csv (PCA; mediana su 14 sessioni) | no |  |
| `xs_lfads` | 0,108 / 0,125 / 0,108 / 0,108 | 12, 102 | results/crosssession/table_conditions.csv (LFADS; mediana su 14 sessioni) | no |  |
| `xs_gpfa` | 0,030 / 0,127 / 0,071 / 0,072 | 12, 102 | results/crosssession/table_conditions.csv (GPFA; mediana su 14 sessioni) | no |  |
| `xs_fa` | 0,034 / 0,042 / 0,050 / 0,050 | 12, 102 | results/crosssession/table_conditions.csv (FA; mediana su 14 sessioni) | no |  |
| `xs_isomap` | 0,011 / 0,025 / 0,023 / 0,024 | 102 | results/crosssession/table_conditions.csv (Isomap; mediana su 14 sessioni) | no |  |
| `xs_umap` | −0,001 / −0,001 / −0,001 / 0,000 | 102 | results/crosssession/table_conditions.csv (UMAP; mediana su 14 sessioni) | no |  |
| `xs_cebra` | −0,001 / −0,001 / −0,001 / −0,001 | 102 | results/crosssession/table_conditions.csv (CEBRA; mediana su 14 sessioni) | no |  |
| `xs_shots` | 2 | 12, 15 | results/h1_runs.csv (crosssession, k_shot = 2) | sì |  |

## Citazioni

Brevi estratti, controllati carattere per carattere contro `docs/soglia/prompt.md`.

| chiave | testo | autore | dove | slide |
| --- | --- | --- | --- | --- |
| `yu_rumore` | "PCA has the worst performance because it has no explicit noise model" | Yu et al. 2009 | p. 624 | 5 |
| `cy_angoli` | "the assessment of orthogonality should be performed relative to the chance distribution of angles" | Cunningham & Yu 2014 | p. 1507 | 6 |
| `perich` | "merely applying these methods does not necessarily imply the existence of a neural manifold" | Perich, Narain & Gallego 2025 | Box 1 | 6 |
| `cy_soglia` | "the cutoff value is often arbitrary" | Cunningham & Yu 2014 | p. 1506 | 7 |
| `gallego_arb` | "the somewhat arbitrary choice of manifold dimensionality" | Gallego et al. 2018 | p. 9 | 7 |
| `altan` | "impossible to estimate the dimensionality of neural data when it is above ~20" | Altan et al. 2021 |  | 8 |
| `yu_gpfa` | "GPFA (dashed black) outperformed LDS and the two-stage methods" | Yu et al. 2009 | p. 624 | 9 |
| `falcon_storia` | "For M1 and H1, performance continued to rise with increased history" | Karpowicz, Ye et al. 2024 (FALCON) | p. 33 | 11 |
| `abdulla_var` | "Despite only capturing 3-7% of total variance" | Abdulla et al. 2026 | p. 1 | 11 |
| `jarosiewicz` | "mitigated by updating our estimate of the baseline rate of each channel" | Jarosiewicz et al. 2015 |  | 12 |
| `abdulla_drift` | "is the dominant source of drift in motor cortex" | Abdulla et al. 2026 | abstract | 13 |
| `cy_relative` | "it is safer to make relative, rather than absolute, statements about dimensionality" | Cunningham & Yu 2014 | p. 1506-1507 | 14 |

## Controllo finale

`scripts/soglia_slide_controlli.py`: 952 numeri letti in slide e note; anno o pagina 87, dato 840, parametro 25; durata del parlato 13.1 minuti. Dettagli in `results/soglia/slide/controlli.md`.

# Notte 16/11 · STATO

> **Aggiornamento 16:50: il Mac ora è all'alimentatore ("AC Power", in carica) e lowpowermode è 0.**
> **All'inizio (16/11 16:30) il Mac era a BATTERIA (64%, "discharging") e in lowpowermode 1.**
> `caffeinate -s` vale solo con l'alimentatore; con lowpowermode i tempi di calcolo raddoppiano (stima ~14-15 h invece di
> ~7 h 20). Impostazione non toccata (regola). Memoria: 8 GB, swap già a 7,8 GB su 8 prima di iniziare.

Branch del repo: `notte_16_11` (da `slide10_online`, a95869f). Cartella della coda: `~/tesi_h1_work/rep/notte_16_11/`.

## Macchina all'inizio (16/11 16:31)

```
pmset -g:       lowpowermode 1; sleep 0 (impedito da sharingd, Claude, powerd); displaysleep 0
pmset -g batt:  Now drawing from 'Battery Power' · InternalBattery-0 64%; discharging; 8:42 remaining
df -h /System/Volumes/Data: 228Gi, usati 187Gi, liberi 8.7Gi (96%)
vm.swapusage:   total 8192M, used 7812M, free 380M
```

**Memoria e disco (16:50).** Lo swap è salito a 11 GB (file in /System/Volumes/VM, stesso disco dei dati): liberi 5,4 GB.
Sei processi `joblib loky` orfani del 27/10 (PID 20474, 20475, 20968, 20969, 21173, 21174; padre launchd; lavoratori
di CEBRA di un vecchio kernel del 04) tengono circa 4 GB di memoria nello swap. Ho provato a chiuderli: il sistema di
permessi l'ha negato, non ho insistito. Li può chiudere l'utente con `kill 20474 20475 20968 20969 21173 21174`.

## Checklist

- [x] 0a regole.md e prompt.md (commit d6ec7ea)
- [x] 0b situazione della macchina (sopra)
- [x] 0c rep/make_04_estesa.py e notebook esteso (commit aa5bbb3); nomi mancanti: 0 (deps.missing)
- [ ] 0d prova breve con la coda e il comando di attesa
- [x] 0e cache: 0 allenamenti nelle celle già nella replica (209 CEBRA, 89 LFADS, 16 GPFA riletti); uscite identiche al 04_rep del 29/10 in tutte le 108 celle di codice in comune, tranne i conteggi degli allenamenti
- [ ] 0f commit e copia in ~/tesi_h1_work
- [ ] 1 run lungo (04 esteso)
- [x] 1.1 figure della tesi da results/soglia (3) e le altre 6 figure italiane di results/soglia (commit c16f1bd)
- [x] 1.2 copie pronte: nb03, rep02 (3 sessioni), rep04 S2/S5, nb01, nb02, nb04leg (rep/notte_16_11/make_copie.py); righe di coda pronte
- [x] 1.3 scheletro della mappa (docs/notte_16_11/mappa_dagger.md)
- [x] 1.4 elenco degli includegraphics (mappa, §E-F)
- [x] 1.5 letteratura (docs/notte_16_11/letteratura.md): 4 reggono (una "nella sostanza"), Degenhart non verificata
- [x] 1.6 slide 7 e 9 nella proposta (docs/notte_16_11/proposta_slide_dossier.md)
- [x] picco dello spettro (ctrl_hz): 18,08 Hz con i bin di FALCON e con quelli vecchi (rep/notte_16_11/picco_18hz.py; registro al Passo 2d)
- [ ] 2 risultati del 04 esteso (a-f)
- [ ] 3 figure in inglese (a-g)
- [ ] 4 mappa dei † e suggerimenti
- [ ] fine: resoconto, commit, memoria

## Passi (inizio, fine, PID, log)

| passo | inizio | fine | PID | log |
|---|---|---|---|---|
| 0a | 16:30 | 16:34 | - | - |
| 0c | 16:34 | 16:41 | - | - |
| 0e verifica cache (04_verifica_cache) | 16:41 | 16:46 | coda 70539, caffeinate 70540 | ~/tesi_h1_work/rep/notte_16_11/logs/04_verifica_cache.log, .celle.log |
| 0d prova 1 (04_prova_estesa) | 16:46 | 16:56 fermata da me al §12.2 (disco a 2,2 GB: swap) | coda 70539 | logs/04_prova_estesa.log; notebook in 04_prova1_estesa_fermata.out.ipynb |
| 0d prova 2 (04_prova2_estesa), con il rinnovo dei processi | 16:57 | | coda 70539 | logs/04_prova2_estesa.log, .celle.log |
| 1.1 figure tesi da results/soglia (3 _en) | 16:47 | 16:55 | - | - |

## Dove sono (17:15)

- Prova 2 in coda (04_prova2_estesa, dalle 16:57); comando di attesa in background su `fine/04_prova2_estesa.*`.
- Quando finisce: controllare log e uscite; cancellare cache_prova_estesa, 04_prova_estesa.pkl, figures_prova_estesa e
  ~/tesi_h1_work/fig_en/prova_04_estesa (tutti di stanotte; le traduzioni delle loro stringhe sono già nel
  dizionario); poi aggiungere a ~/tesi_h1_work/rep/notte_16_11/queue.txt le righe pronte in
  scratchpad/coda_run.txt (04_rep_estesa, nb03, rep02_S1, rep02_S2, rep02_S5, rep04_S2, rep04_S5, nb01, nb02, nb04leg)
  e lanciare il comando di attesa su 04_rep_estesa (5400 s, da rilanciare se scade).
- Strumenti pronti: rep/tabelle.py --estesa (Passo 2b), rep/notte_16_11/confronta_uscite.py (2a, 3c),
  sync_registro.py (copia del registro), elenco_figure.py (3f), traduzioni.py e fig_en_tools.py (3a, 3e).

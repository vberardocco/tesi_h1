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
- [x] 0d prova breve: codice arrivato in fondo (§15) senza errori; fermata dal disco pieno (cache di prova 2,6 GB + pkl); il comando di attesa ha risvegliato la sessione da solo
- [x] 0e cache: 0 allenamenti nelle celle già nella replica (209 CEBRA, 89 LFADS, 16 GPFA riletti); uscite identiche al 04_rep del 29/10 in tutte le 108 celle di codice in comune, tranne i conteggi degli allenamenti
- [x] 0f commit e copia in ~/tesi_h1_work (ultimo 0e7badc)
- [ ] 1 run lungo (04 esteso): in coda dalle ~17:41, poi nb03, rep02 (S1, S2, S5), rep04 (S2, S5), nb01, nb02, nb04leg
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
| 0d prova 2 (04_prova2_estesa), con il rinnovo dei processi | 16:57 | 17:38: celle 0-200 senza errori di codice; due fermate per disco pieno (17:25 nel §14d, 17:36 nel pkl finale); terzo tentativo fermato da me | coda 70539 | logs/04_prova2_estesa.log, .celle.log |
| 1 run lungo (04_rep_estesa) | ~17:41 | | coda 70539 | logs/04_rep_estesa.log, .celle.log |
| 1.1 figure tesi da results/soglia (3 _en) | 16:47 | 16:55 | - | - |

## Dove sono (17:40)

- Run lungo in coda (04_rep_estesa), poi le copie per le figure. Comando di attesa in background su
  `fine/04_rep_estesa.*` (5400 s; se scade senza file, rilanciarlo).
- Prove cancellate (cache 2,6 GB, pkl 0,8 GB): disco 8,5 GB liberi alle 17:38.
- Quando il 04 finisce: Passo 2 (tabelle.py --estesa, confronta_uscite.py contro 04_rep.out.ipynb fino al §13.4,
  verdetti, registro, proposta); intanto la coda fa nb03 e rep02_S1 (Passo 4 e figura 5.1).

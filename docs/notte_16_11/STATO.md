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
- [x] 1 run lungo (04 esteso): 17:41 → 00:49:57, nessun errore, cache integra; poi nb03 (fatto 00:58), rep02 S1/S2/S5 (fatti), rep04 S2 (fatto 01:08), rep04 S5, nb01, nb02, nb04leg in coda
- [x] 1.1 figure della tesi da results/soglia (3) e le altre 6 figure italiane di results/soglia (commit c16f1bd)
- [x] 1.2 copie pronte: nb03, rep02 (3 sessioni), rep04 S2/S5, nb01, nb02, nb04leg (rep/notte_16_11/make_copie.py); righe di coda pronte
- [x] 1.3 scheletro della mappa (docs/notte_16_11/mappa_dagger.md)
- [x] 1.4 elenco degli includegraphics (mappa, §E-F)
- [x] 1.5 letteratura (docs/notte_16_11/letteratura.md): 4 reggono (una "nella sostanza"), Degenhart non verificata
- [x] 1.6 slide 7 e 9 nella proposta (docs/notte_16_11/proposta_slide_dossier.md)
- [x] picco dello spettro (ctrl_hz): 18,08 Hz con i bin di FALCON e con quelli vecchi (rep/notte_16_11/picco_18hz.py; registro al Passo 2d)
- [x] 2 risultati del 04 esteso (a-f): verdetti_04_estesa.md, tabelle estese, registro (11 righe), proposta (commit f087c31)
- [x] 3 figure in inglese (a-g): coda finita (02_new corretto e rieseguito come nb02b); 36 `_en` nuove rese alle 07:11, il loro controllo visivo NON è fatto; manca 02new_threshold_sketch_en
- [x] 4 mappa dei † e suggerimenti: A1-A28, B, C, D, E, F; 32 schede nel doc L, 46 nel doc X; conteggio del registro (177.375) per ultimo
- [ ] fine: resoconto (scritto fino al Passo 4), memoria (tesi-notte-16-11-esiti, binning aggiornato); manca la chiusura dopo la coda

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

## Dove sono (00:03)

- 00:01:34 allarme disco: 1,19 GB liberi (swap passato da 12 a 13 GB con un file nuovo), poi di nuovo 2,2 GB. Run al
  §14d, 45 dei 60 allenamenti fatti. **Scelta: non fermarlo.** Fermarlo vorrebbe dire rieseguire tutto il notebook
  (i modelli si rileggono, ma il kernel arriverebbe di nuovo allo stesso punto con la stessa memoria); mancano circa
  30-40 minuti. Nuova attesa con soglia d'emergenza 0,6 GB. Alla fine: controllo che nessun .npz/.pt scritto stanotte
  in cache_04 sia troncato (caricamento di ognuno).
- Niente di grande da cancellare tra i file di stanotte (fig_en 21 MB, figures_estesa 2 MB, notebook di prova 3 MB).

## Dove sono (23:45)

- §14b finito alle 22:18 (1 h 07), controlli del controller 22:19-22:33, §14c 22:33-22:55, §14d dalle 22:55 (cella
  191/202): 102 file nuovi in cache alle 23:42, cioè circa 51 dei 60 allenamenti LFADS; restano gli ultimi, le 5
  GPFA e le celle 193-201 (§14.8, §15, salvataggio). Fine attesa verso le 00:30.
- 23:40 il comando di attesa (90 min) è scaduto senza file di fine; rilanciato (75 min, soglia 1,2 GB). Disco 1,9 GB
  liberi, swap 11,5 GB su 12,3, cache_04 6,4 GB.

## Dove sono (22:13)

- 22:11:53 allarme disco: 2,10 GB liberi per un momento (swap a 12 GB), poi di nuovo 3,2 GB. Run ancora nel §14b
  (cella 174, dalle 21:11). Lasciato andare; nuova attesa con soglia 1,2 GB: sotto, fermare il run (la cache conserva i
  modelli finiti) e controllare i file .npz troncati prima di ripartire.

## Dove sono (21:35)

- Run lungo dalle 17:40:53: celle fino al §13.4 e §7-§8 fatte entro le 18:55; §13.5 18:55-19:40; §14a 19:42-21:11;
  §14b dalle 21:11. Stima di fine verso l'1:30 (§14b ~1 h 20, controlli 12 min, §14c 35 min, §14d 2 h).
- 19:10: il comando di attesa è scaduto (90 min) senza file di fine, come previsto; dalle 19:10 alle 21:32 la sessione
  è rimasta ferma per il limite d'uso (il run ha continuato da solo). Alle 21:33 rilanciato con wait_fine_disco.sh
  (esce anche se il disco scende sotto 2,2 GB).
- Disco 3,7 GB liberi alle 21:32 (7,0 alle 19:10): 1,5 GB di modelli nuovi in cache_04 finora (1603 file), swap a
  11 GB. Il kernel del notebook tiene ~5 GB. I sei processi orfani del 27/10 segnalati prima non ci sono più; ce ne
  sono altri 12 dello stesso 27/10 (PID 20457 20458 20631-20634 20936 20937 21065-21068, ~3,6 GB).

- 07:15: coda finita; nb02 corretto (ba3b9f9) e rieseguito; ultime _en rese; resoconto aggiornato ("Aggiornamento delle 07:15")

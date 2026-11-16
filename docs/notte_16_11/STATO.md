# Notte 16/11 · STATO

> **ATTENZIONE (16/11 16:50): il Mac è a BATTERIA (64%, "discharging") e in lowpowermode 1.**
> `caffeinate -s` vale solo con l'alimentatore; con lowpowermode i tempi di calcolo raddoppiano (stima ~14-15 h invece di
> ~7 h 20). Impostazione non toccata (regola). Memoria: 8 GB, swap già a 7,8 GB su 8 prima di iniziare.

Branch del repo: `notte_16_11` (da `slide10_online`, a95869f). Cartella della coda: `~/tesi_h1_work/rep/notte_16_11/`.

## Macchina all'inizio (16/11 16:50)

```
pmset -g:       lowpowermode 1; sleep 0 (impedito da sharingd, Claude, powerd); displaysleep 0
pmset -g batt:  Now drawing from 'Battery Power' · InternalBattery-0 64%; discharging; 8:42 remaining
df -h /System/Volumes/Data: 228Gi, usati 187Gi, liberi 8.7Gi (96%)
vm.swapusage:   total 8192M, used 7812M, free 380M
```

## Checklist

- [x] 0a regole.md e prompt.md (commit d6ec7ea, 16:52)
- [x] 0b situazione della macchina (sopra)
- [ ] 0c rep/make_04_estesa.py e notebook esteso
- [ ] 0d prova breve con la coda e il comando di attesa
- [ ] 0e cache: 0 allenamenti nelle celle già nella replica
- [ ] 0f commit e copia in ~/tesi_h1_work
- [ ] 1 run lungo (04 esteso)
- [ ] 1.x parti leggere: figure tesi da results/soglia, copie 03 e 02_rep S1, scheletro mappa, includegraphics, letteratura, slide 7 e 9
- [ ] 2 risultati del 04 esteso (a-f)
- [ ] 3 figure in inglese (a-g)
- [ ] 4 mappa dei † e suggerimenti
- [ ] fine: resoconto, commit, memoria

## Passi (inizio, fine, PID, log)

| passo | inizio | fine | PID | log |
|---|---|---|---|---|
| 0a | 16:45 | 16:52 | - | - |

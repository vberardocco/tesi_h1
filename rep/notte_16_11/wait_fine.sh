#!/bin/bash
# Comando di attesa (notte del 16/11): termina quando la coda scrive un file di fine per il passo NOME
# (fine/NOME.ok o fine/NOME.falliton) più recente dell'avvio di questo comando, oppure dopo MAX secondi.
# Uso: bash wait_fine.sh NOME [MAX=5400]. Uscita 0 = file trovato (stampato), 2 = scaduto il tempo.
Q="$HOME/tesi_h1_work/rep/notte_16_11"
NAME="$1"; MAX="${2:-5400}"
T0=$(date +%s)
while true; do
  for f in "$Q"/fine/"$NAME".* "$Q"/fine/CODA.terminata; do
    [[ -e "$f" ]] || continue
    if (( $(stat -f %m "$f") >= T0 )); then
      echo "$(date '+%F %T') trovato $(basename "$f"): $(cat "$f")"; tail -3 "$Q/logs/coda.log"; exit 0
    fi
  done
  if (( $(date +%s) - T0 >= MAX )); then
    echo "$(date '+%F %T') scaduto dopo $MAX s senza file di fine per $NAME"; tail -3 "$Q/logs/coda.log"; exit 2
  fi
  sleep 30
done

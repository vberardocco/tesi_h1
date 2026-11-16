#!/bin/bash
# Come wait_fine.sh, ma termina anche se il disco scende sotto SOGLIA GB liberi (per intervenire prima che si riempia).
# Uso: bash wait_fine_disco.sh NOME [MAX=5400] [SOGLIA=2.2]. Uscita 0 = file di fine, 2 = tempo scaduto, 3 = disco basso.
Q="$HOME/tesi_h1_work/rep/notte_16_11"
NAME="$1"; MAX="${2:-5400}"; SOGLIA="${3:-2.2}"
T0=$(date +%s)
while true; do
  for f in "$Q"/fine/"$NAME".* "$Q"/fine/CODA.terminata; do
    [[ -e "$f" ]] || continue
    if (( $(stat -f %m "$f") >= T0 )); then
      echo "$(date '+%F %T') trovato $(basename "$f"): $(cat "$f")"; tail -3 "$Q/logs/coda.log"; exit 0
    fi
  done
  liberi=$(df -k /System/Volumes/Data | awk 'NR==2 {printf "%.2f", $4/1048576}')
  if awk -v l="$liberi" -v s="$SOGLIA" 'BEGIN {exit !(l < s)}'; then
    echo "$(date '+%F %T') disco basso: $liberi GB liberi (soglia $SOGLIA)"; exit 3
  fi
  if (( $(date +%s) - T0 >= MAX )); then
    echo "$(date '+%F %T') scaduto dopo $MAX s senza file di fine per $NAME (disco $liberi GB)"; tail -3 "$Q/logs/coda.log"; exit 2
  fi
  sleep 30
done

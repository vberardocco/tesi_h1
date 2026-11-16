#!/bin/bash
# Coda della notte del 16/11: copia di rep/run_queue.sh con la sua cartella e la sua queue.txt.
# Ogni riga di queue.txt: nome|variabili d'ambiente|comando (eseguito dalla cartella rep/, come la coda del 29/10).
# - salta i passi finiti (done/nome) e quelli falliti 3 volte (failed/nome);
# - rilegge queue.txt dopo ogni passo: si possono aggiungere passi mentre gira;
# - se non c'è niente da fare aspetta; finisce quando queue.txt contiene la riga "#FINE".
# In più rispetto all'originale: dopo ogni passo scrive un file di fine, fine/<nome>.ok oppure
# fine/<nome>.fallito<n> (n = tentativo), a cui si aggancia il comando di attesa (wait_fine.sh).
# Ripartenza: rilanciare questo script. I notebook del 04 rileggono dal disco i modelli già allenati.
Q="$HOME/tesi_h1_work/rep/notte_16_11"
cd "$Q" || exit 1
mkdir -p logs done failed fine
echo "$(date '+%F %T') coda avviata (pid $$)" >> logs/coda.log
while true; do
  ran=0
  while IFS='|' read -r name envs cmd; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ -e "done/$name" ]] && continue
    n=$(cat "failed/$name" 2>/dev/null || echo 0)
    (( n >= 3 )) && continue
    echo "$(date '+%F %T') INIZIO $name (tentativo $((n + 1)))" >> logs/coda.log
    if (cd "$Q/.." && env $envs bash -c "$cmd") < /dev/null >> "logs/$name.log" 2>&1; then
      touch "done/$name"; echo "$(date '+%F %T') FINE   $name" >> logs/coda.log
      date '+%F %T' > "fine/$name.ok"
    else
      echo $((n + 1)) > "failed/$name"; echo "$(date '+%F %T') ERRORE $name (vedi logs/$name.log)" >> logs/coda.log
      date '+%F %T' > "fine/$name.fallito$((n + 1))"
    fi
    ran=1; break
  done < queue.txt
  if (( ran == 0 )); then
    grep -q '^#FINE' queue.txt && break
    sleep 60
  fi
done
echo "$(date '+%F %T') coda terminata" >> logs/coda.log
date '+%F %T' > fine/CODA.terminata

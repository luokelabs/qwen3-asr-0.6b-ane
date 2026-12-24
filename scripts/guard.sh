#!/bin/bash
# guard.sh <log> <cmd...>: start only with >= 40% free memory, stop the job below 15% (a heavy job can hang the machine)
log=$1; shift; free() { memory_pressure | awk '/free percentage/{gsub("%","");print $NF}'; }
for i in $(seq 1 120); do [ "$(free)" -ge 40 ] && break; sleep 10; [ $i = 120 ] && { echo "GUARD: not enough free memory"; exit 3; }; done
nice -n 10 "$@" > "$log" 2>&1 & p=$!; min=100
while kill -0 $p 2>/dev/null; do f=$(free); [ "$f" -lt $min ] && min=$f; if [ "$f" -lt 15 ]; then kill -9 $p; echo "GUARD KILLED at $f% free"; exit 4; fi; sleep 3; done
wait $p; rc=$?; echo "guard: rc $rc, min free $min%"; exit $rc

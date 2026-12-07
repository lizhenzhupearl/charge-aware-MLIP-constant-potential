#!/bin/bash
# X24 data: submit pending groups (<= 10 dirs each) up to the queue cap (total jobs of the user <= MAXQ) and at most WAVE per call.
cd "$(dirname "$0")"; touch submitted_jobs.txt; n=0
while [ -s pending_groups.txt ] && [ $n -lt ${WAVE:-10} ]; do
  [ $(qstat -u $USER 2>/dev/null | tail -n +6 | wc -l) -ge ${MAXQ:-38} ] && { echo "x24: queue at cap"; break; }
  g=$(head -1 pending_groups.txt); i=$(( $(wc -l < submitted_jobs.txt) + 1 ))
  r=$(qsub -N X24-$i -v DIRS="$g" run_series.pbs 2>&1)
  if [[ "$r" =~ ^[0-9]+\. ]]; then echo "$i $r $g" >> submitted_jobs.txt; sed -i 1d pending_groups.txt; n=$((n+1)); else echo "x24 REFUSED: $r"; break; fi
done; echo "x24 drained $n; pending $(wc -l < pending_groups.txt); done $(ls */*/*/LOCPOT atoms/*/OUTCAR 2>/dev/null | wc -l)"

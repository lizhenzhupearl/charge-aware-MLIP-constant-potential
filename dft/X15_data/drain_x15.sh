#!/bin/bash
# X15 data: submit pending groups (<=10 dirs each) one by one up to the queue cap; stop at first refusal. Records "<i> <jobid> <dirs>".
cd "$(dirname "$0")"; touch submitted_jobs.txt; n=0
while [ -s pending_groups.txt ]; do
  [ $(qstat -u $USER 2>/dev/null | tail -n +6 | wc -l) -ge ${MAXQ:-88} ] && { echo "x15: queue at cap"; break; }
  g=$(head -1 pending_groups.txt); i=$(( $(wc -l < submitted_jobs.txt) + 1 ))
  r=$(qsub -N X15-$i -v DIRS="$g" run_series.pbs 2>&1)
  if [[ "$r" =~ ^[0-9]+\. ]]; then echo "$i $r $g" >> submitted_jobs.txt; sed -i 1d pending_groups.txt; n=$((n+1)); else echo "x15 REFUSED: $r"; break; fi
done; echo "x15 drained $n; pending $(wc -l < pending_groups.txt)"

#!/bin/bash
# Submit wave-2 jobs while the account total (all jobs of $USER) is below CAP; stop on the first qsub failure.
cd ~/scratch/modular/dft/C2_AlPt
CAP=90; touch wave2_submitted.txt
[ -f wave2_FAILED ] && { echo "FAILED earlier: $(cat wave2_FAILED)"; exit 2; }
while IFS='|' read -r name wt dirs; do
  [ -z "$name" ] && continue
  grep -qx "$name" wave2_submitted.txt && continue
  n=$(qstat -u $USER 2>/dev/null | tail -n +6 | wc -l)
  [ "$n" -ge "$CAP" ] && { echo "cap reached ($n); waiting"; break; }
  if out=$(qsub -N "$name" -l walltime="$wt" -v DIRS="$dirs" run_series.pbs 2>&1); then
    echo "$name" >> wave2_submitted.txt; echo "submitted $name $out"
  else
    echo "$name: $out" > wave2_FAILED; echo "qsub FAILED: $out"; exit 2
  fi
done < wave2_jobs.txt
echo "done-count $(wc -l < wave2_submitted.txt) / $(grep -c . wave2_jobs.txt)"

#!/bin/bash
# Relaunch of step-1b run mlp seed 1 (first attempt died with CUDA OOM on GPU 6, 3 concurrent fits; log kept as fit_mlp_1.OOM_first_attempt.log).
# Waits until one of GPUs 5-7 has >= 14 GB free (another fit finished), then starts the identical command there. Same seed/steps/M1b.
cd /path/to/repo/mlip/training/x15_train/r1b || exit 1
M1B='{"safe_solve": true, "tot_floor": 0.01}'
while true; do
  for g in 6 5 7; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    if [ "$free" -ge 14000 ]; then
      CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 X15_M1B="$M1B" /path/to/envs/macescf_gpu/bin/python \
        fit_test_r1b2.py mlp 1 1500 step1b/fit_mlp_1.json > step1b/fit_mlp_1.log 2>&1 < /dev/null &
      echo "$! gpu$g mlp_1 step1b/fit_mlp_1.log RELAUNCH $(date -u +%H:%M:%S)UTC" >> step1b/pids.txt
      exit 0
    fi
  done
  sleep 60
done

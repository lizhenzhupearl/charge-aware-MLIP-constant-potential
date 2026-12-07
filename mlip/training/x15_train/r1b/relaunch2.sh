#!/bin/bash
# Rerun of 4 step-1b fits after CUDA OOM (3 fits/GPU too many; peak ~16 GB each) and a double launch of mlp_1. Identical commands; max 2 fits per GPU.
cd /path/to/repo/mlip/training/x15_train/r1b || exit 1
M1B='{"safe_solve": true, "tot_floor": 0.01}'
for spec in "5 mlp 2026101902" "5 mlp 2" "6 charge 1" "6 mlp 1"; do
  set -- $spec; g=$1; kind=$2; seed=$3; tag=${kind}_${seed}
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 X15_M1B="$M1B" setsid nohup /path/to/envs/macescf_gpu/bin/python \
    fit_test_r1b2.py $kind $seed 1500 step1b/fit_${tag}.json > step1b/fit_${tag}.log 2>&1 < /dev/null &
  echo "$! gpu$g $tag step1b/fit_${tag}.log RERUN2 $(date -u +%H:%M:%S)UTC" >> step1b/pids.txt
done

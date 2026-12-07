#!/bin/bash
# X15 R1b step 1b (pre-registered, EXPERIMENTS "X15 — R1b step 1b pre-registration"): 3 variants x 3 seeds x 1500 steps, M1b.
# One seed per GPU (5, 6, 7); the three variants of a seed run concurrently on that GPU. Detached (setsid nohup).
cd /path/to/repo/mlip/training/x15_train/r1b || exit 1
mkdir -p step1b
M1B='{"safe_solve": true, "tot_floor": 0.01}'
: > step1b/pids.txt
for pair in "5 2026101902" "6 1" "7 2"; do
  set -- $pair; gpu=$1; seed=$2
  for kind in linear mlp charge; do
    tag=${kind}_${seed}
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 X15_M1B="$M1B" setsid nohup /path/to/envs/macescf_gpu/bin/python \
      fit_test_r1b2.py $kind $seed 1500 step1b/fit_${tag}.json > step1b/fit_${tag}.log 2>&1 < /dev/null &
    echo "$! gpu$gpu $tag step1b/fit_${tag}.log" >> step1b/pids.txt
  done
done
date -u +"launched %Y-%m-%d %H:%M:%S UTC" >> step1b/pids.txt

#!/bin/bash
# X15 R1b step 1c (pre-registered, EXPERIMENTS "R1b step 1c"): linear arm of 1b rerun with safe_only (no tot_floor). One run per GPU.
cd /path/to/repo/mlip/training/x15_train/r1b || exit 1
M1B="{\"safe_solve\": true}"
: > step1c/pids.txt
for pair in "5 2026101902" "6 1" "7 2"; do
  set -- $pair; gpu=$1; seed=$2; tag=linear_${seed}
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 X15_M1B="$M1B" setsid nohup /path/to/envs/macescf_gpu/bin/python \
    fit_test_r1b2.py linear $seed 1500 step1c/fit_${tag}.json > step1c/fit_${tag}.log 2>&1 < /dev/null &
  echo "$! gpu$gpu $tag step1c/fit_${tag}.log" >> step1c/pids.txt
done
date -u +"launched %Y-%m-%d %H:%M:%S UTC" >> step1c/pids.txt

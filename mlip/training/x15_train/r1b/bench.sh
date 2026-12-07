#!/bin/bash
# Part B sizing: 9 concurrent fits (3 kinds x 3 seeds), 30 steps each, ONE GPU, M1b. Usage: bench.sh <gpu>
cd /path/to/repo/mlip/training/x15_train/r1b && mkdir -p bench
for k in linear mlp charge; do for s in 2026101902 1 2; do
 (CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=8 X15_M1B='{"safe_solve": true, "tot_floor": 0.01}' nohup /path/to/envs/macescf_gpu/bin/python fit_test_r1b2.py $k $s 30 bench/b_${k}_${s}.json > bench/b_${k}_${s}.log 2>&1 < /dev/null &)
done; done

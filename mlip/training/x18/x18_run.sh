#!/bin/bash
# usage: x18_run.sh <system c2|pn> <seed> <gpu> <epochs> <tag>
SYS=$1; SEED=$2; GPU=$3; EP=$4; TAG=$5
B=/path/to/repo/mlip/training
if [ $SYS = c2 ]; then DD=$B/x17c2/data/raw; E0='{13: -3.39962434, 78: -5.68869406}'; else DD=$PN_DIR; E0="$PN_E0"; fi
W=$B/x18/les_${SYS}_s${SEED}${TAG}; mkdir -p $W; cd $W
SWA=""; [ $EP -ge 331 ] && SWA="--swa --start_swa 231 --swa_lr 0.001 --swa_energy_weight 1000.0 --swa_forces_weight 100.0"
CUDA_VISIBLE_DEVICES=$GPU /path/to/envs/x18_les/bin/mace_run_train --name les_${SYS} --model MACELES --seed $SEED \
  --train_file $DD/train.xyz --valid_file $DD/valid.xyz --test_file $DD/test.xyz --E0s "$E0" \
  --energy_key REF_energy --forces_key REF_forces --r_max 7.5 --num_interactions 2 --hidden_irreps 64x0e+64x1o --max_ell 2 --correlation 3 \
  --batch_size 4 --valid_batch_size 8 --lr 0.01 --energy_weight 1.0 --forces_weight 100.0 --ema --ema_decay 0.99 --clip_grad 10.0 \
  --scheduler_patience 15 --lr_factor 0.8 --patience 400 --eval_interval 1 --max_num_epochs $EP $SWA \
  --default_dtype float64 --device cuda --error_table PerAtomMAE --compute_stress False --save_cpu > run.out 2>&1

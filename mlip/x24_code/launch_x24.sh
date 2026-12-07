#!/bin/bash
# X24 runs (protocol mlip/X24_extension_protocol.md §5, approved 2026-11-13): waits until 16:00 (GPU-server overnight rule), then starts
# 2 mu-MLIP (wonly) + 2 E/F-only runs on the 4 GPUs (of 3-7) with the least memory in use; each run is followed by x24_eval.py
# (training pairings, levels, validation and test predictions), so the test predictions are written before any test-pairing DFT.
cd /path/to/repo/mlip/training/x24
now=$(date +%s); t16=$(date -d "today 16:00" +%s); [ $now -lt $t16 ] && sleep $((t16 - now))
export X17_CFG=$PWD/x24_config.json; PY=/path/to/envs/macescf_gpu/bin/python
C=LaFeAsO,CaFeAsF,Bi2O2_Cr2As2,Bi2O2_Fe2Bi2,Pb2F2_Ni2As2,Pb2F2_Cr2Si2,Y2O2_Co2As2,La2O2_Pd2As2
B=/path/to/repo/dft/B2_charged_layers/b2_labels.json,$PWD/labels/x24_b2_labels.json
G=($(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1>=3' | sort -t, -k2 -n | head -4 | cut -d, -f1))
echo "$(date) GPUs ${G[*]}" > runs/launch.log
i=0
for spec in "W 2026101902" "W 2026102401" "EF 2026101902" "EF 2026102401"; do
  set -- $spec; g=${G[$i]}; i=$((i+1)); out=runs/$1_s$2
  if [ $1 = W ]; then a="--mode wonly --b2 $B --b2_comps $C"; else a="--mode efonly"; fi
  ( CUDA_VISIBLE_DEVICES=$g $PY x24_step3w.py --seed $2 --r_max 7.5 $a --out $out > $out.out 2>&1 && \
    CUDA_VISIBLE_DEVICES=$g $PY x24_eval.py $out --seed $2 --sets train,levels,valid,test > $out.eval.out 2>&1; echo "$(date) $out finished $?" >> runs/launch.log ) &
  echo "$(date) started $out on GPU $g" >> runs/launch.log
done
wait

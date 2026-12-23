#!/bin/bash
# Fresh data for both policies. Train feeds 5000+, test feeds 6000+ (two aims); 7000+/8000+ (continuous aims).
cd /data/main/code/badminton_humanoid; export OMP_NUM_THREADS=1
PY=/home/craft/anaconda3/envs/badminton/bin/python; V=research/verify/vsim.py; O=outputs/verify
declare -A POL=([A]=policies/attack.onnx [B]=outputs/research/attack_v2.onnx)
for P in A B; do for M in honest hide; do
$PY $V $O/${P}_two_${M}_test.npz  --policy ${POL[$P]} --first 6000 --feeds 200 --mode $M --workers 30
$PY $V $O/${P}_two_${M}_train.npz --policy ${POL[$P]} --first 5000 --feeds 800 --mode $M --workers 30
$PY $V $O/${P}_cont_${M}_test.npz  --policy ${POL[$P]} --first 8000 --feeds 200 --aims cont --mode $M --workers 30
$PY $V $O/${P}_cont_${M}_train.npz --policy ${POL[$P]} --first 7000 --feeds 800 --aims cont --mode $M --workers 30
done; done
echo DONE

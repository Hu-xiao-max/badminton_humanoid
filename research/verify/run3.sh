#!/bin/bash
cd /data/main/code/badminton_humanoid; export OMP_NUM_THREADS=1
PY=/home/craft/anaconda3/envs/badminton/bin/python
until grep -q DONE outputs/verify/gen.log; do sleep 2; done
$PY research/verify/versus.py outputs/verify/pred_A_two_0.05_iid.npz policies/attack.onnx 38 > outputs/verify/versus_A_two.log 2>&1
$PY research/verify/versus.py outputs/verify/pred_A_cont_0.05_iid.npz policies/attack.onnx 38 > outputs/verify/versus_A_cont.log 2>&1
until [ -f outputs/verify/pred_B_cont_0.05_iid.npz ]; do sleep 2; done
$PY research/verify/versus.py outputs/verify/pred_B_two_0.05_iid.npz outputs/research/attack_v2.onnx 38 > outputs/verify/versus_B_two.log 2>&1
$PY research/verify/versus.py outputs/verify/pred_B_cont_0.05_iid.npz outputs/research/attack_v2.onnx 38 > outputs/verify/versus_B_cont.log 2>&1
echo DONE > outputs/verify/versus.done

#!/bin/bash
cd /data/main/code/badminton_humanoid; export OMP_NUM_THREADS=1
PY=/home/craft/anaconda3/envs/badminton/bin/python; V=research/verify; O=outputs/verify; A=policies/attack.onnx
until [ -f $O/versus.done ]; do sleep 2; done
$PY $V/author_fixed.py 38 > $O/author_fixed.log 2>&1
X="no body, mean/free;adapted, mean/free;adapted, likelier side;adapted, likelier side/free"
$PY $V/stress.py $O/pred_A_two_0.05_iid.npz $A 38 "$X" 250 0 > $O/extra_A_two.log 2>&1
$PY $V/stress.py $O/pred_A_cont_0.05_iid.npz $A 38 "$X" 250 0 > $O/extra_A_cont.log 2>&1
S="no body, own half;naive body, mean;adapted, mean;adapted, half if unsure"
$PY $V/stress.py $O/pred_A_cont_0.05_iid.npz $A 38 "$S" 250 0.03,0.06 > $O/timing_A_cont.log 2>&1
$PY $V/stress.py $O/pred_A_cont_0.1_ar.npz $A 38 "$S" 250 0 > $O/noise_A_cont.log 2>&1
$PY $V/stress.py $O/pred_A_two_0.05_iid.npz $A 38 "$S" 250 0.03,0.06 > $O/timing_A_two.log 2>&1
echo DONE > $O/run4.done

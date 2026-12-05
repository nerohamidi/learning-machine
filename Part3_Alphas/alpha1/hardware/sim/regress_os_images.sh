#!/usr/bin/env bash
# OS-mode regression over many CIFAR-10 test images (the WS flow has software/scripts/regression.py: 50 / 5 / 5 images).
# features[27]: images 0..49, features[24] and [29]: images 0..4; each with zero gating off and on. Every output checked.
# Usage (from Part3_Alphas/alpha1/hardware/sim):  bash regress_os_images.sh   -> os_img_logs/*.log, os_img_logs/summary.txt
# Needs conda envs ml (stimulus; uses the Part 1 checkpoint in Part1_Vanilla/software/result/) and hdl (iverilog).
set -u
mkdir -p os_img_logs stim_os_img
conda run -n hdl iverilog -g2005 -o compiled_os -c filelist
jobs=()
for L in 27 24 29; do
  N=$([ $L = 27 ] && echo 50 || echo 5)
  for ((i=0; i<N; i++)); do
    d=stim_os_img/f${L}_i$i
    [ -f $d/config.txt ] || conda run -n ml --no-capture-output python ../../software/scripts/gen_os_stimulus.py --layer $L --image $i --out $d >/dev/null
    for z in 0 1; do jobs+=("$d $z f${L}_i${i}_zg$z"); done
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P ${NPROC:-6} -L 1 bash -c 'conda run -n hdl vvp compiled_os +dir=$0 +zg=$1 > os_img_logs/$2.log 2>&1'
pass=$(grep -l "RESULT: PASS" os_img_logs/f*.log | wc -l); total=$(ls os_img_logs/f*.log | wc -l)
{ echo "OS multi-image regression: $pass / $total runs PASS"
  for L in 27 24 29; do
    p=$(grep -l "RESULT: PASS" os_img_logs/f${L}_*.log | wc -l); t=$(ls os_img_logs/f${L}_*.log | wc -l)
    m=$(grep -h "mismatches" os_img_logs/f${L}_*.log | awk -F'mismatches: ' '{s+=$2+0} END{print s}')
    echo "  features[$L]: $p / $t PASS, total mismatches $m"
  done; } | tee os_img_logs/summary.txt

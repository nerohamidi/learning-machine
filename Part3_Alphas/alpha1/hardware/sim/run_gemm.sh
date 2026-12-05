#!/bin/bash
# Matrix products of softmax attention and of one ViT block, at N = 64 and 256 tokens, measured in RTL to test the
# cycle model (software/scripts/dataflow_model.py) on shapes it was not calibrated on. Every run also checks its outputs.
# Usage (from Part3_Alphas/alpha1/hardware/sim):  ./run_gemm.sh && python3 summarize_gemm.py > gemm_logs/summary.md
# Needs iverilog (conda env hdl) and a Python with numpy (PY=..., default: conda env ml).
set -e
export PATH=~/miniconda3/envs/hdl/bin:$PATH
PY=${PY:-~/miniconda3/envs/ml/bin/python}
mkdir -p gemm_logs stim_gemm
iverilog -g2005 -Pcore_tb_tiled.len_kij=1 -o compiled_ws1 -c filelist_tiled
iverilog -g2005 -o compiled_os -c filelist
gen() { (cd ../../software && $PY scripts/gen_gemm_stimulus.py "$@" > /dev/null); }
for N in 64 256; do
  #               name            M    K    N     mode
  for spec in "qkT_n$N          $N   8    $N    ws" \
              "pv_n$N           $N   $N   8     os" \
              "qkv_n$N          $N   128  184   os" \
              "proj_n$N         $N   56   128   os" \
              "fc1_n$N          $N   128  256   os" \
              "fc2_n$N          $N   256  128   os"; do
    set -- $spec
    gen --M $2 --K $3 --N $4 --mode $5 --out ../hardware/sim/stim_gemm/$1
  done
done
run() {  # $1 = stimulus dir name; gating off (cycle counts do not depend on it)
  local d=$1 c=compiled_os a="+zg=0"
  case $d in qkT*) c=compiled_ws1; a="+fast=1 +zg=0";; esac
  vvp $c +dir=stim_gemm/$d $a > gemm_logs/$d.log 2>&1
  printf "%-22s %s\n" $d "$(grep -h RESULT gemm_logs/$d.log)"
}
export -f run
ls stim_gemm | xargs -P 8 -I{} bash -c 'run {}'

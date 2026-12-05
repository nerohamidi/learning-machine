#!/usr/bin/env bash
# Reproduces every result in ../result/vit_ext/ (one job at a time; ~9.5 h on an RTX 3080, see README "Run time").
# Finished runs (result JSON present) are skipped, so the script resumes after an interruption.
# Usage (conda env ml; the RTL check also needs Icarus Verilog from env hdl):  bash run_all_ext.sh
set -e
cd "$(dirname "$0")"
R="python run.py scratch"

ranks() {  # task epochs [ranks...]: softmax, no attention, linear rank 8 (hardware head) and wider ranks
  local t=$1 e=$2; shift 2
  $R --task $t --epochs $e --mixer softmax $SMX_FLEX
  $R --task $t --epochs $e --mixer linear
  $R --task $t --epochs $e --mixer none
  for r in "$@"; do $R --task $t --epochs $e --mixer linear_flex --rank $r; done
}

# CIFAR-pair (N = 128): rank sweep, 3 seeds of the rank-8 configurations, hardware recipe
SMX_FLEX= ranks cifarpair 60 16 32 64
for s in 1 2; do for m in softmax linear none; do $R --task cifarpair --epochs 60 --mixer $m --seed $s; done; done
python run.py hw --task cifarpair

# CIFAR-pair with 4x8 patches (N = 64): hardware recipe, then the heads through the unchanged RTL testbench
SMX_FLEX= ranks cifarpair64 60 32
python run.py hw --task cifarpair64
(cd ../../hardware/sim && iverilog -g2005 -o compiled -c filelist)
python rtl_check.py --task cifarpair64

# N = 256: softmax with --flex (fused SDPA kernel, same function; vit.Block's explicit 256x256 scores spill a 10 GB GPU)
SMX_FLEX=--flex ranks scifar16 40 16 32 64
python run.py hw --task scifar16 --ft_epochs 20 --qat_epochs 20

# associative recall
SMX_FLEX= ranks mqar64n128k256 30 16 32 64
python run.py hw --task mqar64n128k256 --ft_epochs 15 --qat_epochs 15
SMX_FLEX=--flex ranks mqar128n256k512 30 32

python summarize.py

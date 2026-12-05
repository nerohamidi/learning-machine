#!/bin/bash
# Zero skipping by addressing (alpha 2 extension): full regression on the unchanged ../verilog RTL.
#   logs_ext/  testbench address lists: core_tb_win.v (+addr=0 baseline, 1 window/pad skip, 2 window/zero skip; zg 0/1)
#              and core_tb_os_skip.v (+skip=0/1)
#   logs_rtl/  the RTL address generator (rtl/): core_tb_win_rtl.v (+addr=1/2), core_tb_os_rtl.v, look-ahead W = 4/8/16;
#              random-data stress layers (stim_rand/, W = 8); mutation runs that must FAIL
# Image 0 of features[27], [24], [29] (stimulus in ../sim/stim_f*, ../sim/stim_os_f*) and the channel-regrouped [24]
# (stim_f24_perm/). results_full/ has the same tables over 10 (f27) / 5 (f24, f29) images.
# stim_rand/ is generated on first use by ../../software/scripts/gen_rand_stim.py (numpy only).
# Usage (Icarus Verilog + Python 3):  ./run_zg_addr.sh [jobs=3] [resume]
#   then: python3 summarize_ext.py > summary_ext.md; python3 summarize_rtl.py > summary_rtl.md   (~40 min at 3 jobs)
cd "$(dirname "$0")"
J=${1:-3}
mkdir -p logs_ext logs_rtl
[ -d stim_rand ] || python3 ../../software/scripts/gen_rand_stim.py --out stim_rand > /dev/null \
  || { echo "stim_rand/ missing: run  python3 ../../software/scripts/gen_rand_stim.py --out stim_rand  with numpy (e.g. env ml)"; exit 1; }
iverilog -g2005 -o compiled_win -c filelist_win || exit 1
iverilog -g2005 -o compiled_os_skip -c filelist_os_skip || exit 1
for w in 4 8 16; do
  case $w in 4) P="-PX.GW=4 -PX.GLW=2 -PX.GCAP=16 -PX.GLC=4 -PX.GGB=9";;
             8) P="";;
            16) P="-PX.GW=16 -PX.GLW=4 -PX.GCAP=64 -PX.GLC=6 -PX.GGB=7";; esac
  iverilog -g2005 ${P//X/core_tb_win_rtl} -o compiled_win_rtl_w$w -c filelist_win_rtl || exit 1
  iverilog -g2005 ${P//X/core_tb_os_rtl}  -o compiled_os_rtl_w$w  -c filelist_os_rtl  || exit 1
done
ws_dir() { [ $1 = 24_perm ] && echo stim_f24_perm || echo ../sim/stim_f$1; }
{
  # <binary> <log dir> <log name> <plusargs...>
  for L in 27 24 29 24_perm; do d=$(ws_dir $L)
    echo "compiled_win logs_ext img0_f${L}_a0z0 +dir=$d +fast=1 +zg=0 +addr=0"
    echo "compiled_win logs_ext img0_f${L}_a0z1 +dir=$d +fast=1 +zg=1 +addr=0"
    echo "compiled_win logs_ext img0_f${L}_a1z1 +dir=$d +fast=1 +zg=1 +addr=1"
    echo "compiled_win logs_ext img0_f${L}_a2z1 +dir=$d +fast=1 +zg=1 +addr=2"
    echo "compiled_win_rtl_w8 logs_rtl img0_f${L}_a1_w8 +dir=$d +fast=1 +zg=1 +addr=1"
    for w in 4 8 16; do echo "compiled_win_rtl_w$w logs_rtl img0_f${L}_a2_w$w +dir=$d +fast=1 +zg=1 +addr=2"; done
  done
  for L in 27 24 29; do d=../sim/stim_os_f$L
    echo "compiled_os_skip logs_ext os_img0_f${L}_s0z0 +dir=$d +zg=0 +skip=0"
    echo "compiled_os_skip logs_ext os_img0_f${L}_s0z1 +dir=$d +zg=1 +skip=0"
    echo "compiled_os_skip logs_ext os_img0_f${L}_s1z1 +dir=$d +zg=1 +skip=1"
    for w in 4 8 16; do echo "compiled_os_rtl_w$w logs_rtl os_img0_f${L}_s1_w$w +dir=$d +zg=1 +skip=1"; done
  done
  for d in stim_rand/ws_*; do c=${d#stim_rand/ws_}
    echo "compiled_win_rtl_w8 logs_rtl rand_${c}_a1_w8 +dir=$d +fast=1 +zg=1 +addr=1"
    echo "compiled_win_rtl_w8 logs_rtl rand_${c}_a2_w8 +dir=$d +fast=1 +zg=1 +addr=2"
    echo "compiled_os_rtl_w8 logs_rtl rand_os_${c}_s1_w8 +dir=stim_rand/os_$c +zg=1 +skip=1"
  done
  echo "compiled_win_rtl_w8 logs_rtl img0_f27_mut2_w8 +dir=../sim/stim_f27 +fast=1 +zg=1 +addr=2 +mut=1"
  echo "compiled_win_rtl_w8 logs_rtl img0_f24_mut1_w8 +dir=../sim/stim_f24 +fast=1 +zg=1 +addr=1 +mut=1"
  echo "compiled_os_rtl_w8 logs_rtl os_img0_f27_mut1_w8 +dir=../sim/stim_os_f27 +zg=1 +skip=1 +mut=1"
  echo "compiled_os_rtl_w8 logs_rtl os_img0_f29_mut1_w8 +dir=../sim/stim_os_f29 +zg=1 +skip=1 +mut=1"
} | if [ "$2" = resume ]; then while read -r b d n rest; do grep -q "RESULT:" $d/$n.log 2>/dev/null || echo "$b $d $n $rest"; done; else cat; fi \
  | xargs -P "$J" -L 1 bash -c 'vvp -n $1 "${@:4}" > $2/$3.log 2>&1; echo "$3 $(grep -o "RESULT: [A-Z]*" $2/$3.log)"' _

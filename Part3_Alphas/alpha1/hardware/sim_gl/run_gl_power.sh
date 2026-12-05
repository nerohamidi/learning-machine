#!/bin/bash
# Gate-level verification + simulation-driven power of the FPGA corelet (final +alpha design).
#   1. run a testbench against the post-fit netlist (50 MHz clock) -> logs/<name>.log (RESULT line = verification)
#   2. cut the VCD to the measured window, corelet as top          -> $WIN/vcd/<name>.vcd
#   3. Quartus power analyzer with that VCD (glitch filtering on)  -> reports/<name>/ (summary + hierarchy table)
# Steps 1-2 run in parallel (-j), step 3 one at a time (one Quartus project).
# Usage (from Part3_Alphas/alpha1/hardware/sim_gl, after ./compile_gl.sh):  ./run_gl_power.sh [-j N] name1 name2 ...   (names below)
set -e
export PATH=~/miniconda3/envs/hdl/bin:$PATH
WIN=${WIN:-/mnt/c/Users/Nero/ece284_fpga_ieee/fpga}   # Windows copy of the fitted final-design project (Quartus cannot use \\wsl$ paths); set for your machine
WINDOS=${WINDOS:-'C:\Users\Nero\ece284_fpga_ieee\fpga'}
QPOW='C:\intelFPGA_lite\20.1\quartus\bin64\quartus_pow.exe'
J=3
if [ "$1" = "-j" ]; then J=$2; shift 2; fi
mkdir -p logs vcd reports $WIN/vcd

args_of() {   # workload name -> "compiled-binary plusargs"
  case $1 in
    p1)            echo "comp_p1_gl" ;;
    ws_f*_zg*)     L=${1#ws_f}; L=${L%%_*}; z=${1##*zg}; echo "comp_tiled_gl +dir=stim_f$L +fast=1 +zg=$z" ;;
    wst_f*)        L=${1#wst_f}; echo "comp_tiled_gl +dir=stim_f$L +fast=0" ;;
    os_rand_zg*)   z=${1##*zg}; echo "comp_os_gl +dir=stim_os_rand +zg=$z" ;;
    os_f*_zg*)     L=${1#os_f}; L=${L%%_*}; z=${1##*zg}; echo "comp_os_gl +dir=stim_os_f$L +zg=$z" ;;
    attn_l0_zg*)   z=${1##*zg}; echo "comp_attn_gl +dir=stim_attn_l0 +zg=$z" ;;
    attn_rand_zg*) z=${1##*zg}; echo "comp_attn_gl +dir=stim_attn_rand +zg=$z" ;;
    p2_diff_zg*)   z=${1##*zg}; echo "comp_p2_gl +mode=diff +zg=$z" ;;
    p2_conv)       echo "comp_p2_gl +mode=conv" ;;
    *) echo "unknown workload $1" >&2; exit 1 ;;
  esac
}

sim_one() {
  local n=$1; set -- $(args_of $n); local bin=$1; shift
  # resume: reuse the windowed VCD of an earlier completed run
  if [ -f $WIN/vcd/$n.vcd ] && grep -q "GL_WINDOW end" logs/$n.log 2>/dev/null; then touch vcd/$n.ready; return; fi
  local power=1; [ "$n" = p1 ] && power=0
  local dump=""; [ $power = 1 ] && dump="+glvcd=../sim_gl/vcd/$n.vcd"
  (cd ../sim && vvp ../sim_gl/$bin "$@" $dump > ../sim_gl/logs/$n.log 2>&1)
  printf "%-16s %s\n" $n "$(grep -h 'RESULT\|No error detected' logs/$n.log | head -1)"
  if [ $power = 1 ]; then
    python3 vcd_window.py vcd/$n.vcd $WIN/vcd/$n.vcd logs/$n.log > /dev/null && rm -f vcd/$n.vcd
    touch vcd/$n.ready
  fi
}
export -f sim_one args_of
export WIN

# simulations in parallel; Quartus picks up each windowed VCD as it becomes ready
printf "%s\n" "$@" | xargs -P $J -I{} bash -c 'sim_one {}' &
SIMS=$!
for n in "$@"; do
  [ "$n" = p1 ] && continue
  while [ ! -f vcd/$n.ready ]; do
    if ! kill -0 $SIMS 2>/dev/null && [ ! -f vcd/$n.ready ]; then echo "$n: no VCD"; continue 2; fi
    sleep 20
  done
  cmd.exe /c "cd /d $WINDOS && $QPOW corelet -c corelet --input_vcd=vcd/$n.vcd --vcd_filter_glitches=on" \
      > logs/$n.pow.out 2>&1 || true
  mkdir -p reports/$n
  cp $WIN/output_files/corelet.pow.summary reports/$n/
  # hierarchy table + confidence details (the full .rpt is ~60 MB with signal activities)
  cp $WIN/output_files/corelet.pow.rpt reports/$n/full.rpt   # reading it in place over /mnt/c is slow
  python3 pow_extract.py reports/$n/full.rpt > reports/$n/pow_hier.txt && rm -f reports/$n/full.rpt
  rm -f $WIN/vcd/$n.vcd vcd/$n.ready
  printf "%-16s power: %s\n" $n "$(grep 'Core Dynamic' reports/$n/corelet.pow.summary)"
done
wait

#!/bin/bash
# compile every gate-level testbench against the post-fit netlist (about 3 min each; run in parallel)
# Usage (from Part3_Alphas/alpha1/hardware/sim_gl, conda env hdl, netlist/ filled as in README.md): ./compile_gl.sh
set -e
export PATH=~/miniconda3/envs/hdl/bin:$PATH
./make_gl_tbs.sh
for s in p1 tiled os attn p2; do
  iverilog -g2005 -DGATE_LEVEL -I../sim -I. -o comp_${s}_gl -c filelist_gl_$s > compile_$s.log 2>&1 &
done
wait
ls -la comp_*_gl

#!/bin/bash
# Gate-level (post-fit) simulation of the FPGA corelet: makes copies of the RTL testbenches in ../verilog that
#  - run the clock at 50 MHz (the #0.5 half periods become #10 ns; the final corelet's Fmax is 50.32 MHz),
#    so the toggle rates in the VCD are the real ones at that clock
#  - with +glvcd=<file>, dump only the corelet (the part mapped on the FPGA) and print the monitor window
#    (mon_en) in ps, which vcd_window.py uses to cut the VCD for the Quartus power analyzer (run_gl_power.sh)
# Usage (from Part3_Alphas/alpha1/hardware/sim_gl): ./make_gl_tbs.sh   (compile_gl.sh calls it)
set -e
# RTL testbench -> gate-level copy (names used by filelist_gl_*)
for pair in core_tb_part1:core_tb core_tb_tiled:core_tb_tiled core_tb:core_tb_os core_tb_attn:core_tb_attn core_tb_p2:core_tb_p2; do
  src=${pair%%:*}; dst=${pair##*:}
  sed -e 's/#0\.5 clk/#10 clk/' \
      -e "s#^endmodule#\`include \"gl_dump.vh\"\nendmodule#" ../verilog/$src.v > ${dst}_gl.v
  # the Part 1 template testbench has no activity monitor: give it a mon_en (always 0) so gl_dump.vh binds
  grep -q toggle_mon.vh ${dst}_gl.v || sed -i 's#^`include "gl_dump.vh"#reg mon_en = 0;\n`include "gl_dump.vh"#' ${dst}_gl.v
done

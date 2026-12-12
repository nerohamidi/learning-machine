# Core-only Fmax of the final corelet: same RTL, device, settings and SDC as run_flow.tcl, but every port except
# clk is a VIRTUAL_PIN, so no path ends at a physical pin. In the real system the corelet's I/O connects to the
# SRAMs inside the same chip, so the pin paths of the corelet-as-top build are an artifact of the mapping.
# Usage (from Part4_docs/fpga):  quartus_sh -t run_flow_vpin.tcl   then   quartus_sta -t sta_regreg.tcl
# RTL defaults to the final design (Part3_Alphas/alpha1/hardware/verilog); set env RTL for another verilog/ folder.
# The Part 1 / Part 2 / OS-tied-off fits used the variants of this script saved in reports_vpin_{p1,p2,noos}/.
package require ::quartus::project
package require ::quartus::flow
set proj corelet_vpin
if {[info exists ::env(RTL)]} { set rtl $::env(RTL) } else { set rtl ../../Part3_Alphas/alpha1/hardware/verilog }
if {[project_exists $proj]} { project_open $proj -revision $proj } else { project_new $proj -revision $proj }
remove_all_global_assignments -name VERILOG_FILE   ;# an existing .qsf keeps its old file list: replace it, don't add to it
set_global_assignment -name FAMILY "Cyclone IV GX"
set_global_assignment -name DEVICE EP4CGX150DF31I7AD
set_global_assignment -name TOP_LEVEL_ENTITY corelet
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files
set_global_assignment -name MIN_CORE_JUNCTION_TEMP -40
set_global_assignment -name MAX_CORE_JUNCTION_TEMP 100
foreach f {mac.v mac_tile.v mac_row.v mac_array.v fifo_mux_2_1.v fifo_mux_8_1.v fifo_mux_16_1.v
           fifo_depth64.v l0.v ofifo.v sfu.v corelet.v} {
  set_global_assignment -name VERILOG_FILE $rtl/$f
}
set_global_assignment -name SDC_FILE corelet.sdc
set_global_assignment -name OPTIMIZATION_MODE "HIGH PERFORMANCE EFFORT"
foreach p {reset load execute l0_wr l0_rd ofifo_rd acc relu act_signed src_ofifo shift4 add_q acc_ld os drain zg wuns
           ififo_wr ififo_rd norm amax_en rq nib_sel wr_raw ofifo_valid l0_in[*] ififo_in[*] pmem_q[*] sfp_out[*]} {
  set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
set_global_assignment -name POWER_DEFAULT_TOGGLE_RATE "20%"
set_global_assignment -name POWER_DEFAULT_INPUT_IO_TOGGLE_RATE "20%"
export_assignments
execute_module -tool map
execute_module -tool fit
execute_module -tool sta -args "--do_report_timing"
project_close

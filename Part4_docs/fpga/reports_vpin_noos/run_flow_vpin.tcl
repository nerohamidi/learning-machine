# Core-only Fmax of the final corelet: same RTL, device, settings and SDC as run_flow.tcl, but every port except
# clk is a VIRTUAL_PIN, so no path ends at a physical pin. In the real system the corelet's I/O connects to the
# SRAMs inside the same chip, so the pin paths of the corelet-as-top build are an artifact of the mapping.
# Usage (from a copy of hardware/fpga next to ../verilog):  quartus_sh -t run_flow_vpin.tcl
package require ::quartus::project
package require ::quartus::flow
set proj corelet_vpin
set rtl  ../verilog
if {[project_exists $proj]} { project_open $proj -revision $proj } else { project_new $proj -revision $proj }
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
foreach p {reset load execute l0_wr l0_rd ofifo_rd acc relu act_signed src_ofifo shift4 add_q acc_ld os drain zg wuns ififo_wr ififo_rd norm amax_en rq nib_sel wr_raw ofifo_valid l0_in[*] ififo_in[*] pmem_q[*] sfp_out[*]} {
  set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
set_global_assignment -name POWER_DEFAULT_TOGGLE_RATE "20%"
set_global_assignment -name POWER_DEFAULT_INPUT_IO_TOGGLE_RATE "20%"
export_assignments
execute_module -tool map
execute_module -tool fit
execute_module -tool sta -args "--do_report_timing"
project_close

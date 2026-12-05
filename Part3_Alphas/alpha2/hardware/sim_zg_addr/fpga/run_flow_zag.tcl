# Alpha 2 extension: virtual-pin fit of the address generator, same device / settings / SDC method as the IEEE
# flow (Part4_docs/fpga/run_flow_vpin.tcl), so its numbers compare with Part4_docs/fpga/reports_vpin
# (final corelet 80.54 MHz reg-reg, 27,729 LE).
# Usage (Quartus on Windows; from a copy of this fpga/ with ../rtl and ../../verilog beside it, as in the repo):
#   quartus_sh -t run_flow_zag.tcl <top> [W]      top = zag_top | corelet_zag;  W = 4 | 8 | 16 (zag_top only)
#   then quartus_sta -t sta_regreg_zag.tcl <revision>
package require ::quartus::project
package require ::quartus::flow
set top [lindex $argv 0]
set W 8
if {[llength $argv] > 1} { set W [lindex $argv 1] }
set rev ${top}_w$W
if {[project_exists $rev]} { project_open $rev -revision $rev } else { project_new $rev -revision $rev }
set_global_assignment -name FAMILY "Cyclone IV GX"
set_global_assignment -name DEVICE EP4CGX150DF31I7AD
set_global_assignment -name TOP_LEVEL_ENTITY $top
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files
set_global_assignment -name MIN_CORE_JUNCTION_TEMP -40
set_global_assignment -name MAX_CORE_JUNCTION_TEMP 100
foreach f {zg_fbuf.v zg_addr_gen.v guard_file.v zg_list_ram.v zag_top.v corelet_zag.v} {
  set_global_assignment -name VERILOG_FILE ../rtl/$f
}
foreach f {mac.v mac_tile.v mac_row.v mac_array.v fifo_mux_2_1.v fifo_mux_8_1.v fifo_mux_16_1.v
           fifo_depth64.v l0.v ofifo.v sfu.v corelet.v} {
  set_global_assignment -name VERILOG_FILE ../../verilog/$f
}
array set lw {4 2 8 3 16 4}
array set cp {4 16 8 32 16 64}
array set lc {4 4 8 5 16 6}
array set gb {4 9 8 8 16 7}
if {$top eq "zag_top"} {
  set_parameter -name W $W
  set_parameter -name LW $lw($W)
  set_parameter -name CAP $cp($W)
  set_parameter -name LC $lc($W)
  set_parameter -name GB $gb($W)
}
set_global_assignment -name SDC_FILE corelet.sdc
set_global_assignment -name OPTIMIZATION_MODE "HIGH PERFORMANCE EFFORT"
set_global_assignment -name POWER_DEFAULT_TOGGLE_RATE "20%"
set_global_assignment -name POWER_DEFAULT_INPUT_IO_TOGGLE_RATE "20%"
foreach p {reset load execute l0_wr l0_rd ofifo_rd acc relu act_signed src_ofifo shift4 add_q acc_ld os drain zg wuns
           ififo_wr ififo_rd norm amax_en rq nib_sel wr_raw ofifo_valid l0_in[*] ififo_in[*] pmem_q[*] sfp_out[*]
           start mode skip hold hh[*] kij[*] base[*] wbase[*] nsteps[*] v xaddr[*] waddr[*] oidx[*] fin busy
           g_start g_mode g_skip g_hold g_hh[*] g_kij[*] g_base[*] g_wbase[*] g_nsteps[*] g_v g_xaddr[*] g_waddr[*]
           g_oidx[*] g_fin g_busy xg_we xg_wa[*] xg_wd wg_we wg_wa[*] wg_wd lbuf_w lbuf_r lidx[*] ldata[*] lcnt[*]} {
  set_instance_assignment -name VIRTUAL_PIN ON -to $p
}
export_assignments
execute_module -tool map
execute_module -tool fit
execute_module -tool sta
load_package report
load_report
set pan "Fitter||Resource Section||Fitter Resource Utilization by Entity"
set fo [open entity_${rev}.txt w]
for {set i 0} {$i < [get_number_of_rows -name $pan]} {incr i} { puts $fo [join [get_report_panel_row -name $pan -row $i] " | "] }
close $fo
unload_report
project_close

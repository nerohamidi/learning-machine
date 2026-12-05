# quartus_sta -t sta_regreg_zag.tcl <revision> : reg-reg timing of a run_flow_zag.tcl fit with corelet_regreg.sdc
project_open [lindex $argv 0] -revision [lindex $argv 0]
create_timing_netlist -model slow -temperature 100 -voltage 1200
read_sdc corelet_regreg.sdc
update_timing_netlist
set f [open regreg_[lindex $argv 0].txt w]
foreach_in_collection p [get_timing_paths -setup -npaths 5] {
  puts $f "[get_path_info $p -slack] [get_node_info -name [get_path_info $p -from]] -> [get_node_info -name [get_path_info $p -to]] data [get_path_info $p -data_delay]"
}
set p [get_timing_paths -setup -npaths 1]
foreach_in_collection q $p { set s [get_path_info $q -slack] }
puts $f "slow 100C: worst slack $s ns at 4 ns -> Fmax [format %.2f [expr 1000.0/(4.0-$s)]] MHz"
close $f
delete_timing_netlist
project_close

# Register-to-register timing only (core Fmax): the corelet's ports connect to on-chip SRAMs in the real system,
# so paths that start or end at a corelet port are excluded here; used with run_flow_vpin.tcl's fit.
create_clock -name clk -period 4.000 [get_ports clk]
derive_clock_uncertainty
set_false_path -from [remove_from_collection [all_inputs] [get_ports clk]]
set_false_path -to [all_outputs]

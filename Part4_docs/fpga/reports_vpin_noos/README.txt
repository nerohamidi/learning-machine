Final corelet with the OS-only controls tied to 0 inside corelet.v (corelet_noos.v: IFIFO rd/wr = 0, mac_array os/drain = 0),
so synthesis removes the OS datapath. Same virtual-pin flow as reports_vpin/ (run_flow_vpin.tcl + sta_regreg.tcl).
Compare with reports_vpin/ (final design) to isolate the cost of the WS/OS switch. reports_vpin_p1/ and reports_vpin_p2/ are the
Part 1 and Part 2 corelets refit the same way, so all register-to-register Fmax numbers come from one method.
Windows build dirs: C:\Users\Nero\ece284_fpga_{p1,p2,noos}_vpin

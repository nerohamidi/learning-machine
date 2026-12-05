@echo off
set Q=C:\intelFPGA_lite\20.1\quartus\bin64
cd /d C:\Users\Nero\ece284_fpga_zag\fpga
%Q%\quartus_sh.exe -t run_flow_zag.tcl %1 %2 > flow_%1_w%2.txt 2>&1
%Q%\quartus_sta.exe -t sta_regreg_zag.tcl %1_w%2 > sta_%1_w%2.txt 2>&1
type regreg_%1_w%2.txt

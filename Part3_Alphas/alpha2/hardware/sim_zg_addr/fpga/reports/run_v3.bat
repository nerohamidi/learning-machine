@echo off
cd /d C:\Users\Nero\ece284_fpga_zag\fpga
call run_one.bat zag_top 8
call run_one.bat corelet_zag 8
call run_one.bat zag_top 4
call run_one.bat zag_top 16

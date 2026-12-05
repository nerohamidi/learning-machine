// Alpha 2 extension: fit top for the address-generation hardware alone: zg_addr_gen + the two guard-bit
// files it reads (xmem flags, wmem flags) + the WS prescan issue list (zg_list_ram). Every port except clk is a virtual pin in the fit
// (fpga/run_flow_zag.tcl), so the numbers are its logic/register/RAM cost and its register-to-register Fmax.
`timescale 1ns/1ps
module zag_top #(parameter W = 8, parameter LW = 3, parameter CAP = 32, parameter LC = 5, parameter GB = 8)
  (input clk, input reset,
   input start, input mode, input skip, input hold,
   input [5:0] hh, input [3:0] kij, input [10:0] base, input [10:0] wbase, input [10:0] nsteps,
   output v, output [10:0] xaddr, output [10:0] waddr, output [10:0] oidx, output fin, output busy,
   // guard-file writes (from the SRAM write path: address + "word is all zero")
   input xg_we, input [10:0] xg_wa, input xg_wd,
   input wg_we, input [10:0] wg_wa, input wg_wd,
   // prescan issue list (WS): buffer select for writing / reading, read index and data, entries written
   input lbuf_w, input lbuf_r, input [5:0] lidx, output [21:0] ldata, output [6:0] lcnt);
  wire fx_req, fw_req;
  wire [GB-1:0] fx_g, fw_g;
  wire [W-1:0]  fx_d, fw_d;
  zg_addr_gen #(.W(W), .LW(LW), .CAP(CAP), .LC(LC), .GB(GB)) gen (
    .clk(clk), .reset(reset), .start(start), .mode(mode), .skip(skip), .hold(hold),
    .hh(hh), .kij(kij), .base(base), .wbase(wbase), .nsteps(nsteps),
    .v(v), .xaddr(xaddr), .waddr(waddr), .oidx(oidx), .fin(fin), .busy(busy),
    .fx_req(fx_req), .fx_g(fx_g), .fx_d(fx_d), .fw_req(fw_req), .fw_g(fw_g), .fw_d(fw_d));
  zg_list_ram lr (.clk(clk), .wbuf(lbuf_w), .start(start), .v(v), .xaddr(xaddr), .oidx(oidx),
    .rbuf(lbuf_r), .ridx(lidx), .rdata(ldata), .wcnt(lcnt));
  guard_file #(.W(W), .LW(LW), .GB(GB)) gx (.clk(clk), .we(xg_we), .wa(xg_wa), .wd(xg_wd), .re(fx_req), .rg(fx_g), .rd(fx_d));
  guard_file #(.W(W), .LW(LW), .GB(GB)) gw (.clk(clk), .we(wg_we), .wa(wg_wa), .wd(wg_wd), .re(fw_req), .rg(fw_g), .rd(fw_d));
endmodule

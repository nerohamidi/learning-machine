// Alpha 2 extension: fit top = the unchanged final corelet + the address-generation hardware (zag_top) in one
// design, to see whether adding the generator changes the corelet's register-to-register Fmax or its size.
// The two are independent blocks (in the real system the generator drives the SRAM addresses, i.e. the
// controller side, not the corelet), so every port is simply passed through as a virtual pin.
`timescale 1ns/1ps
module corelet_zag (clk, reset, load, execute, l0_wr, l0_rd, ofifo_rd, acc, relu,
                    act_signed, src_ofifo, shift4, add_q, acc_ld, os, drain, zg, wuns, ififo_wr, ififo_rd,
                    norm, amax_en, rq, nib_sel, wr_raw, l0_in, ififo_in, pmem_q, ofifo_valid, sfp_out,
                    g_start, g_mode, g_skip, g_hold, g_hh, g_kij, g_base, g_wbase, g_nsteps,
                    g_v, g_xaddr, g_waddr, g_oidx, g_fin, g_busy,
                    xg_we, xg_wa, xg_wd, wg_we, wg_wa, wg_wd, lbuf_w, lbuf_r, lidx, ldata, lcnt);
  parameter bw = 4, psum_bw = 16, col = 8, row = 8;
  input  clk, reset;
  input  load, execute, l0_wr, l0_rd, ofifo_rd, acc, relu;
  input  act_signed, src_ofifo, shift4, add_q, acc_ld;
  input  os, drain, zg, wuns, ififo_wr, ififo_rd, norm, amax_en, rq, nib_sel, wr_raw;
  input  [row*bw-1:0] l0_in;  input [col*bw-1:0] ififo_in;  input [psum_bw*col-1:0] pmem_q;
  output ofifo_valid;  output [psum_bw*col-1:0] sfp_out;
  input  g_start, g_mode, g_skip, g_hold;  input [5:0] g_hh;  input [3:0] g_kij;
  input  [10:0] g_base, g_wbase, g_nsteps;
  output g_v, g_fin, g_busy;  output [10:0] g_xaddr, g_waddr, g_oidx;
  input  xg_we, xg_wd, wg_we, wg_wd;  input [10:0] xg_wa, wg_wa;
  input  lbuf_w, lbuf_r;  input [5:0] lidx;  output [21:0] ldata;  output [6:0] lcnt;

  corelet #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row)) corelet_instance (
    .clk(clk), .reset(reset), .load(load), .execute(execute), .l0_wr(l0_wr), .l0_rd(l0_rd),
    .ofifo_rd(ofifo_rd), .acc(acc), .relu(relu), .act_signed(act_signed), .src_ofifo(src_ofifo),
    .shift4(shift4), .add_q(add_q), .acc_ld(acc_ld), .os(os), .drain(drain), .zg(zg), .wuns(wuns),
    .ififo_wr(ififo_wr), .ififo_rd(ififo_rd), .norm(norm), .amax_en(amax_en), .rq(rq), .nib_sel(nib_sel),
    .wr_raw(wr_raw), .l0_in(l0_in), .ififo_in(ififo_in), .pmem_q(pmem_q),
    .ofifo_valid(ofifo_valid), .sfp_out(sfp_out));
  zag_top zag_instance (.clk(clk), .reset(reset), .start(g_start), .mode(g_mode), .skip(g_skip), .hold(g_hold),
    .hh(g_hh), .kij(g_kij), .base(g_base), .wbase(g_wbase), .nsteps(g_nsteps),
    .v(g_v), .xaddr(g_xaddr), .waddr(g_waddr), .oidx(g_oidx), .fin(g_fin), .busy(g_busy),
    .xg_we(xg_we), .xg_wa(xg_wa), .xg_wd(xg_wd), .wg_we(wg_we), .wg_wa(wg_wa), .wg_wd(wg_wd),
    .lbuf_w(lbuf_w), .lbuf_r(lbuf_r), .lidx(lidx), .ldata(ldata), .lcnt(lcnt));
endmodule

// Alpha 2 extension (zero skipping by addressing): the address generator as synthesizable RTL (v3, timing
// restructure of v2: same issues in the same order, one more cycle of latency). hardware/verilog is unchanged.
//
// One scanner serves both dataflows. A pass is a run of consecutive candidate addresses:
//   WS window (mode = 0): kernel offset kij -> (dy, dx). The pass covers the padded map from (py_lo, px_lo) to
//       (py_hi, px_hi); columns outside [px_lo, px_hi] are padding (W5 pad skip: never issued, no guard bits
//       read). Output index o = (py-dy-1)*hh + (px-dx-1).
//   OS step skip (mode = 1): n steps, x address xa + t, w address wa + t.
// skip = 1 adds the data-dependent part: a candidate whose guard flag is set (xmem word all zero; in OS also
// the wmem word) is not issued (W6 zero skip / O2 step skip).
//
// Stage 1 (the only loop): dead bits of the next W candidates from zg_fbuf (guard flag OR padding, computed
// when the group was fetched), priority encoder, read pointer += advance. Up to W dead candidates are passed
// over per cycle; at most one issue per cycle. Bubbles: W dead in a row, or the buffer ran dry.
// Stage 2: address and output index of the issue. Each crossing into the next padded row adds pp to the address
// but only hh to o, so o = o0 + (a - a0) - 2 * (row starts in [a0, a]), counted from zg_fbuf's row-start bits.
// Outputs are registered, 2 cycles after the scan decision. fin is high with the last issue, or alone.
// hold pauses scanning (xmem port busy) while the buffers keep filling.
`timescale 1ns/1ps
module zg_addr_gen #(parameter W = 8, parameter LW = 3, parameter CAP = 32, parameter LC = 5, parameter GB = 8)
  (input clk, input reset,
   input             start,        // one-cycle pulse, parameters valid in this cycle
   input             mode,         // 0 = WS window, 1 = OS steps
   input             skip,         // use guard flags
   input             hold,         // do not scan this cycle
   input      [5:0]  hh,           // WS: output map side (padded side pp = hh + 2), hh >= 2
   input      [3:0]  kij,          // WS: kernel offset 0..8
   input      [10:0] base,         // WS: xmem base of the padded map;  OS: xa
   input      [10:0] wbase,        // OS: wa
   input      [10:0] nsteps,       // OS: n
   output reg        v,
   output reg [10:0] xaddr,
   output reg [10:0] waddr,
   output reg [10:0] oidx,
   output reg        fin,
   output            busy,
   output            fx_req, output [GB-1:0] fx_g, input [W-1:0] fx_d,
   output            fw_req, output [GB-1:0] fw_g, input [W-1:0] fw_d);

  // ---------------- start-time decode ----------------
  wire [1:0]  ky = (kij >= 6) ? 2'd2 : (kij >= 3) ? 2'd1 : 2'd0;     // dy + 1
  wire [1:0]  kx = kij - 3*ky;                                       // dx + 1
  wire [5:0]  pp = hh + 6'd2;
  wire [5:0]  px_lo = (kx == 2) ? 6'd2 : 6'd1;
  wire [5:0]  px_hi = (kx == 0) ? hh - 6'd1 : hh;
  wire [10:0] row0  = (ky == 2) ? {pp, 1'b0} : {5'b0, pp};           // py_lo * pp
  wire [10:0] p0_ws = base + row0 + px_lo;
  wire [11:0] hpp     = hh * hh + {hh, 1'b0};                        // hh * pp
  wire [11:0] rowsp   = hpp - ((ky == 1) ? {6'b0, pp} : {5'b0, pp, 1'b0});   // (rows - 1) * pp
  wire [11:0] span_ws = rowsp + (px_hi - px_lo) + 1'b1;
  wire [10:0] o0_ws   = ((ky == 0) ? {5'b0, hh} : 11'd0) + px_lo - kx;  // o of the first candidate
  wire [10:0] p0   = mode ? base : p0_ws;
  wire [11:0] span = mode ? {1'b0, nsteps} : span_ws;

  reg        run, run2, os_m, skip_q;
  reg [11:0] span_q;
  reg [10:0] xa_q, wa_q, o0_q;
  wire       go = run && !hold;

  // ---------------- buffers ----------------
  wire [W-1:0] dx, dw, mx, mw;
  wire [W:0]   vx, vw;
  wire         bx_req, bw_req;
  reg  [LW:0]  adv;
  zg_fbuf #(.W(W), .LW(LW), .CAP(CAP), .LC(LC), .GB(GB)) bx (
    .clk(clk), .reset(reset), .init(start), .a0(p0), .span(span), .active(run), .sk(skip_q), .pad_en(!os_m),
    .pp(pp), .lo(px_lo), .hi(px_hi), .px0(px_lo), .adv(adv),
    .dead(dx), .mk(mx), .vld(vx), .req(bx_req), .g(fx_g), .fd(fx_d));
  zg_fbuf #(.W(W), .LW(LW), .CAP(CAP), .LC(LC), .GB(GB)) bw (
    .clk(clk), .reset(reset), .init(start), .a0(wbase), .span(span), .active(run & os_m & skip_q), .sk(1'b1),
    .pad_en(1'b0), .pp(6'd4), .lo(6'd0), .hi(6'd0), .px0(6'd0), .adv(os_m ? adv : {(LW+1){1'b0}}),
    .dead(dw), .mk(mw), .vld(vw), .req(bw_req), .g(fw_g), .fd(fw_d));
  assign fx_req = bx_req & skip_q;          // pad skip alone never reads the guard file
  assign fw_req = bw_req;

  // ---------------- stage 1: scan ----------------
  wire         osk   = os_m & skip_q;
  wire [W-1:0] valid = osk ? (vx[W-1:0] & vw[W-1:0]) : vx[W-1:0];
  wire [W-1:0] live  = valid & ~(dx | (osk ? dw : {W{1'b0}}));
  reg          hit;
  reg  [LW:0]  i0, nv;
  integer      i;
  always @* begin
    hit = |live;
    i0 = 0;
    for (i = W - 1; i >= 0; i = i - 1) if (live[i]) i0 = i;
    nv = W;                                          // leading valid bits (no hit: all of them are dead)
    for (i = W - 1; i >= 0; i = i - 1) if (!valid[i]) nv = i;
    adv = !go ? 0 : hit ? i0 + 1'b1 : nv;
  end

  reg          s_go, s_hit;
  reg  [LW:0]  s_i0, s_adv;
  reg  [W-1:0] s_mk;
  always @ (posedge clk) begin
    s_go <= go && !reset && !start;  s_hit <= hit;  s_i0 <= i0;  s_adv <= adv;  s_mk <= mx;
  end

  // ---------------- stage 2: address and output index ----------------
  reg  [11:0] rel;          // window start - a0 (candidates consumed)
  reg  [5:0]  rows;         // row starts in [a0, a0 + rel)
  function [LW:0] popc (input [W-1:0] m, input [LW:0] n);   // row starts at window offsets 0..n-1
    integer q;
    begin
      popc = 0;
      for (q = 0; q < W; q = q + 1) if (q < n && m[q]) popc = popc + 1'b1;
    end
  endfunction
  wire [11:0] rel_n  = rel + s_adv;
  wire [5:0]  rows_h = rows + popc(s_mk, s_i0 + 1'b1);
  wire [10:0] a_off  = rel[10:0] + s_i0;

  assign busy = run;

  always @ (posedge clk) begin
    v <= 0;  fin <= 0;
    if (reset) begin
      run <= 0;  run2 <= 0;
    end
    else if (start) begin
      run <= 1;  run2 <= 1;  os_m <= mode;  skip_q <= skip;  span_q <= span;
      xa_q <= p0;  wa_q <= wbase;  o0_q <= mode ? 11'd0 : o0_ws;  rel <= 0;  rows <= 0;
      if (span == 0) begin run <= 0; run2 <= 0; fin <= 1; end
    end
    else if (run2 && s_go) begin
      v     <= s_hit;
      xaddr <= xa_q + a_off;
      waddr <= wa_q + a_off;
      oidx  <= o0_q + a_off - {rows_h, 1'b0};
      rel   <= rel_n;
      rows  <= rows + popc(s_mk, s_adv);
      if (rel_n >= span_q) begin run <= 0; run2 <= 0; fin <= 1; end
    end
  end
endmodule

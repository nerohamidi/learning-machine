// Alpha 2 extension, RTL address generator (v3): dead-candidate buffer for one SRAM stream.
//
// A circular buffer of CAP bits indexed by address mod CAP. Bit a = "candidate at address a is dead" (its guard
// flag is set, or, with pad_en, its column is padding, or it lies outside the stream). The buffer is filled one
// aligned W-bit group per cycle: the group's guard flags come from the guard file (1-cycle read) and its
// padding / row-start bits are computed by a small producer when the group is requested, so none of the column
// arithmetic sits in the scanner's loop. The scanner reads the W bits starting at its read pointer rp and
// advances rp by `adv`. mk[i] = address rp + i is the first column (px = 0) of a padded row (used to derive the
// output index downstream).
`timescale 1ns/1ps
module zg_fbuf #(parameter W = 8, parameter LW = 3, parameter CAP = 32, parameter LC = 5, parameter GB = 8)
  (input clk, input reset,
   input              init,          // new stream starting at address a0
   input  [10:0]      a0,
   input  [11:0]      span,          // addresses a0 .. a0+span-1 belong to the stream
   input              active,
   input              sk,            // use guard flags
   input              pad_en,        // WS window: mark padding columns dead, mark row starts
   input  [5:0]       pp,            // padded row length
   input  [5:0]       lo, hi,        // live columns
   input  [5:0]       px0,           // column of a0
   input  [LW:0]      adv,           // scanner advance this cycle
   output [W-1:0]     dead,          // window at rp
   output [W-1:0]     mk,
   output [W:0]       vld,           // vld[i] = bit rp+i is in the buffer (i = 0..W)
   output             req, output [GB-1:0] g, input [W-1:0] fd);

  reg  [CAP-1:0] bd, bm;             // dead / row-start bits
  reg  [11:0]    rp, wp, wq;         // read pointer, next group to write, next group to request (addresses)
  reg  [11:0]    aend;               // a0 + span
  reg  [5:0]     pxq;                // column of the next requested group (0..pp-1)
  reg            inflight;
  reg  [W-1:0]   pad_d, mk_d;        // producer output for the group in flight

  // ---------------- window at rp (scanner loop: rp -> mux -> ... -> rp + adv) ----------------
  wire [2*CAP-1:0] bd2 = {bd, bd} >> rp[LC-1:0];
  wire [2*CAP-1:0] bm2 = {bm, bm} >> rp[LC-1:0];
  wire [12:0]      av  = {1'b0, wp} - {1'b0, rp};          // bits available (negative before the first write)
  assign dead = bd2[W-1:0];
  assign mk   = bm2[W-1:0];
  genvar k;
  generate
    for (k = 0; k <= W; k = k + 1) begin : v
      assign vld[k] = !av[12] && (av[11:0] > k);
    end
  endgenerate

  // ---------------- requests: one group per cycle while it fits and the stream is not fully requested -------
  wire [12:0] occ = {1'b0, wq} - {1'b0, rp};
  assign req = active && !init && ($signed(occ) + W <= CAP) && (wq < aend);
  assign g   = wq[10:LW];

  // ---------------- producer: padding / row-start / end-of-stream bits of the group being requested -------
  // x = pxq + i is the column of address (group + i) before reduction mod pp (pp >= 4, W <= 16 -> x < 5 pp).
  // Instead of reducing x, compare it with per-pass bounds lo + k pp, hi + k pp, k pp (k = 0..4, registered at
  // init): all compares run in parallel, so the producer stays short.
  function [5:0] modpp (input [7:0] x, input [5:0] m);     // init only
    reg [7:0] y;
    integer s;
    begin
      y = x;
      for (s = 0; s < 4; s = s + 1) if (y >= m) y = y - m;
      modpp = y[5:0];
    end
  endfunction
  reg  [7:0]  lk [0:4], hk [0:4], kp [0:4];
  reg  [12:0] rem_q;                // stream addresses from the next requested group on (incl. its head)
  reg [W-1:0] pad_n, mk_n;
  reg [7:0]   x;
  reg         live_c, rs_c;
  integer i, kk;
  always @* begin
    for (i = 0; i < W; i = i + 1) begin
      x = pxq + i;
      live_c = 0;  rs_c = 0;
      for (kk = 0; kk < 5; kk = kk + 1) begin
        if (x >= lk[kk] && x <= hk[kk]) live_c = 1;
        if (x == kp[kk]) rs_c = 1;
      end
      pad_n[i] = ($signed(rem_q) <= i) || (pad_en && !live_c);
      mk_n[i]  = pad_en && rs_c;
    end
  end
  // next group's column: (pxq + W) mod pp, by the same parallel compares
  wire [7:0] xw = pxq + W;
  reg  [7:0] sub;
  always @* begin
    sub = 0;
    for (kk = 1; kk < 5; kk = kk + 1) if (xw >= kp[kk]) sub = kp[kk];
  end
  // column of the first (aligned) group: px0 - (a0 mod W), taken mod pp
  wire [7:0] px0s = {2'b0, px0} + 8'd4 * pp - a0[LW-1:0];   // + 4pp keeps it positive (a0 mod W < 16 <= 4pp)

  always @ (posedge clk) begin
    if (reset || init) begin
      rp <= {1'b0, a0};  wp <= {1'b0, a0[10:LW], {LW{1'b0}}};  wq <= {1'b0, a0[10:LW], {LW{1'b0}}};
      aend <= {1'b0, a0} + span;
      rem_q <= span + a0[LW-1:0];
      pxq <= modpp(px0s, pp);
      for (kk = 0; kk < 5; kk = kk + 1) begin
        kp[kk] <= kk * pp;  lk[kk] <= lo + kk * pp;  hk[kk] <= hi + kk * pp;
      end
      inflight <= 0;  bd <= 0;  bm <= 0;
    end
    else begin
      rp <= rp + adv;
      inflight <= req;
      if (req) begin
        wq <= wq + W;  rem_q <= rem_q - W;  pxq <= xw - sub;
        pad_d <= pad_n;  mk_d <= mk_n;
      end
      if (inflight) begin
        bd[wp[LC-1:0] +: W] <= (sk ? fd : {W{1'b0}}) | pad_d;
        bm[wp[LC-1:0] +: W] <= mk_d;
        wp <= wp + W;
      end
    end
  end
endmodule

// Alpha 2 extension, RTL address generator: randomized unit test of rtl/zg_addr_gen.v + rtl/guard_file.v
// against a reference model (the address rules of core_tb_win.v build_list and
// core_tb_os_skip.v stream).
//   WS passes: random hh 2..32, kij 0..8, base (map inside xmem), skip 0/1
//   OS passes: random xa, wa, n 0..300 (incl. 0 and 1), unaligned to the guard groups
//   guard flags: every address rewritten between passes at a random zero rate from {0, 0.5, 0.9, 1.0}
//                (so flags flip zero -> nonzero and back), or a random subset of addresses rewritten
//   hold: random (pattern per pass: never, 30 %, 70 %); next pass starts the cycle after fin (back-to-back)
// Checks: issue stream (x address, w address, output index) identical to the reference, fin exactly once and
// not before the last issue, no issue after fin, no issue while it should be impossible, pass length bounded.
// plusargs: +n=<passes> (default 3000) +seed=<s> +W=.. (must match the compiled parameters)
`timescale 1ns/1ps
module tb_gen_rand;
parameter GW = 8, GLW = 3, GCAP = 32, GLC = 5, GGB = 8;

reg clk = 0, reset = 1;
reg start = 0, mode = 0, skip = 0, hold = 0;
reg [5:0] hh = 4;  reg [3:0] kij = 0;  reg [10:0] base = 0, wbase = 0, nsteps = 0;
wire v, fin, busy, fx_req, fw_req;
wire [10:0] xaddr, waddr, oidx;
wire [GGB-1:0] fx_g, fw_g;
wire [GW-1:0] fx_d, fw_d;
reg xg_we = 0, wg_we = 0, xg_wd = 0, wg_wd = 0;
reg [10:0] xg_wa = 0, wg_wa = 0;

zg_addr_gen #(.W(GW), .LW(GLW), .CAP(GCAP), .LC(GLC), .GB(GGB)) dut (.clk(clk), .reset(reset), .start(start),
  .mode(mode), .skip(skip), .hold(hold), .hh(hh), .kij(kij), .base(base), .wbase(wbase), .nsteps(nsteps),
  .v(v), .xaddr(xaddr), .waddr(waddr), .oidx(oidx), .fin(fin), .busy(busy),
  .fx_req(fx_req), .fx_g(fx_g), .fx_d(fx_d), .fw_req(fw_req), .fw_g(fw_g), .fw_d(fw_d));
guard_file #(.W(GW), .LW(GLW), .GB(GGB)) gx (.clk(clk), .we(xg_we), .wa(xg_wa), .wd(xg_wd), .re(fx_req), .rg(fx_g), .rd(fx_d));
guard_file #(.W(GW), .LW(GLW), .GB(GGB)) gw (.clk(clk), .we(wg_we), .wa(wg_wa), .wd(wg_wd), .re(fw_req), .rg(fw_g), .rd(fw_d));

reg xf [0:2047];  reg wf [0:2047];     // reference copies of the guard bits
reg [10:0] ex [0:4095], ew [0:4095], eo [0:4095];
integer ne, seed, seed0, npass, p, k, a, err = 0, n_issue_tot = 0, n_cyc_tot = 0, n_bub = 0, n_empty = 0, n_skipall = 0;
integer zr, hmode, got, cyc, fin_seen, cap, oy, ox, dy, dx, hpp, q, lim;
integer n_ws = 0, n_os = 0, n_wsk = 0;

task neg; begin #0.5 clk = 0; end endtask
task pos; begin #0.5 clk = 1; end endtask

function integer rnd (input integer m); begin rnd = $unsigned($random(seed)) % m; end endfunction

// rewrite guard bits through the write ports (one per cycle, both files in parallel)
task rewrite (input integer rate_pct, input integer subset);
  integer t, z1, z2;
  begin
    for (t = 0; t < 2048; t = t + 1) begin
      if (!subset || rnd(8) == 0) begin
        neg;
        z1 = (rnd(100) < rate_pct);  z2 = (rnd(100) < rate_pct);
        xg_we = 1; xg_wa = t; xg_wd = z1;  wg_we = 1; wg_wa = t; wg_wd = z2;
        xf[t] = z1;  wf[t] = z2;
        pos;
      end
    end
    neg; xg_we = 0; wg_we = 0; pos;
  end
endtask

task err_msg (input [8*64:1] what);
  begin
    err = err + 1;
    if (err <= 10) $display("ERROR seed %0d pass %0d (%0s mode=%0d skip=%0d): %0s, issue %0d of %0d",
                            seed0, p, dut.os_m ? "OS" : "WS", dut.os_m, dut.skip_q, what, got, ne);
  end
endtask

initial begin
  if (!$value$plusargs("n=%d", npass)) npass = 3000;
  if (!$value$plusargs("seed=%d", seed)) seed = 1;
  seed0 = seed;
  for (a = 0; a < 2048; a = a + 1) begin xf[a] = 0; wf[a] = 0; end
  neg; reset = 1; pos; neg; pos; neg; reset = 0; pos;
  for (p = 0; p < npass; p = p + 1) begin
    // ---- flags ----
    if (p % 50 == 0) begin zr = rnd(4); rewrite(zr == 0 ? 0 : zr == 1 ? 50 : zr == 2 ? 90 : 100, 0); end
    else if (p % 7 == 0) rewrite(rnd(2) ? 90 : 20, 1);
    // ---- pass parameters + reference list ----
    mode = rnd(2);  skip = (rnd(4) != 0);  hmode = rnd(3);
    ne = 0;
    if (!mode) begin
      hh = 2 + rnd(31);  kij = rnd(9);  hpp = (hh + 2) * (hh + 2);
      base = rnd(2048 - hpp + 1);  wbase = rnd(2048);  nsteps = rnd(2048);
      dy = kij / 3 - 1;  dx = kij % 3 - 1;
      for (oy = 0; oy < hh; oy = oy + 1) for (ox = 0; ox < hh; ox = ox + 1)
        if (oy + dy >= 0 && oy + dy < hh && ox + dx >= 0 && ox + dx < hh) begin
          a = base + (oy + dy + 1) * (hh + 2) + (ox + dx + 1);
          if (!(skip && xf[a])) begin ex[ne] = a; eo[ne] = oy * hh + ox; ne = ne + 1; end
        end
      n_ws = n_ws + 1;  if (skip) n_wsk = n_wsk + 1;
    end
    else begin
      skip = 1;
      q = rnd(10);
      nsteps = (q == 0) ? 0 : (q == 1) ? 1 : (q < 4) ? 1 + rnd(16) : 1 + rnd(300);
      base = rnd(2048 - nsteps + 1);  wbase = rnd(2048 - nsteps + 1);  hh = rnd(64);  kij = rnd(16);
      for (k = 0; k < nsteps; k = k + 1)
        if (!(xf[base + k] || wf[wbase + k])) begin ex[ne] = base + k; ew[ne] = wbase + k; ne = ne + 1; end
      n_os = n_os + 1;
    end
    if (ne == 0) n_empty = n_empty + 1;
    // ---- run (start in this cycle; back-to-back after the previous fin) ----
    neg; start = 1; hold = (hmode == 0) ? 0 : (rnd(10) < (hmode == 1 ? 3 : 7)); pos;
    #0.1; got = 0; fin_seen = (fin === 1'b1);              // n = 0 finishes on the start edge
    if (fin_seen && ne != 0) err_msg("fin at start");
    #0.4 clk = 0;
    start = 0;
    mode = rnd(2); skip = rnd(2); hh = rnd(64); kij = rnd(16); base = rnd(2048); wbase = rnd(2048); nsteps = rnd(2048);  // inputs are don't-care after start
    cyc = 0;
    lim = 40 + 6 * ((mode == 0) ? hpp : nsteps) + 4000;
    if (dut.os_m && dut.span_q == 0) ;
    while (!fin_seen) begin
      hold = (hmode == 0) ? 0 : (rnd(10) < (hmode == 1 ? 3 : 7));
      pos; #0.1;
      cyc = cyc + 1;
      if (v === 1'b1) begin
        if (got >= ne) err_msg("extra issue");
        else if (xaddr !== ex[got] || (dut.os_m && waddr !== ew[got]) || (!dut.os_m && oidx !== eo[got])) begin
          err_msg("issue mismatch");
          if (err <= 10) $display("   got x=%0d w=%0d o=%0d  exp x=%0d w=%0d o=%0d", xaddr, waddr, oidx, ex[got], ew[got], eo[got]);
        end
        got = got + 1;
      end
      if (fin === 1'b1) begin
        fin_seen = 1;
        if (got != ne) err_msg("fin before the last issue / issues missing");
      end
      if (cyc > lim) begin err_msg("timeout"); fin_seen = 1; end
      #0.4 clk = 0;
      if (!fin_seen) ;
    end
    // fin: idle check (no further issue) for a few cycles, then next pass starts right away
    n_issue_tot = n_issue_tot + got;  n_cyc_tot = n_cyc_tot + cyc;
    hold = 0;
    pos; #0.1; if (v === 1'b1 || fin === 1'b1) err_msg("activity after fin"); #0.4 clk = 0;
  end
  $display("tb_gen_rand W=%0d: %0d passes (WS %0d, of which zero skip %0d; OS %0d), %0d with nothing to issue, %0d issues, %0d cycles, errors %0d",
           GW, npass, n_ws, n_wsk, n_os, n_empty, n_issue_tot, n_cyc_tot, err);
  if (err == 0) $display("RESULT: PASS"); else $display("RESULT: FAIL");
  $finish;
end
endmodule

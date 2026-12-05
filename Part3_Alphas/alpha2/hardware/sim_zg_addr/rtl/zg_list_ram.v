// Alpha 2 extension: the prescan issue list (WS). The generator scans pass k+1 while pass k runs and writes its
// issues {xmem address, output index} here; double-buffered, 2 x 64 entries x 22 bits (one M9K). Writes come from
// the generator's v/xaddr/oidx; the pass reads its own buffer by index (1-cycle synchronous read).
`timescale 1ns/1ps
module zg_list_ram (input clk,
  input        wbuf,  input start,  input v,  input [10:0] xaddr,  input [10:0] oidx,
  input        rbuf,  input [5:0] ridx,  output reg [21:0] rdata,  output reg [6:0] wcnt);
  reg [21:0] mem [0:127];
  always @ (posedge clk) begin
    if (start) wcnt <= 0;
    else if (v && wcnt < 64) begin mem[{wbuf, wcnt[5:0]}] <= {xaddr, oidx}; wcnt <= wcnt + 1'b1; end
    rdata <= mem[{rbuf, ridx}];
  end
endmodule

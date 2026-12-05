// Alpha 2 extension: guard-bit file (2048 x 1 flag per SRAM word) with the read port the address generator
// needs: one aligned W-bit group per cycle (synchronous read, 1-cycle latency), 1-bit write.
// Banked by address mod W (bank b holds words b, b+W, ...), so each bank is a 2048/W x 1 memory.
// This is the same flag content core.v keeps in its xz / wz registers (set on every SRAM write, 1 = all-zero
// word); only the read organisation differs (a group instead of a single bit).
`timescale 1ns/1ps
module guard_file #(parameter W = 8, parameter LW = 3, parameter GB = 8)
  (input clk,
   input           we,  input [10:0] wa,  input wd,
   input           re,  input [GB-1:0] rg,
   output reg [W-1:0] rd);
  genvar b;
  generate
    for (b = 0; b < W; b = b + 1) begin : bank
      reg mem [0:(1<<GB)-1];
      integer k;
      initial for (k = 0; k < (1<<GB); k = k + 1) mem[k] = 1'b0;
      always @ (posedge clk) begin
        if (we && wa[LW-1:0] == b) mem[wa[10:LW]] <= wd;
        if (re) rd[b] <= mem[rg];
      end
    end
  endgenerate
endmodule

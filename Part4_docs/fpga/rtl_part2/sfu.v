// Special function unit: one accumulator + one adder + ReLU per array column.
//
// Part 1 (unchanged when the Part 2 controls are 0):
//   acc  = 1 : acc_q <= acc_q + in  (in = psum read from the psum SRAM, one 16-bit word per column)
//   relu = 1 : out = max(acc_q, 0), otherwise out = acc_q
//   reset    : acc_q <= 0 (the controller resets the SFU before each output pixel)
//
// Part 2 (differential video frames):
//   out = relu( A + B )
//     A = src_ofifo ? (shift4 ? ofifo_in << 4 : ofifo_in) : acc_q
//     B = add_q     ? in (pmem read port)                : 0
//   * stream accumulation (src_ofifo=1, add_q=1): psum[o] <= psum[o] + raw psum straight from the OFIFO,
//     written back through pmem's write port while pmem's read port fetches the next psum[o]
//     (shift4=1 for the X0 high-nibble pass: Y0 = 16*(W*X0_hi) + W*X0_lo; add_q=0 on the first write)
//   * reconstruction (src_ofifo=0, add_q=1): acc_ld loads acc_q <= Y0[o], then out = Y0[o] + D_i[o] = Y_i[o]
//   acc_ld = 1 : acc_q <= in
module sfu (clk, reset, acc, relu, in, out, ofifo_in, src_ofifo, shift4, add_q, acc_ld);

  parameter psum_bw = 16;
  parameter col = 8;

  input  clk, reset, acc, relu;
  input  src_ofifo, shift4, add_q, acc_ld;
  input  [psum_bw*col-1:0] in;
  input  [psum_bw*col-1:0] ofifo_in;
  output [psum_bw*col-1:0] out;

  genvar i;
  generate
  for (i=0; i<col; i=i+1) begin : col_num
    reg  signed [psum_bw-1:0] acc_q;
    wire signed [psum_bw-1:0] in_i    = in[psum_bw*(i+1)-1:psum_bw*i];
    wire signed [psum_bw-1:0] ofifo_i = ofifo_in[psum_bw*(i+1)-1:psum_bw*i];
    wire signed [psum_bw-1:0] op_a    = src_ofifo ? (shift4 ? (ofifo_i <<< 4) : ofifo_i) : acc_q;
    wire signed [psum_bw-1:0] op_b    = add_q ? in_i : {psum_bw{1'b0}};
    wire signed [psum_bw-1:0] sum     = op_a + op_b;

    always @ (posedge clk) begin
      if (reset)
        acc_q <= {psum_bw{1'b0}};
      else if (acc_ld)
        acc_q <= in_i;
      else if (acc)
        acc_q <= acc_q + in_i;
    end

    assign out[psum_bw*(i+1)-1:psum_bw*i] = (relu && sum[psum_bw-1]) ? {psum_bw{1'b0}} : sum;
  end
  endgenerate

endmodule

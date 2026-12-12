// Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department
// Please do not spread this code without permission 
module mac (out, a, b, c, sgn);

parameter bw = 4;
parameter psum_bw = 16;

output signed [psum_bw-1:0] out;
input signed  [bw-1:0] a;  // activation
input signed  [bw-1:0] b;  // weight
input signed  [psum_bw-1:0] c;
input sgn;  // Part 2: 1 = activation a is signed (X0 high nibble, dX), 0 = unsigned (Part 1, X0 low nibble)


wire signed [2*bw:0] product;
wire signed [psum_bw-1:0] psum;
wire signed [bw:0]   a_pad;

assign a_pad = {sgn & a[bw-1], a}; // sign- or zero-extend the activation
assign product = a_pad * b;

assign psum = product + c;
assign out = psum;

endmodule

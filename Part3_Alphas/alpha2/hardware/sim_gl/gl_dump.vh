// included at the end of each gate-level testbench copy (make_gl_tbs.sh)
reg [8*256:1] gl_vcd;
initial begin
  if ($value$plusargs("glvcd=%s", gl_vcd)) begin
    $dumpfile(gl_vcd);
    $dumpvars(0, core_instance.corelet_instance.corelet_instance);   // the netlist inside the bus wrapper
  end
end
initial $timeformat(-12, 0, " ps", 1);   // %t in ps
always @ (posedge mon_en) $display("GL_WINDOW start %0t", $realtime);
always @ (negedge mon_en) $display("GL_WINDOW end %0t", $realtime);
// Real SRAM cells hold defined (if arbitrary) bits. The RTL tolerates X in never-written pmem rows because its
// muxes pick a known input, but the post-fit LUT models propagate an X on any input; so start every SRAM at 0.
integer gl_i;
initial begin
  for (gl_i = 0; gl_i < 2048; gl_i = gl_i + 1) begin
    core_instance.xmem_instance.memory[gl_i] = 0;
    core_instance.wmem_instance.memory[gl_i] = 0;
    core_instance.pmem_instance.memory[gl_i] = 0;
  end
  core_instance.xmem_instance.add_q = 0;
  core_instance.wmem_instance.add_q = 0;
  core_instance.pmem_instance.add_q = 0;
end

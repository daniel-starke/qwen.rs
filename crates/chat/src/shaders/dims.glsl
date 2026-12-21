// The model's sizes, which `layers.rs` sets (its `SIZES`); the numbers here are
// Qwen4-35B-A3B's. The kernels' comments name its sizes too.
// hidden size in vec4 and in values
layout(constant_id = 16) const uint W4 = 512;
layout(constant_id = 17) const uint W = 2048;
// inner width of a hyper-connection
layout(constant_id = 18) const uint RANK = 256;
// the delta-net's value heads, the attention's query heads
layout(constant_id = 19) const uint HV = 32;
layout(constant_id = 20) const uint HQ = 16;
// routed experts, those of a position, their width
layout(constant_id = 21) const uint NE = 256;
layout(constant_id = 22) const uint TOPK = 8;
layout(constant_id = 23) const uint FE = 512;

// vec4 of the delta-net's projection: 16 query, 16 key and the value heads
const uint QKV4 = (32u + HV) * 32u;
// query heads of a key / value head
const uint HG = HQ / 2u;

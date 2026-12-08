// fw_attn_pv8: the 8-bit attention oracle (h3_core::vsa::
// attention_pv8_reference) as a plain two-pass kernel: one thread per
// (query row, head). Port of h3-wgpu/src/shaders/attn_pv8.wgsl. q8 / k8 are
// the INT8-rounded copies (attn_qk8 modes 1 / 2), v8 the unitless E4M3 codes
// of V - mean (modes 3 / 4) with mean [kvh][d] and vscale [kvh]. Scores in
// log2 units, the row maximum rounded up to an integer, p = exp2(s - ceil(m)
// + 6) rounded to E4M3 for the product and exact for the denominator,
// o = sum p8*v8 * vscale / sum p + mean.
// Params: heads, kvh, sq, sk, d, causal, scale bits.
kernel void fw_attn_pv8(
    constant uint *p [[buffer(0)]],
    device float *q8 [[buffer(1)]],
    device float *k8 [[buffer(2)]],
    device float *v8 [[buffer(3)]],
    device float *vmean [[buffer(4)]],
    device float *vscale [[buffer(5)]],
    device float *out [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint h = gid.y;
    if (i >= p[2]) { return; }
    uint kh = h / (p[0] / p[1]);
    uint limit = p[3];
    if (p[5] != 0u) { limit = min(p[3], i + 1u + p[3] - p[2]); }
    float sl2 = ubits(p[6]) * 1.4426950408889634f;
    uint qb = (h * p[2] + i) * p[4];
    float m = -1e30f;
    for (uint j = 0u; j < limit; j++) {
        float s = 0.0f;
        uint kb = (kh * p[3] + j) * p[4];
        for (uint c = 0u; c < p[4]; c++) { s = s + q8[qb + c] * k8[kb + c]; }
        m = fmax(m, s * sl2);
    }
    float mi = ceil(m);
    float acc[128];
    for (uint c = 0u; c < p[4]; c++) { acc[c] = 0.0f; }
    float l = 0.0f;
    for (uint j = 0u; j < limit; j++) {
        float s = 0.0f;
        uint kb = (kh * p[3] + j) * p[4];
        for (uint c = 0u; c < p[4]; c++) { s = s + q8[qb + c] * k8[kb + c]; }
        float pr = exp2(s * sl2 - mi + 6.0f);
        l = l + pr;
        float p8 = e4m3_decode(e4m3_sat(pr));
        for (uint c = 0u; c < p[4]; c++) { acc[c] = acc[c] + p8 * v8[kb + c]; }
    }
    float inv = 0.0f;
    if (l > 0.0f) { inv = vscale[kh] / l; }
    uint ob = (i * p[0] + h) * p[4];
    for (uint c = 0u; c < p[4]; c++) { out[ob + c] = acc[c] * inv + vmean[kh * p[4] + c]; }
}

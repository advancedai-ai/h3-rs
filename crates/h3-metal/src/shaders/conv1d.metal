// fw_conv1d: port of h3-wgpu/src/shaders/conv1d.wgsl. The Rust side defines
// LOAD_W(i) per weight storage and stamps one function per storage;
// conv weights are never quantized in practice (the host asserts), so
// the f16 / f32 stamps are the live ones.
// fw_conv1d: 1-D convolution over one [cin, len] signal, one thread per
// output sample, groups / stride / dilation / zero padding (left, right).
// Weight [cout, (cin/groups)*k]. ep: 0 none, 1 relu, 2 add+relu, 3 add.
// Params: cin, cout, groups, len, k, stride, dilation, pl, ol, has_bias, ep, n.
kernel void fw_conv1d(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device uint *w [[buffer(2)]],
    device float *bias [[buffer(3)]],
    device float *res [[buffer(4)]],
    device float *out [[buffer(5)]],
    device float *wscale [[buffer(6)]],
    device float2 *wsz [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint i = (tg.y * grid.x + tg.x) * 256u + tid.x;
    if (i >= p[11]) { return; }
    uint co = i / p[8];
    uint t = i % p[8];
    uint cg = p[0] / p[2];
    uint og = p[1] / p[2];
    uint g = co / og;
    float acc = 0.0f;
    if (p[9] != 0u) { acc = bias[co]; }
    for (uint kk = 0u; kk < p[4]; kk++) {
        int ti = int(t * p[5] + kk * p[6]) - int(p[7]);
        if (ti < 0 || ti >= int(p[3])) { continue; }
        for (uint cl = 0u; cl < cg; cl++) {
            acc = fma(LOAD_W((co * cg + cl) * p[4] + kk), x[(g * cg + cl) * p[3] + uint(ti)], acc);
        }
    }
    if (p[10] == 1u) { acc = fmax(acc, 0.0f); }
    if (p[10] == 2u) { acc = fmax(acc + res[i], 0.0f); }
    if (p[10] == 3u) { acc = acc + res[i]; }
    out[i] = acc;
}

// fw_conv_transpose1d: port of h3-wgpu/src/shaders/convt1d.wgsl. The Rust side defines
// LOAD_W(i) per weight storage and stamps one function per storage;
// conv weights are never quantized in practice (the host asserts), so
// the f16 / f32 stamps are the live ones.
// fw_conv_transpose1d: PyTorch ConvTranspose1d, one thread per output sample.
// out[co, t] = bias[co] + sum_ci sum_k x[ci, i]*w[ci, co', k] with
// t = i*stride - pad + k. Weight [cin, (cout/groups)*k].
// Params: cin, cout, groups, len, k, stride, pad, ol, has_bias, n.
kernel void fw_conv_transpose1d(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device uint *w [[buffer(2)]],
    device float *bias [[buffer(3)]],
    device float *out [[buffer(4)]],
    device float *wscale [[buffer(5)]],
    device float2 *wsz [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint i = (tg.y * grid.x + tg.x) * 256u + tid.x;
    if (i >= p[9]) { return; }
    uint co = i / p[7];
    uint t = i % p[7];
    uint cg = p[0] / p[2];
    uint og = p[1] / p[2];
    uint g = co / og;
    uint col = co % og;
    float acc = 0.0f;
    if (p[8] != 0u) { acc = bias[co]; }
    for (uint kk = 0u; kk < p[4]; kk++) {
        int num = int(t + p[6]) - int(kk);
        if (num < 0 || (uint(num) % p[5]) != 0u) { continue; }
        uint src = uint(num) / p[5];
        if (src >= p[3]) { continue; }
        for (uint cl = 0u; cl < cg; cl++) {
            uint ci = g * cg + cl;
            acc = fma(LOAD_W((ci * og + col) * p[4] + kk), x[ci * p[3] + src], acc);
        }
    }
    out[i] = acc;
}

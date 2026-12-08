// fw_conv3d_direct: port of h3-wgpu/src/shaders/conv3d_direct.wgsl. The Rust side defines
// LOAD_W(i) per weight storage and stamps one function per storage;
// conv weights are never quantized in practice (the host asserts), so
// the f16 / f32 stamps are the live ones.
// fw_conv3d_direct: grouped 3-D convolution, one thread per output voxel.
// Same padding and epilogue contract as fw_conv3d.
// Params: cin, cout, t, h, w, kt, kh, kw, st, sh, sw, pt0, ph0, pw0,
// reflect, has_bias, ep, ot, oh, ow, groups, n.
kernel void fw_conv3d_direct(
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
    if (i >= p[21]) { return; }
    uint plane = p[17] * p[18] * p[19];
    uint co = i / plane;
    uint m = i % plane;
    uint to = m / (p[18] * p[19]);
    uint yo = (m / p[19]) % p[18];
    uint xo = m % p[19];
    uint cg = p[0] / p[20];
    uint og = p[1] / p[20];
    uint g = co / og;
    uint klen = cg * p[5] * p[6] * p[7];
    float acc = 0.0f;
    if (p[15] != 0u) { acc = bias[co]; }
    for (uint cl = 0u; cl < cg; cl++) {
        uint ci = g * cg + cl;
        for (uint dt = 0u; dt < p[5]; dt++) {
            int ti = int(to * p[8] + dt) - int(p[11]);
            if (ti < 0 || ti >= int(p[2])) { continue; }
            for (uint dy = 0u; dy < p[6]; dy++) {
                int yi = int(yo * p[9] + dy) - int(p[12]);
                int qy = yi;
                bool yok = true;
                if (p[14] == 0u) {
                    if (qy < 0 || qy >= int(p[3])) { yok = false; }
                } else {
                    for (uint it = 0u; it < 4u; it++) {
                        if (qy < 0) { qy = -qy; }
                        if (qy >= int(p[3])) { qy = 2 * (int(p[3]) - 1) - qy; }
                    }
                }
                if (!yok) { continue; }
                for (uint dx = 0u; dx < p[7]; dx++) {
                    int xi = int(xo * p[10] + dx) - int(p[13]);
                    int qx = xi;
                    bool xok = true;
                    if (p[14] == 0u) {
                        if (qx < 0 || qx >= int(p[4])) { xok = false; }
                    } else {
                        for (uint it = 0u; it < 4u; it++) {
                            if (qx < 0) { qx = -qx; }
                            if (qx >= int(p[4])) { qx = 2 * (int(p[4]) - 1) - qx; }
                        }
                    }
                    if (!xok) { continue; }
                    uint wi = co * klen + ((cl * p[5] + dt) * p[6] + dy) * p[7] + dx;
                    acc = fma(LOAD_W(wi), x[((ci * p[2] + uint(ti)) * p[3] + uint(qy)) * p[4] + uint(qx)], acc);
                }
            }
        }
    }
    if (p[16] == 1u) { acc = fmax(acc, 0.0f); }
    if (p[16] == 2u) { acc = fmax(acc + res[i], 0.0f); }
    if (p[16] == 3u) { acc = acc + res[i]; }
    out[i] = acc;
}

// fw_conv3d: port of h3-wgpu/src/shaders/conv3d.wgsl. The Rust side defines
// LOAD_W(i) per weight storage and stamps one function per storage;
// conv weights are never quantized in practice (the host asserts), so
// the f16 / f32 stamps are the live ones.
// fw_conv3d: implicit-GEMM 3-D convolution over one [cin, t, h, w] volume
// (groups = 1): M = ot*oh*ow output voxels, N = cout, K = cin*kt*kh*kw.
// Padding by address: temporal zero (front/back), spatial zero or reflect.
// Params: cin, cout, t, h, w, kt, kh, kw, st, sh, sw, pt0, ph0, pw0,
// reflect, has_bias, ep, ot, oh, ow.
kernel void fw_conv3d(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device uint *w [[buffer(2)]],
    device float *bias [[buffer(3)]],
    device float *res [[buffer(4)]],
    device float *out [[buffer(5)]],
    device float *wscale [[buffer(6)]],
    device float2 *wsz [[buffer(7)]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]])
{
    threadgroup float xs[1024];
    threadgroup float ws[1024];
    uint mt = p[17] * p[18] * p[19];
    uint kt = p[0] * p[5] * p[6] * p[7];
    uint m0 = (wid.y + wid.z * grid.y) * 64u;
    uint n0 = wid.x * 64u;
    uint tx = lid.x;
    uint ty = lid.y;
    uint tid = ty * 16u + tx;
    float4 c0 = float4(0.0f); float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f); float4 c3 = float4(0.0f);
    for (uint k0 = 0u; k0 < kt; k0 += 16u) {
        for (uint i = 0u; i < 4u; i++) {
            uint e = tid + i * 256u;
            uint r = e / 16u;
            uint kk = e % 16u;
            uint gk = k0 + kk;
            float xv = 0.0f;
            if (m0 + r < mt && gk < kt) {
                uint m = m0 + r;
                uint plane = p[18] * p[19];
                uint to = m / plane;
                uint rr = m % plane;
                uint yo = rr / p[19];
                uint xo = rr % p[19];
                uint kvol = p[5] * p[6] * p[7];
                uint ci = gk / kvol;
                uint krr = gk % kvol;
                uint dt = krr / (p[6] * p[7]);
                uint dy = (krr / p[7]) % p[6];
                uint dx = krr % p[7];
                int ti = int(to * p[8] + dt) - int(p[11]);
                if (ti >= 0 && ti < int(p[2])) {
                    int yi = int(yo * p[9] + dy) - int(p[12]);
                    int xi = int(xo * p[10] + dx) - int(p[13]);
                    // Reflect / zero padding index, -1 for a zero.
                    int qy = yi; int qx = xi;
                    bool ok = true;
                    if (p[14] == 0u) {
                        if (qy < 0 || qy >= int(p[3]) || qx < 0 || qx >= int(p[4])) { ok = false; }
                    } else {
                        for (uint it = 0u; it < 4u; it++) {
                            if (qy < 0) { qy = -qy; }
                            if (qy >= int(p[3])) { qy = 2 * (int(p[3]) - 1) - qy; }
                            if (qx < 0) { qx = -qx; }
                            if (qx >= int(p[4])) { qx = 2 * (int(p[4]) - 1) - qx; }
                        }
                    }
                    if (ok) { xv = x[((ci * p[2] + uint(ti)) * p[3] + uint(qy)) * p[4] + uint(qx)]; }
                }
            }
            xs[kk * 64u + r] = xv;
            float wv = 0.0f;
            if (n0 + r < p[1] && gk < kt) { wv = LOAD_W((n0 + r) * kt + gk); }
            ws[kk * 64u + r] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk++) {
            uint o = kk * 64u;
            float4 bb = float4(ws[o + tx], ws[o + tx + 16u], ws[o + tx + 32u], ws[o + tx + 48u]);
            c0 = fma(float4(xs[o + ty]), bb, c0);
            c1 = fma(float4(xs[o + ty + 16u]), bb, c1);
            c2 = fma(float4(xs[o + ty + 32u]), bb, c2);
            c3 = fma(float4(xs[o + ty + 48u]), bb, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 accs[4] = { c0, c1, c2, c3 };
    for (uint i = 0u; i < 4u; i++) {
        uint m = m0 + ty + 16u * i;
        if (m >= mt) { continue; }
        for (uint j = 0u; j < 4u; j++) {
            uint n = n0 + tx + 16u * j;
            if (n >= p[1]) { continue; }
            float v = accs[i][j];
            if (p[15] != 0u) { v = v + bias[n]; }
            uint o = n * mt + m;
            if (p[16] == 1u) { v = fmax(v, 0.0f); }
            if (p[16] == 2u) { v = fmax(v + res[o], 0.0f); }
            if (p[16] == 3u) { v = v + res[o]; }
            out[o] = v;
        }
    }
}

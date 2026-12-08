// fw_conv2d: port of h3-wgpu/src/shaders/conv.wgsl. The Rust side defines
// LOAD_W(i) per weight storage and stamps one function per storage;
// conv weights are never quantized in practice (the host asserts), so
// the f16 / f32 stamps are the live ones.
// fw_conv2d: implicit-GEMM conv2d, NCHW, stride 1, pad k/2: M = frames*OH*OW
// output pixels, N = cout, K = cin*k^2. The im2col happens in the tile
// loader, which also reads the concat (cin_a channels from `a`, then cin_b
// from `b`) and the nearest x2 upsample (up = 2) by address.
// Params: frames, cin_a, cin_b, cout, h, w, up, k, has_b, has_bias, ep.
kernel void fw_conv2d(
    constant uint *p [[buffer(0)]],
    device float *a [[buffer(1)]],
    device float *b [[buffer(2)]],
    device uint *w [[buffer(3)]],
    device float *bias [[buffer(4)]],
    device float *res [[buffer(5)]],
    device float *out [[buffer(6)]],
    device float *wscale [[buffer(7)]],
    device float2 *wsz [[buffer(8)]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]])
{
    threadgroup float xs[1024];
    threadgroup float ws[1024];
    uint oh = p[4] * p[6];
    uint ow = p[5] * p[6];
    uint mt = p[0] * oh * ow;
    uint kk2 = p[7] * p[7];
    uint kt = (p[1] + p[2]) * kk2;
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
                uint plane = oh * ow;
                uint f = m / plane;
                uint rr = m % plane;
                uint oy = rr / ow;
                uint ox = rr % ow;
                uint ci = gk / kk2;
                uint krr = gk % kk2;
                uint ky = krr / p[7];
                uint kx = krr % p[7];
                int pad = int(p[7] / 2u);
                int yy = int(oy) + int(ky) - pad;
                int xx = int(ox) + int(kx) - pad;
                if (yy >= 0 && xx >= 0 && yy < int(oh) && xx < int(ow)) {
                    uint sy = uint(yy) / p[6];
                    uint sx = uint(xx) / p[6];
                    if (ci < p[1]) {
                        xv = a[((f * p[1] + ci) * p[4] + sy) * p[5] + sx];
                    } else {
                        xv = b[((f * p[2] + (ci - p[1])) * p[4] + sy) * p[5] + sx];
                    }
                }
            }
            xs[kk * 64u + r] = xv;
            float wv = 0.0f;
            if (n0 + r < p[3] && gk < kt) { wv = LOAD_W((n0 + r) * kt + gk); }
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
    uint plane = oh * ow;
    float4 accs[4] = { c0, c1, c2, c3 };
    for (uint i = 0u; i < 4u; i++) {
        uint m = m0 + ty + 16u * i;
        if (m >= mt) { continue; }
        uint f = m / plane;
        uint px = m % plane;
        for (uint j = 0u; j < 4u; j++) {
            uint n = n0 + tx + 16u * j;
            if (n >= p[3]) { continue; }
            float v = accs[i][j];
            if (p[9] != 0u) { v = v + bias[n]; }
            uint o = (f * p[3] + n) * plane + px;
            if (p[10] == 1u) { v = fmax(v, 0.0f); }
            if (p[10] == 2u) { v = fmax(v + res[o], 0.0f); }
            if (p[10] == 3u) { v = v + res[o]; }
            if (p[10] == 4u && v < 0.0f) { v = res[n] * v; }
            out[o] = v;
        }
    }
}

// fw_linear4: y[y_off + m*n + n'] = act(sum_k x[x_off + m*k + k'] * W[n', k'] + b[n'])
// (element offsets). Port of h3-wgpu/src/shaders/linear4.wgsl: 128x128
// output tiles, 256 threads, 8x8 outputs per thread in sixteen named float4
// accumulators, BK = 16. Threadgroup memory holds both operands transposed
// as float4 ([k][row / 4]). Params: m, n, k, x_off, y_off, has_bias, act,
// group (columns per Q8/Q4 scale group, 0 otherwise). The Rust side defines
// LOAD_W(i) per weight storage (f32 / f16-packed / int8 / int4) and stamps
// out one function per storage as fw_linear4_f32 / _f16 / _q8 / _q4.
kernel void fw_linear4(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device uint *w [[buffer(2)]],
    device float *bias [[buffer(3)]],
    device float *y [[buffer(4)]],
    device float *wscale [[buffer(5)]],
    device float2 *wsz [[buffer(6)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 wid [[threadgroup_position_in_grid]])
{
    threadgroup float4 xs[512]; // [16 k][128 rows / 4]
    threadgroup float4 ws[512]; // [16 k][128 cols / 4]
    uint m0 = wid.y * 128u;
    uint n0 = wid.x * 128u;
    uint tx = lid.x;
    uint ty = lid.y;
    uint tid = ty * 16u + tx;
    float4 c00 = float4(0.0f); float4 c01 = float4(0.0f);
    float4 c10 = float4(0.0f); float4 c11 = float4(0.0f);
    float4 c20 = float4(0.0f); float4 c21 = float4(0.0f);
    float4 c30 = float4(0.0f); float4 c31 = float4(0.0f);
    float4 c40 = float4(0.0f); float4 c41 = float4(0.0f);
    float4 c50 = float4(0.0f); float4 c51 = float4(0.0f);
    float4 c60 = float4(0.0f); float4 c61 = float4(0.0f);
    float4 c70 = float4(0.0f); float4 c71 = float4(0.0f);
    for (uint k0 = 0u; k0 < p[2]; k0 += 16u) {
        for (uint t = 0u; t < 2u; t++) {
            uint e = tid + t * 256u;
            uint kk = e % 16u;
            uint q4 = e / 16u; // 0..31: rows 4*q4 .. 4*q4+3
            uint gk = k0 + kk;
            float4 xv = float4(0.0f);
            float4 wv = float4(0.0f);
            if (gk < p[2]) {
                uint mr = m0 + 4u * q4;
                uint nr = n0 + 4u * q4;
                xv = float4(
                    (mr < p[0]) ? x[p[3] + mr * p[2] + gk] : 0.0f,
                    (mr + 1u < p[0]) ? x[p[3] + (mr + 1u) * p[2] + gk] : 0.0f,
                    (mr + 2u < p[0]) ? x[p[3] + (mr + 2u) * p[2] + gk] : 0.0f,
                    (mr + 3u < p[0]) ? x[p[3] + (mr + 3u) * p[2] + gk] : 0.0f);
                wv = float4(
                    (nr < p[1]) ? LOAD_W(nr * p[2] + gk) : 0.0f,
                    (nr + 1u < p[1]) ? LOAD_W((nr + 1u) * p[2] + gk) : 0.0f,
                    (nr + 2u < p[1]) ? LOAD_W((nr + 2u) * p[2] + gk) : 0.0f,
                    (nr + 3u < p[1]) ? LOAD_W((nr + 3u) * p[2] + gk) : 0.0f);
            }
            xs[kk * 32u + q4] = xv;
            ws[kk * 32u + q4] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk++) {
            uint o = kk * 32u;
            float4 a0 = xs[o + ty];
            float4 a1 = xs[o + 16u + ty];
            float4 b0 = ws[o + tx];
            float4 b1 = ws[o + 16u + tx];
            c00 = fma(float4(a0.x), b0, c00);
            c01 = fma(float4(a0.x), b1, c01);
            c10 = fma(float4(a0.y), b0, c10);
            c11 = fma(float4(a0.y), b1, c11);
            c20 = fma(float4(a0.z), b0, c20);
            c21 = fma(float4(a0.z), b1, c21);
            c30 = fma(float4(a0.w), b0, c30);
            c31 = fma(float4(a0.w), b1, c31);
            c40 = fma(float4(a1.x), b0, c40);
            c41 = fma(float4(a1.x), b1, c41);
            c50 = fma(float4(a1.y), b0, c50);
            c51 = fma(float4(a1.y), b1, c51);
            c60 = fma(float4(a1.z), b0, c60);
            c61 = fma(float4(a1.z), b1, c61);
            c70 = fma(float4(a1.w), b0, c70);
            c71 = fma(float4(a1.w), b1, c71);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Store: one helper per (row, col-block) pair, inlined by hand.
    uint mm[8] = { m0 + 4u * ty, m0 + 4u * ty + 1u, m0 + 4u * ty + 2u, m0 + 4u * ty + 3u,
                   m0 + 64u + 4u * ty, m0 + 64u + 4u * ty + 1u, m0 + 64u + 4u * ty + 2u, m0 + 64u + 4u * ty + 3u };
    float4 cc[16] = { c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71 };
    for (uint r = 0u; r < 8u; r++) {
        if (mm[r] >= p[0]) { continue; }
        for (uint cb = 0u; cb < 2u; cb++) {
            uint nn = n0 + (cb == 0u ? 0u : 64u) + 4u * tx;
            float4 v = cc[r * 2u + cb];
            for (uint j = 0u; j < 4u; j++) {
                uint n = nn + j;
                if (n >= p[1]) { continue; }
                float o = v[j];
                if (p[5] != 0u) { o = o + bias[n]; }
                y[p[4] + mm[r] * p[1] + n] = act_f(o, p[6]);
            }
        }
    }
}

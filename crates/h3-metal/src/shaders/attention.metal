// fw_attention: one threadgroup = 64 query rows of one head, one thread
// per row; K/V stream through threadgroup memory BK keys at a time with an
// online softmax. Port of h3-wgpu/src/shaders/attention.wgsl (the fallback
// kernel; Metal v1 does not port flash3 — see docs/metal.md). GQA (query
// head h reads KV head h / group) and the causal mask (j > i + sk - sq).
// Output has heads merged ([sq, heads*d]). Params: heads, group, sq, sk,
// d, scale bits, causal, first head, first 64-row tile (the host splits a
// long call into chunks, one command buffer each, under the GPU watchdog).
// head_dim <= 128. BK = 16.
kernel void fw_attention(
    constant uint *p [[buffer(0)]],
    device float *q [[buffer(1)]],
    device float *k [[buffer(2)]],
    device float *v [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 wid [[threadgroup_position_in_grid]])
{
    threadgroup float ks[2048];
    threadgroup float vs[2048];
    uint h = wid.y + p[7];
    uint kh = h / p[1];
    uint i = (wid.x + p[8]) * 64u + lid.x;
    bool live = i < p[2];
    uint d = p[4];
    float qr[128];
    float acc[128];
    for (uint c = 0u; c < 128u; c++) { qr[c] = 0.0f; acc[c] = 0.0f; }
    if (live) {
        for (uint c = 0u; c < d; c++) { qr[c] = q[(h * p[2] + i) * d + c] * ubits(p[5]); }
    }
    uint limit = p[3];
    if (p[6] != 0u && live) { limit = min(p[3], i + 1u + p[3] - p[2]); }
    float m = -3.0e38f;
    float l = 0.0f;
    float s[16];
    for (uint j0 = 0u; j0 < p[3]; j0 += 16u) {
        uint nk = min(16u, p[3] - j0);
        for (uint e = lid.x; e < 16u * d; e += 64u) {
            uint jj = e / d;
            float kv = 0.0f;
            float vv = 0.0f;
            if (jj < nk) {
                uint g = (kh * p[3] + j0 + jj) * d + (e % d);
                kv = k[g];
                vv = v[g];
            }
            ks[e] = kv;
            vs[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live && j0 < limit) {
            uint nkk = min(nk, limit - j0);
            float mt = m;
            for (uint jj = 0u; jj < nkk; jj++) {
                float dot = 0.0f;
                for (uint c = 0u; c < d; c++) { dot = fma(qr[c], ks[jj * d + c], dot); }
                s[jj] = dot;
                mt = fmax(mt, dot);
            }
            float corr = exp(m - mt);
            l = l * corr;
            for (uint c = 0u; c < d; c++) { acc[c] = acc[c] * corr; }
            for (uint jj = 0u; jj < nkk; jj++) {
                float pj = exp(s[jj] - mt);
                l = l + pj;
                for (uint c = 0u; c < d; c++) { acc[c] = fma(pj, vs[jj * d + c], acc[c]); }
            }
            m = mt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        float inv = 1.0f / l;
        for (uint c = 0u; c < d; c++) { out[(i * p[0] + h) * d + c] = acc[c] * inv; }
    }
}

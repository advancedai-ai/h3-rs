// fw_group_norm over [c, t, hw]: one threadgroup per (frame, group) when
// per_frame, else per group over the whole volume. Port of
// h3-wgpu/src/shaders/group_norm.wgsl. Two-pass statistics, then
// y = (x - mean)*inv*w[c] + b[c], then act.
// Params: c, t, hw, groups, per_frame, act, eps bits, cg (channels per group).
kernel void fw_group_norm(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device float *w [[buffer(2)]],
    device float *b [[buffer(3)]],
    device float *out [[buffer(4)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]])
{
    threadgroup float red[256];
    uint g = wid.x % p[3];
    uint f = wid.x / p[3];
    uint tl = p[1];
    uint t0 = 0u;
    if (p[4] != 0u) { tl = 1u; t0 = f; }
    uint n = p[7] * tl * p[2];
    float s = 0.0f;
    for (uint e = tid.x; e < n; e += 256u) {
        uint cl = e / (tl * p[2]);
        uint rem = e % (tl * p[2]);
        uint ti = t0 + rem / p[2];
        uint i = rem % p[2];
        s = s + x[((g * p[7] + cl) * p[1] + ti) * p[2] + i];
    }
    red[tid.x] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid.x < st) { red[tid.x] = red[tid.x] + red[tid.x + st]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = red[0] / float(n);
    float q = 0.0f;
    for (uint e = tid.x; e < n; e += 256u) {
        uint cl = e / (tl * p[2]);
        uint rem = e % (tl * p[2]);
        uint ti = t0 + rem / p[2];
        uint i = rem % p[2];
        float d = x[((g * p[7] + cl) * p[1] + ti) * p[2] + i] - mean;
        q = q + d * d;
    }
    red[tid.x] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid.x < st) { red[tid.x] = red[tid.x] + red[tid.x + st]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(red[0] / float(n) + ubits(p[6]));
    for (uint e = tid.x; e < n; e += 256u) {
        uint cl = e / (tl * p[2]);
        uint rem = e % (tl * p[2]);
        uint ti = t0 + rem / p[2];
        uint i = rem % p[2];
        uint ci = g * p[7] + cl;
        uint idx = (ci * p[1] + ti) * p[2] + i;
        out[idx] = act_f((x[idx] - mean) * inv * w[ci] + b[ci], p[5]);
    }
}

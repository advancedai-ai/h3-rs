// fw_norm: row kernels, one 256-thread threadgroup per row. Port of
// h3-wgpu/src/shaders/norm.wgsl. Params: rows, dim, mode, gate_kind,
// gslots, gslot, has_w, has_mod, mslots, mscale, mshift, has_b, eps bits.
//   mode 0 rms_norm:          out = rms(x)*w mod
//   mode 1 residual_rms_norm: h += gate(a); out = rms(h)*w mod (in place on h)
//   mode 2 layer_norm:        out = LN(x)*w + b           (b read from `a`)
// gate_kind: 0 none, 1 vector gbuf[c], 2 table gbuf[(gidx[row]*gslots + gslot)*dim + c].
// mod: has_mod -> y*(1 + mt[(midx[row]*mslots + mscale)*dim + c]) + mt[(...+ mshift)*dim + c].
kernel void fw_norm(
    constant uint *p [[buffer(0)]],
    device float *h [[buffer(1)]],
    device float *a [[buffer(2)]],
    device float *gbuf [[buffer(3)]],
    device uint *gidx [[buffer(4)]],
    device float *nw [[buffer(5)]],
    device float *mt [[buffer(6)]],
    device uint *midx [[buffer(7)]],
    device float *out [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 t [[thread_position_in_threadgroup]])
{
    uint row = tg.y * grid.x + tg.x;
    if (row >= p[0]) { return; }
    threadgroup float red[256];
    uint dim = p[1];
    uint base = row * dim;
    uint gbase = 0u;
    if (p[3] == 2u) { gbase = (gidx[row] * p[4] + p[5]) * dim; }
    float s = 0.0f;
    float q = 0.0f;
    for (uint j = t.x; j < dim; j += 256u) {
        float v = h[base + j];
        if (p[2] == 1u) {
            float g = 1.0f;
            if (p[3] == 1u) { g = gbuf[j]; }
            if (p[3] == 2u) { g = gbuf[gbase + j]; }
            v = v + a[base + j] * g;
            h[base + j] = v;
        }
        s = s + v;
        q = q + v * v;
    }
    red[t.x] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (t.x < st) { red[t.x] = red[t.x] + red[t.x + st]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = red[0] / float(dim);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv;
    float sub = 0.0f;
    if (p[2] == 2u) {
        float vv = 0.0f;
        for (uint j = t.x; j < dim; j += 256u) {
            float dv = h[base + j] - mean;
            vv = vv + dv * dv;
        }
        red[t.x] = vv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (t.x < st) { red[t.x] = red[t.x] + red[t.x + st]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        inv = rsqrt(red[0] / float(dim) + ubits(p[12]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sub = mean;
    } else {
        red[t.x] = q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (t.x < st) { red[t.x] = red[t.x] + red[t.x + st]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        inv = rsqrt(red[0] / float(dim) + ubits(p[12]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint sbase = 0u;
    uint hbase = 0u;
    if (p[7] != 0u) {
        uint e = midx[row] * p[8];
        sbase = (e + p[9]) * dim;
        hbase = (e + p[10]) * dim;
    }
    for (uint j = t.x; j < dim; j += 256u) {
        float o = (h[base + j] - sub) * inv;
        if (p[6] != 0u) { o = o * nw[j]; }
        if (p[2] == 2u && p[11] != 0u) { o = o + a[j]; }
        if (p[7] != 0u) { o = o * (1.0f + mt[sbase + j]) + mt[hbase + j]; }
        out[base + j] = o;
    }
}

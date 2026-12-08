// fw_head_split: one 256-thread threadgroup per token. Port of
// h3-wgpu/src/shaders/head_split.wgsl. Optional per-head RMS (over `hd`
// channels, optional weight[hd]), optional rotate-half RoPE over the first
// `rot` channels of every head (cos/sin [rows, rot/2]), scatter to
// [heads, rows_total, hd]. Params: rows, stride, col_off, heads, hd,
// has_norm, has_w, has_rope, rot, eps bits, row0, rows_total.
kernel void fw_head_split(
    constant uint *p [[buffer(0)]],
    device float *src [[buffer(1)]],
    device float *nw [[buffer(2)]],
    device float *cs [[buffer(3)]],
    device float *sn [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 t [[thread_position_in_threadgroup]])
{
    uint r = tg.y * grid.x + tg.x;
    if (r >= p[0]) { return; }
    threadgroup float inv[256];
    uint width = p[3] * p[4];
    uint base = r * p[1] + p[2];
    uint g = r + p[10];
    if (p[5] != 0u) {
        // One thread per head sums its channels (heads <= 256).
        for (uint hh = t.x; hh < p[3]; hh += 256u) {
            float s = 0.0f;
            for (uint c = 0u; c < p[4]; c++) {
                float v = src[base + hh * p[4] + c];
                s = s + v * v;
            }
            inv[hh] = rsqrt(s / float(p[4]) + ubits(p[9]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rot_half = p[8] / 2u;
    for (uint j = t.x; j < width; j += 256u) {
        uint hh = j / p[4];
        uint c = j % p[4];
        float x = src[base + j];
        if (p[5] != 0u) {
            x = x * inv[hh];
            if (p[6] != 0u) { x = x * nw[c]; }
        }
        if (p[7] != 0u && c < p[8]) {
            // rotate-half: channel c pairs with c + rot_half (or c - rot_half).
            uint partner_c;
            uint ang;
            if (c < rot_half) { partner_c = c + rot_half; ang = c; }
            else { partner_c = c - rot_half; ang = c - rot_half; }
            float y = src[base + hh * p[4] + partner_c];
            if (p[5] != 0u) {
                y = y * inv[hh];
                if (p[6] != 0u) { y = y * nw[partner_c]; }
            }
            float co = cs[g * rot_half + ang];
            float si = sn[g * rot_half + ang];
            if (c < rot_half) { x = x * co - y * si; } else { x = x * co + y * si; }
        }
        out[(hh * p[11] + g) * p[4] + c] = x;
    }
}

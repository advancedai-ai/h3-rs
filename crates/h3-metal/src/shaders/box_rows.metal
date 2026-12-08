// fw_box_rows: Backend::box_rows. One thread per element of the packed
// side, i over [window, head, box row, width]; gather (scatter = 0:
// grid -> packed) or scatter. Port of h3-wgpu/src/shaders/box_rows.wgsl.
// Index arithmetic as BoxRows::index.
// Params: n, width, rows, heads, cx, gh, gw, t0, y0, x0, ny, nx, sy, sx,
// goff, ghead, grow, poff, pwin, phead, prow, scatter.
kernel void fw_box_rows(
    constant uint *p [[buffer(0)]],
    device float *g [[buffer(1)]],
    device float *pk [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint i = (tg.y * grid.x + tg.x) * 256u + tid.x;
    if (i >= p[0]) { return; }
    uint c = i % p[1];
    uint r = (i / p[1]) % p[2];
    uint h = (i / (p[1] * p[2])) % p[3];
    uint win = i / (p[1] * p[2] * p[3]);
    uint wy = win / p[4];
    uint wx = win % p[4];
    uint bx = r % p[11];
    uint by = (r / p[11]) % p[10];
    uint bt = r / (p[11] * p[10]);
    uint gr = ((p[7] + bt) * p[5] + p[8] + wy * p[12] + by) * p[6] + p[9] + wx * p[13] + bx;
    uint gi = (p[14] + h * p[15] + gr * p[16]) * p[1] + c;
    uint pi = (p[17] + win * p[18] + h * p[19] + r * p[20]) * p[1] + c;
    if (p[21] != 0u) { g[gi] = pk[pi]; } else { pk[pi] = g[gi]; }
}

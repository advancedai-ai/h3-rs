// fw_elementwise: one thread per output element, 256 per threadgroup.
// Port of h3-wgpu/src/shaders/elementwise.wgsl. Params are the `Ep` word
// array (n, op, dim, slots, slot, off, xoff, c, t, h, w, pt, ph, pw, t2,
// h2, w2, left, len, r, frames, stride, col, has_z, f0, f1, f2, f3):
//   op 0  gate_residual none:   x += y
//   op 1  gate_residual vector: x += y * aux[i % dim]
//   op 2  gate_residual table:  x += y * aux[(ui[row]*slots + slot)*dim + c]
//   op 3  flow euler:           x[off+i] += (f0 - f1) * y[xoff+i]
//   op 4  flow renoise:         x0 = x + f0*y; x = (1 - f1)*x0 + f1*aux[off+i]
//   op 5  flow terminal:        x[off+i] += f0 * y[xoff+i]
//   op 6  tanh_clamp:           x = tanh(x / f0) * f0
//   op 7  clamp:                x = clamp(x, f0, f1)
//   op 8  axpby:                x[off+i] = f0*x[off+i] + f1*y[xoff+i]
//   op 9  axpby (self):         x[off+i] = f0*x[off+i] + f1*x[xoff+i]
//   op 10 channel_affine:       x[c, i] = y[c, i]*aux[c] + (has_z ? z[c] : 0)
//   op 11 patchify:             x[row + off, f] = y[latent]
//   op 12 unpatchify:           x[latent] = y[(off + row)*stride + col + f]
//   op 13 swiglu:               x[r, j] = y[r, j] * silu(y[r, dim + j])
//   op 14 fill:                 x[off+i] = f0
//   op 15 replicate_pad1d:      x[c, i] = y[c, clamp(i - left, 0, len - 1)]
//   op 16 pixel_shuffle:        [frames, c*r^2, h, w] -> [frames, c, h*r, w*r]
//   op 17 snake alpha:          x += sin^2(a*x) / (a + 1e-9)        (a = aux[c])
//   op 18 snake alpha-beta:     x += sin^2(e^a*x) / (e^b + 1e-9)
//   op 20 vsa gate add:         x[tok, h, c] += aux[(h*slot + tile)*dim + c] * y[(h*len + tok)*dim + c]
//   default trilinear resize:   x[c, t2, h2, w2] from y[c, t, h, w], align_corners=false
kernel void fw_elementwise(
    constant uint *p [[buffer(0)]],
    device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    device float *aux [[buffer(3)]],
    device float *z [[buffer(4)]],
    device uint *ui [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    uint i = (tg.y * grid.x + tg.x) * 256u + tid.x;
    if (i >= p[0]) { return; }
    uint op = p[1];
    float f0 = ubits(p[24]);
    float f1 = ubits(p[25]);
    switch (op) {
        case 0u: { x[i] = x[i] + y[i]; break; }
        case 1u: { x[i] = x[i] + y[i] * aux[i % p[2]]; break; }
        case 2u: {
            uint row = i / p[2];
            x[i] = x[i] + y[i] * aux[(ui[row] * p[3] + p[4]) * p[2] + i % p[2]];
            break;
        }
        case 3u: { x[p[5] + i] = x[p[5] + i] + (f0 - f1) * y[p[6] + i]; break; }
        case 4u: {
            float x0 = x[p[5] + i] + f0 * y[p[6] + i];
            x[p[5] + i] = (1.0f - f1) * x0 + f1 * aux[p[5] + i];
            break;
        }
        case 5u: { x[p[5] + i] = x[p[5] + i] + f0 * y[p[6] + i]; break; }
        case 6u: { x[i] = tanh_safe(x[i] / f0) * f0; break; }
        case 7u: { x[i] = clamp(x[i], f0, f1); break; }
        case 8u: { x[p[5] + i] = f0 * x[p[5] + i] + f1 * y[p[6] + i]; break; }
        case 9u: { x[p[5] + i] = f0 * x[p[5] + i] + f1 * x[p[6] + i]; break; }
        case 10u: {
            uint cc = i / p[2];
            float b = 0.0f;
            if (p[23] != 0u) { b = z[cc]; }
            x[i] = y[i] * aux[cc] + b;
            break;
        }
        case 11u: {
            // i = row*F + f, f = ((c'*pt + kt)*ph + kh)*pw + kw
            uint f = p[7] * p[11] * p[12] * p[13];
            uint row = i / f;
            uint fi = i % f;
            uint kw = fi % p[13];
            uint kh = (fi / p[13]) % p[12];
            uint kt = (fi / (p[13] * p[12])) % p[11];
            uint cc = fi / (p[13] * p[12] * p[11]);
            uint gw = p[10] / p[13];
            uint gh = p[9] / p[12];
            uint wi = row % gw;
            uint hi = (row / gw) % gh;
            uint ti = row / (gw * gh);
            x[(p[5] + row) * f + fi] = y[((cc * p[8] + ti * p[11] + kt) * p[9] + hi * p[12] + kh) * p[10] + wi * p[13] + kw];
            break;
        }
        case 12u: {
            // i = ((c'*t + tt)*h + yy)*w + xx
            uint xx = i % p[10];
            uint yy = (i / p[10]) % p[9];
            uint tt = (i / (p[10] * p[9])) % p[8];
            uint cc = i / (p[10] * p[9] * p[8]);
            uint gw = p[10] / p[13];
            uint gh = p[9] / p[12];
            uint row = ((tt / p[11]) * gh + yy / p[12]) * gw + xx / p[13];
            uint f = ((cc * p[11] + tt % p[11]) * p[12] + yy % p[12]) * p[13] + xx % p[13];
            x[i] = y[(p[5] + row) * p[21] + p[22] + f];
            break;
        }
        case 13u: {
            uint r = i / p[2];
            uint j = i % p[2];
            x[i] = y[r * 2u * p[2] + j] * silu(y[r * 2u * p[2] + p[2] + j]);
            break;
        }
        case 14u: { x[p[5] + i] = f0; break; }
        case 15u: {
            uint ol = p[18] + p[17] + p[19];
            uint cc = i / ol;
            uint j = i % ol;
            int src = clamp(int(j) - int(p[17]), 0, int(p[18]) - 1);
            x[i] = y[cc * p[18] + uint(src)];
            break;
        }
        case 16u: {
            uint oh = p[9] * p[19];
            uint ow = p[10] * p[19];
            uint xx = i % ow;
            uint yy = (i / ow) % oh;
            uint co = (i / (ow * oh)) % p[7];
            uint f = i / (ow * oh * p[7]);
            uint ci = co * p[19] * p[19] + (yy % p[19]) * p[19] + (xx % p[19]);
            x[i] = y[((f * p[7] * p[19] * p[19] + ci) * p[9] + yy / p[19]) * p[10] + xx / p[19]];
            break;
        }
        case 17u: {
            uint cc = i / p[18];
            float al = aux[cc];
            float s = sin(al * x[i]);
            x[i] = x[i] + s * s / (al + 1e-9f);
            break;
        }
        case 18u: {
            uint cc = i / p[18];
            float al = exp(aux[cc]);
            float be = exp(z[cc]);
            float s = sin(al * x[i]);
            x[i] = x[i] + s * s / (be + 1e-9f);
            break;
        }
        case 20u: {
            uint c = i % p[2];
            uint row = i / p[2];
            uint h = row % p[3];
            uint tok = row / p[3];
            uint sl = ui[tok];
            if (sl != 0xffffffffu) {
                uint tile = sl / p[5];
                x[i] = x[i] + aux[(h * p[4] + tile) * p[2] + c] * y[(h * p[18] + tok) * p[2] + c];
            }
            break;
        }
        default: {
            // trilinear: i over [c, t2, h2, w2]
            uint xo = i % p[16];
            uint yo = (i / p[16]) % p[15];
            uint to = (i / (p[16] * p[15])) % p[14];
            uint cc = i / (p[16] * p[15] * p[14]);
            uint t0 = to; uint t1 = to; float lt = 0.0f;
            if (p[8] != p[14]) {
                float src = fmax(float(p[8]) / float(p[14]) * (float(to) + 0.5f) - 0.5f, 0.0f);
                t0 = min(uint(floor(src)), p[8] - 1u); t1 = min(t0 + 1u, p[8] - 1u); lt = src - float(t0);
            }
            uint y0 = yo; uint y1 = yo; float ly = 0.0f;
            if (p[11] != p[15]) {
                float src = fmax(float(p[11]) / float(p[15]) * (float(yo) + 0.5f) - 0.5f, 0.0f);
                y0 = min(uint(floor(src)), p[11] - 1u); y1 = min(y0 + 1u, p[11] - 1u); ly = src - float(y0);
            }
            uint x0 = xo; uint x1 = xo; float lx = 0.0f;
            if (p[12] != p[16]) {
                float src = fmax(float(p[12]) / float(p[16]) * (float(xo) + 0.5f) - 0.5f, 0.0f);
                x0 = min(uint(floor(src)), p[12] - 1u); x1 = min(x0 + 1u, p[12] - 1u); lx = src - float(x0);
            }
            uint b = cc * p[8];
            float c00 = mix(y[((b + t0) * p[11] + y0) * p[12] + x0], y[((b + t0) * p[11] + y0) * p[12] + x1], lx);
            float c01 = mix(y[((b + t0) * p[11] + y1) * p[12] + x0], y[((b + t0) * p[11] + y1) * p[12] + x1], lx);
            float c10 = mix(y[((b + t1) * p[11] + y0) * p[12] + x0], y[((b + t1) * p[11] + y0) * p[12] + x1], lx);
            float c11 = mix(y[((b + t1) * p[11] + y1) * p[12] + x0], y[((b + t1) * p[11] + y1) * p[12] + x1], lx);
            x[i] = mix(mix(c00, c01, ly), mix(c10, c11, ly), lt);
            break;
        }
    }
}

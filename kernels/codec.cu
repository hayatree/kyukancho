// 12 Hz codec decoder kernels, fp32. Activations are [channels][time] with time contiguous (PyTorch's [B, C, T] with
// B = 1); the transformer uses the same layout, so every linear layer is one cuBLAS GEMM without transposes.

// SnakeBeta: x + 1 / (exp(beta) + 1e-9) * sin(x * exp(alpha))^2, with ea = exp(alpha), ib = 1 / (exp(beta) + 1e-9).
__device__ __forceinline__ float snakeb(float x, float ea, float ib) {
    float s = sinf(x * ea);
    return x + ib * (s * s);
}

// out[d][t] = sum over codebooks q in [q0, q1) of emb[q][codes[t * 16 + q]][d] (in q order). grid T, block 256.
extern "C" __global__ void rvq_sum(float* out, const float* emb, const int* codes, int q0, int q1, int T, int D, int bins) {
    int t = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = 0.f;
        for (int q = q0; q < q1; q++) a += emb[((long)q * bins + codes[(long)t * 16 + q]) * D + d];
        out[(long)d * T + t] = a;
    }
}

// Columns [t0, t0 + Lout) of a stride-1 convolution as a GEMM input: out[c * K + k][i] = f(x[c][t0 + i + k * dil - pad])
// (zero outside [0, L)), f = SnakeBeta(ea[c], ib[c]) or identity when ea is null; row C * K is all ones when ones != 0
// (the bias row). grid over (C * K + ones) * Lout.
extern "C" __global__ void im2col(const float* x, float* out, const float* ea, const float* ib, int C, int L, int K, int dil,
                                  int pad, int t0, int Lout, int ones) {
    long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long rows = (long)C * K;
    if (n >= (rows + ones) * Lout) return;
    long row = n / Lout;
    int i = n % Lout;
    if (row == rows) { out[n] = 1.f; return; }
    int c = row / K, k = row % K;
    long t = (long)t0 + i + (long)k * dil - pad;
    float v = (t >= 0 && t < L) ? x[(long)c * L + t] : 0.f;
    out[n] = ea ? snakeb(v, ea[c], ib[c]) : v;
}

// Input of a transposed convolution with kernel 2s and stride s as one GEMM: rows [0, C) hold v[c][i], rows [C, 2C)
// hold v[c][i - 1] (zero at i = 0), v = SnakeBeta(x) or x. grid over C * T.
extern "C" __global__ void tconv_in(const float* x, float* out, const float* ea, const float* ib, int C, int T) {
    long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long)C * T) return;
    int c = n / T, t = n % T;
    float v = ea ? snakeb(x[n], ea[c], ib[c]) : x[n];
    out[n] = v;
    long o = (long)(C + c) * T;
    if (t + 1 < T) out[o + t + 1] = v;
    if (t == 0) out[o] = 0.f;
}

// y[o][s * i + r] = p[r * Cout + o][i] + bias[o]: the phase-major GEMM output of a transposed convolution in time
// order (its causal right trim drops the last s outputs, which are never produced here). grid over Cout * T * s.
extern "C" __global__ void unshuffle(const float* p, float* y, const float* bias, int Cout, int T, int s) {
    long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long L = (long)T * s;
    if (n >= (long)Cout * L) return;
    int o = n / L, u = n % L, i = u / s, r = u % s;
    y[n] = p[((long)r * Cout + o) * T + i] + bias[o];
}

// y[n][t] += b[n]. grid over N * T.
extern "C" __global__ void bias_add(float* y, const float* b, int N, int T) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)N * T) y[i] += b[i / T];
}

// x[c][t] += s[c] * d[c][t] (layer scale / ConvNeXt gamma, then the residual). grid over C * T.
extern "C" __global__ void add_scaled(float* x, const float* d, const float* s, int C, int T) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)C * T) x[i] += s[i / T] * d[i];
}

// Causal depthwise convolution, kernel K: out[c][t] = b[c] + sum_k w[c][k] * x[c][t - (K - 1) + k]. grid over C * T.
extern "C" __global__ void dwconv(const float* x, float* out, const float* w, const float* b, int C, int T, int K) {
    long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= (long)C * T) return;
    int c = n / T, t = n % T;
    float a = 0.f;
    for (int k = 0; k < K; k++) {
        int u = t - (K - 1) + k;
        if (u >= 0) a += w[c * K + k] * x[(long)c * T + u];
    }
    out[n] = a + b[c];
}

// Norms over the channels of every time step. rmsnorm: w * (x * rsqrt(mean(x^2) + eps)); layernorm (b != null):
// (x - mean) * rsqrt(var + eps) * w + b. grid T, block 256.
extern "C" __global__ void norm_cols(const float* x, float* out, const float* w, const float* b, int C, int T, float eps) {
    int t = blockIdx.x;
    float s = 0.f, ss = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) { float v = x[(long)c * T + t]; s += v; ss += v * v; }
    s = block_sum(s);
    ss = block_sum(ss);
    if (b) {
        float mean = s / C, var = 0.f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) { float v = x[(long)c * T + t] - mean; var += v * v; }
        var = block_sum(var) / C;
        float r = rsqrtf(var + eps);
        for (int c = threadIdx.x; c < C; c += blockDim.x) out[(long)c * T + t] = (x[(long)c * T + t] - mean) * r * w[c] + b[c];
    } else {
        float r = rsqrtf(ss / C + eps);
        for (int c = threadIdx.x; c < C; c += blockDim.x) out[(long)c * T + t] = w[c] * (x[(long)c * T + t] * r);
    }
}

// Rotary embedding on the q and k rows of a fused qkv [3 * nh * hd][T] (position = t). grid (T, 2 * nh), block hd / 2.
extern "C" __global__ void rope_cols(float* qkv, const float* cos_t, const float* sin_t, int T, int hd) {
    int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x, half = hd / 2;
    float* v = qkv + (long)h * hd * T + t;
    float c = cos_t[(long)t * half + i], s = sin_t[(long)t * half + i];
    float x1 = v[(long)i * T], x2 = v[(long)(i + half) * T];
    v[(long)i * T] = x1 * c - x2 * s;
    v[(long)(i + half) * T] = x2 * c + x1 * s;
}

// Causal sliding-window attention over a fused qkv [3 * nh * hd][T]: query t sees keys (t - win, t].
// out [nh * hd][T]. grid (T, nh), block 128, hd = 64.
#define WIN_MAX 2048
extern "C" __global__ void attn_win(const float* qkv, float* out, int T, int nh, int hd, int win, float scale) {
    __shared__ float q[64];
    __shared__ float p[WIN_MAX];
    int t = blockIdx.x, h = blockIdx.y;
    int j0 = max(0, t - win + 1), n = t - j0 + 1;
    const float* Q = qkv + (long)h * hd * T;
    const float* K = qkv + (long)(nh + h) * hd * T;
    const float* Vv = qkv + (long)(2 * nh + h) * hd * T;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) q[d] = Q[(long)d * T + t];
    __syncthreads();
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int j = w; j < n; j += nw) {
        float a = 0.f;
        for (int d = l; d < hd; d += 32) a += q[d] * K[(long)d * T + j0 + j];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (l == 0) p[j] = a * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, p[j]);
    m = block_max(m);
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { float e = expf(p[j] - m); p[j] = e; sum += e; }
    sum = block_sum(sum);
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float a = 0.f;
        for (int j = 0; j < n; j++) a += p[j] * Vv[(long)d * T + j0 + j];
        out[(long)(h * hd + d) * T + t] = a / sum;
    }
}

// out[f][t] = silu(gu[f][t]) * gu[F + f][t]. grid over F * T.
extern "C" __global__ void silu_mul_cols(const float* gu, float* out, int F, int T) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)F * T) return;
    float g = gu[i], u = gu[(long)F * T + i];
    out[i] = g / (1.f + expf(-g)) * u;
}

// Exact GELU in place.
extern "C" __global__ void gelu(float* x, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; x[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); }
}

extern "C" __global__ void clamp1(float* x, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fminf(1.f, fmaxf(-1.f, x[i]));
}

// x[c][t] += y[c][t]
extern "C" __global__ void add32(float* x, const float* y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// ---- voice prompt: ECAPA speaker encoder and the Mimi-type codec encoder, fp32 [channels][time] ----

// General im2col for one tile of output columns [t0, t0 + Lout): out[c * K + k][i] = act(x[c][(t0 + i) * stride + k * dil - pad]).
// pad mode: 0 zeros outside [0, L), 1 reflect, 2 replicate the edge. act: 0 none, 1 ELU. Row C * K is ones when ones.
extern "C" __global__ void im2col_g(const float* x, float* out, int C, int L, int K, int stride, int dil, int pad, int mode,
                                    int act, int t0, int Lout, int ones) {
    long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long rows = (long)C * K;
    if (n >= (rows + ones) * Lout) return;
    long row = n / Lout;
    int i = n % Lout;
    if (row == rows) { out[n] = 1.f; return; }
    int c = row / K, k = row % K;
    long t = (long)(t0 + i) * stride + (long)k * dil - pad;
    float v;
    if (t >= 0 && t < L) v = x[(long)c * L + t];
    else if (mode == 1) { long u = t < 0 ? -t : 2L * (L - 1) - t; v = x[(long)c * L + u]; }
    else if (mode == 2) v = x[(long)c * L + (t < 0 ? 0 : L - 1)];
    else v = 0.f;
    if (act == 1) v = v > 0.f ? v : expm1f(v);
    out[n] = v;
}

extern "C" __global__ void relu(float* x, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fmaxf(x[i], 0.f);
}

extern "C" __global__ void tanh32(float* x, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i]);
}

// m[c] = mean over t of x[c][t]. grid C, block 256.
extern "C" __global__ void mean_t(const float* x, float* m, int T) {
    int c = blockIdx.x;
    float s = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) s += x[(long)c * T + t];
    s = block_sum(s);
    if (threadIdx.x == 0) m[c] = s / T;
}

// x[c][t] *= sigmoid(z[c]). grid over C * T.
extern "C" __global__ void se_scale(float* x, const float* z, int C, int T) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)C * T) x[i] *= 1.f / (1.f + expf(-z[i / T]));
}

// Weighted statistics over time per channel: mean = sum_t w x, std = sqrt(max(sum_t w (x - mean)^2, eps)).
// w is [C][T] (attention weights) or null for the uniform 1 / T. out: mean[c], std[c]. grid C, block 256.
extern "C" __global__ void wstats(const float* x, const float* w, float* mean, float* std, int T, float eps) {
    int c = blockIdx.x;
    const float* xr = x + (long)c * T;
    const float* wr = w ? w + (long)c * T : nullptr;
    float s = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) s += (wr ? wr[t] : 1.f / T) * xr[t];
    float m = block_sum(s);
    float v = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) { float d = xr[t] - m; v += (wr ? wr[t] : 1.f / T) * d * d; }
    v = block_sum(v);
    if (threadIdx.x == 0) { mean[c] = m; std[c] = sqrtf(fmaxf(v, eps)); }
}

// Rows [C, 3C) of an [3C][T] buffer: mean[c] and std[c] repeated over time (the ASP attention input after x). grid over 2C * T.
extern "C" __global__ void rep_stats(float* out, const float* mean, const float* std, int C, int T) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2L * C * T) return;
    int r = i / T;
    out[(long)C * T + i] = r < C ? mean[r] : std[r - C];
}

// Softmax over time of every channel row in place. grid C, block 256.
extern "C" __global__ void softmax_t(float* x, int T) {
    float* r = x + (long)blockIdx.x * T;
    float m = -INFINITY;
    for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, r[t]);
    m = block_max(m);
    float s = 0.f;
    for (int t = threadIdx.x; t < T; t += blockDim.x) { float e = expf(r[t] - m); r[t] = e; s += e; }
    s = block_sum(s);
    float inv = 1.f / s;
    for (int t = threadIdx.x; t < T; t += blockDim.x) r[t] *= inv;
}

// Nearest codeword (squared euclidean distance, lowest index on ties) of every frame of x [D][T]; writes
// codes[t * cstride] and subtracts the codeword from x (the residual for the next codebook). grid T, block 256.
extern "C" __global__ void vq_nearest(float* x, const float* emb, int* codes, int cstride, int T, int D, int bins) {
    __shared__ float xs[512];
    __shared__ float bd[32];
    __shared__ int bi[32];
    int t = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) xs[d] = x[(long)d * T + t];
    __syncthreads();
    float best = INFINITY;
    int bix = 0x7fffffff;
    for (int e = threadIdx.x; e < bins; e += blockDim.x) {
        const float* er = emb + (long)e * D;
        float s = 0.f;
        for (int d = 0; d < D; d++) { float df = xs[d] - er[d]; s += df * df; }
        if (s < best || (s == best && e < bix)) { best = s; bix = e; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ob = __shfl_xor_sync(0xffffffff, best, o);
        int oi = __shfl_xor_sync(0xffffffff, bix, o);
        if (ob < best || (ob == best && oi < bix)) { best = ob; bix = oi; }
    }
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { bd[w] = best; bi[w] = bix; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int)(blockDim.x >> 5); i++)
            if (bd[i] < best || (bd[i] == best && bi[i] < bix)) { best = bd[i]; bix = bi[i]; }
        bi[0] = bix;
        codes[(long)t * cstride] = bix;
    }
    __syncthreads();
    int k = bi[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) x[(long)d * T + t] -= emb[(long)k * D + d];
}

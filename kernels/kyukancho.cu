// CUDA kernels for the Qwen3-TTS engine (the transformer kernels come from oumu). Storage is bf16, arithmetic fp32.
// Where PyTorch rounds an intermediate to bf16, the kernels round at the same point (rb), so the
// engine tracks the reference implementation to within accumulation-order noise.
//
// Every kernel reads positions and step counters from device memory, never from launch arguments,
// so one captured CUDA graph can be replayed for every decoding step.
#include <cuda_bf16.h>

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 b(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Sum over the block; blockDim.x must be a multiple of 32 and at most 1024.
__device__ float block_sum(float v) {
    __shared__ float part[32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) part[w] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = l < nw ? part[l] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ float block_max(float v) {
    __shared__ float part[32];
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) part[w] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = l < nw ? part[l] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// out = bf16(bf16(x * rsqrt(mean(x^2) + eps)) * w), one block per row.
extern "C" __global__ void rmsnorm(const bf16* x, const bf16* w, bf16* out, int dim, float eps) {
    const bf16* xr = x + (long)blockIdx.x * dim;
    bf16* yr = out + (long)blockIdx.x * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { float v = f(xr[i]); ss += v * v; }
    float r = rsqrtf(block_sum(ss) / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = b(rb(f(xr[i]) * r) * f(w[i]));
}

// res += d (bf16), then out = rmsnorm(res). One block per row.
extern "C" __global__ void add_rmsnorm(bf16* res, const bf16* d, const bf16* w, bf16* out, int dim, float eps) {
    bf16* xr = res + (long)blockIdx.x * dim;
    const bf16* dr = d + (long)blockIdx.x * dim;
    bf16* yr = out + (long)blockIdx.x * dim;
    float ss = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = rb(f(xr[i]) + f(dr[i]));
        xr[i] = b(v);
        ss += v * v;
    }
    float r = rsqrtf(block_sum(ss) / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = b(rb(f(xr[i]) * r) * f(w[i]));
}

// res += d elementwise (bf16).
extern "C" __global__ void add_inplace(bf16* res, const bf16* d, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) res[i] = b(f(res[i]) + f(d[i]));
}

// y[r, c] = bias[c] for an output whose rows are ld apart; the GEMM then accumulates with beta = 1,
// which rounds acc + bias once, like torch's addmm.
extern "C" __global__ void fill_bias(bf16* y, const bf16* bias, int rows, int n, int ld) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)rows * n) { int r = i / n, c = i % n; y[(long)r * ld + c] = bias[c]; }
}

extern "C" __global__ void silu_inplace(bf16* x, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float g = f(x[i]); x[i] = b(g / (1.f + __expf(-g))); }
}

// dst[r, 0..n) = src[r, 0..n) with independent row strides.
extern "C" __global__ void copy2d(const bf16* src, int lds, bf16* dst, int ldd, int rows, int n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long)rows * n) { int r = i / n, c = i % n; dst[(long)r * ldd + c] = src[(long)r * lds + c]; }
}

// gu = [gate | up] per row (2F wide) -> out = bf16(bf16(silu(gate)) * up)
extern "C" __global__ void silu_mul(const bf16* gu, bf16* out, int rows, int F) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * F) return;
    int r = i / F, c = i % F;
    float g = f(gu[(long)r * 2 * F + c]), u = f(gu[(long)r * 2 * F + F + c]);
    out[i] = b(rb(g / (1.f + __expf(-g))) * u);
}

// In-place rotary embedding on the q and k heads of a fused qkv buffer (row = [q nq x hd | k nk x hd | v nk x hd]).
// Position of row r: r % seq when seq > 0 (independent sequences of length seq), else pos[r] (decode, row = slot).
// bf16 cos/sin and bf16 products, rounded like PyTorch's q * cos + rotate_half(q) * sin on bf16 tensors.
extern "C" __global__ void rope(bf16* qkv, const float* cos_t, const float* sin_t, const int* pos, int rows,
                                int seq, int nq, int nk, int hd) {
    int r = blockIdx.x, h = blockIdx.y;
    if (h >= nq + nk || r >= rows) return;
    int p = seq > 0 ? r % seq : pos[r];
    int half = hd / 2;
    bf16* v = qkv + (long)r * (nq + 2 * nk) * hd + h * hd;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float c = cos_t[(long)p * half + i], s = sin_t[(long)p * half + i];
        float x1 = f(v[i]), x2 = f(v[i + half]);
        v[i] = b(rb(x1 * c) - rb(x2 * s));
        v[i + half] = b(rb(x2 * c) + rb(x1 * s));
    }
}

// Copy k and v of `rows` consecutive positions starting at pos[slot] (or at 0 when pos is null) of every slot
// into the per-layer cache [slots, nk, maxlen, hd]. qkv rows are [slot * rows + i].
extern "C" __global__ void kv_write(const bf16* qkv, bf16* kc, bf16* vc, const int* pos, int rows, int nq,
                                    int nk, int hd, int maxlen) {
    int i = blockIdx.x, s = blockIdx.y, h = blockIdx.z;
    int p = (pos ? pos[s] : 0) + i;
    const bf16* src = qkv + ((long)s * rows + i) * (nq + 2 * nk) * hd;
    long dst = (((long)s * nk + h) * maxlen + p) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        kc[dst + d] = src[(nq + h) * hd + d];
        vc[dst + d] = src[(nq + nk + h) * hd + d];
    }
}

// Decode attention, split over the sequence (flash-decoding). grid (slots, nq, splits), block 128.
// Each block handles positions [split * CH, split * CH + CH) up to pos[slot] and writes a partial (max, sum, out);
// attn_combine merges the partials. The grid is fixed so the launch can live in a CUDA graph.
#define ATT_CH 64
extern "C" __global__ void attn_decode(const bf16* qkv, const bf16* kc, const bf16* vc, float* part,
                                       const int* pos, int nq, int nk, int hd, int maxlen, float scale) {
    __shared__ float q[128];
    __shared__ float sc[ATT_CH];
    int s = blockIdx.x, h = blockIdx.y, sp = blockIdx.z, nsp = gridDim.z, kh = h / (nq / nk);
    int L = pos[s] + 1, j0 = sp * ATT_CH;
    float* pr = part + (((long)s * nq + h) * nsp + sp) * (hd + 2);
    if (j0 >= L) { if (threadIdx.x == 0) { pr[0] = -INFINITY; pr[1] = 0.f; } return; }
    int n = min(ATT_CH, L - j0);
    const bf16* qr = qkv + (long)s * (nq + 2 * nk) * hd + h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) q[d] = f(qr[d]);
    __syncthreads();
    const bf16* K = kc + (((long)s * nk + kh) * maxlen + j0) * hd;
    const bf16* V = vc + (((long)s * nk + kh) * maxlen + j0) * hd;
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int j = w; j < n; j += nw) {
        const __nv_bfloat162* k2 = (const __nv_bfloat162*)(K + (long)j * hd);
        float a = 0.f;
        for (int d = l; d < hd / 2; d += 32) { float2 kv = __bfloat1622float2(k2[d]); a += q[2 * d] * kv.x + q[2 * d + 1] * kv.y; }
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (l == 0) sc[j] = a * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = 0; j < n; j++) m = fmaxf(m, sc[j]);
    float sum = 0.f;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float a = 0.f;
        sum = 0.f;
        for (int j = 0; j < n; j++) { float e = __expf(sc[j] - m); sum += e; a += e * f(V[(long)j * hd + d]); }
        pr[2 + d] = a;
    }
    if (threadIdx.x == 0) { pr[0] = m; pr[1] = sum; }
}

// Merge the split partials of attn_decode. grid (slots, nq), block hd.
extern "C" __global__ void attn_combine(const float* part, bf16* out, int nq, int hd, int nsp) {
    int s = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* pr = part + ((long)s * nq + h) * nsp * (hd + 2);
    float m = -INFINITY;
    for (int i = 0; i < nsp; i++) m = fmaxf(m, pr[i * (hd + 2)]);
    float sum = 0.f, a = 0.f;
    for (int i = 0; i < nsp; i++) {
        float pm = pr[i * (hd + 2)];
        if (pm == -INFINITY) continue;
        float w = __expf(pm - m);
        sum += w * pr[i * (hd + 2) + 1];
        a += w * pr[i * (hd + 2) + 2 + d];
    }
    out[(long)s * nq * hd + h * hd + d] = b(a / sum);
}

// Skinny GEMM for decode-sized M: y[m, n] = x[m, :] . W[n, :] (+ y when beta), M <= MR.
// Each warp owns COLS output columns and streams their weight rows once with 16-byte loads;
// x is staged in shared memory in K chunks and reused by every column of the block.
template <int MR, int COLS, int KC>
__device__ __forceinline__ void gemv_body(const bf16* __restrict__ x, int ldx, const bf16* __restrict__ W, bf16* y,
                                          int ldy, int M, int N, int K, int beta) {
    extern __shared__ __align__(16) unsigned char smraw[];
    bf16* xs = (bf16*)smraw;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * COLS;
    float acc[COLS][MR];
#pragma unroll
    for (int c = 0; c < COLS; c++)
#pragma unroll
        for (int m = 0; m < MR; m++) acc[c][m] = 0.f;
    for (int k0 = 0; k0 < K; k0 += KC) {
        int kc = min(KC, K - k0);
        __syncthreads();
        for (int i = threadIdx.x; i < M * (kc / 8); i += blockDim.x) {
            int m = i / (kc / 8), j = i % (kc / 8);
            ((uint4*)(xs + m * KC))[j] = *(const uint4*)(x + (long)m * ldx + k0 + j * 8);
        }
        __syncthreads();
        for (int kk = lane * 8; kk < kc; kk += 256) {
            float w[COLS][8];
#pragma unroll
            for (int c = 0; c < COLS; c++) {
                if (n0 + c < N) {
                    uint4 u = __ldg((const uint4*)(W + (long)(n0 + c) * K + k0 + kk));
                    const __nv_bfloat162* p = (const __nv_bfloat162*)&u;
#pragma unroll
                    for (int j = 0; j < 4; j++) { float2 v = __bfloat1622float2(p[j]); w[c][2 * j] = v.x; w[c][2 * j + 1] = v.y; }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; j++) w[c][j] = 0.f;
                }
            }
#pragma unroll
            for (int m = 0; m < MR; m++) {
                if (m < M) {
                    uint4 u = *(const uint4*)(xs + m * KC + kk);
                    const __nv_bfloat162* p = (const __nv_bfloat162*)&u;
                    float xf[8];
#pragma unroll
                    for (int j = 0; j < 4; j++) { float2 v = __bfloat1622float2(p[j]); xf[2 * j] = v.x; xf[2 * j + 1] = v.y; }
#pragma unroll
                    for (int c = 0; c < COLS; c++)
#pragma unroll
                        for (int j = 0; j < 8; j++) acc[c][m] += w[c][j] * xf[j];
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < COLS; c++) {
#pragma unroll
        for (int m = 0; m < MR; m++) {
            float v = acc[c][m];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == (m & 31) && m < M && n0 + c < N) {
                bf16* yp = y + (long)m * ldy + n0 + c;
                *yp = b(beta ? v + f(*yp) : v);
            }
        }
    }
}

#define GEMV(MR, COLS, KC) \
    extern "C" __global__ void gemv_##MR(const bf16* x, int ldx, const bf16* W, bf16* y, int ldy, int M, int N, int K, int beta) { \
        gemv_body<MR, COLS, KC>(x, ldx, W, y, ldy, M, N, K, beta); }
GEMV(1, 4, 2048)
GEMV(2, 4, 2048)
GEMV(4, 4, 1024)
GEMV(8, 4, 1024)

// Attention within independent sequences of length seq held in a fused qkv buffer.
// grid (nseq * seq query rows, nq), block 128; causal masks future keys.
extern "C" __global__ void attn_full(const bf16* qkv, bf16* out, int seq, int causal, int nq, int nk, int hd,
                                     float scale) {
    extern __shared__ float sm[];
    float* q = sm;
    float* sc = sm + hd;
    int r = blockIdx.x, h = blockIdx.y, kh = h / (nq / nk);
    int s0 = r - r % seq, i = r % seq;
    int L = causal ? i + 1 : seq;
    int stride = (nq + 2 * nk) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) q[d] = f(qkv[(long)r * stride + h * hd + d]);
    __syncthreads();
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int j = w; j < L; j += nw) {
        const bf16* k = qkv + (long)(s0 + j) * stride + (nq + kh) * hd;
        float a = 0.f;
        for (int d = l; d < hd; d += 32) a += q[d] * f(k[d]);
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (l == 0) sc[j] = a * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = threadIdx.x; j < L; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = block_max(m);
    float sum = 0.f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) { float e = __expf(sc[j] - m); sc[j] = e; sum += e; }
    sum = block_sum(sum);
    __syncthreads();
    float inv = 1.f / sum;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float a = 0.f;
        for (int j = 0; j < L; j++) a += sc[j] * f(qkv[(long)(s0 + j) * stride + (nq + nk + kh) * hd + d]);
        out[(long)r * nq * hd + h * hd + d] = b(a * inv);
    }
}


// ---- Qwen3-TTS ----

// Per-head RMSNorm of the q and k heads of a fused qkv buffer (Qwen3's q_norm / k_norm), applied before rope.
// grid (rows, nq + nk), block hd (128).
extern "C" __global__ void qk_norm(bf16* qkv, const bf16* wq, const bf16* wk, int nq, int nk, int hd, float eps) {
    int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    bf16* v = qkv + (long)r * (nq + 2 * nk) * hd + h * hd;
    const bf16* w = h < nq ? wq : wk;
    float x = d < hd ? f(v[d]) : 0.f;
    float rr = rsqrtf(block_sum(x * x) / hd + eps);
    if (d < hd) v[d] = b(rb(x * rr) * f(w[d]));
}

// out[i, 0..H) (row stride ld) = table[ids[i * ids_stride], 0..H). grid n, block 256.
extern "C" __global__ void embed(bf16* out, int ld, const bf16* table, const int* ids, int ids_stride, int H) {
    int i = blockIdx.x;
    const bf16* src = table + (long)ids[(long)i * ids_stride] * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) out[(long)i * ld + c] = src[c];
}

// Code predictor input of a frame, two rows per slot: [talker hidden h[s] | embedding of the frame's first code].
// codes [B, maxf, 16], frame index *fstep. grid B, block 256.
extern "C" __global__ void pred_build(bf16* out, const bf16* h, const bf16* emb0, const int* codes, const int* fstep,
                                      int maxf, int H) {
    int s = blockIdx.x;
    int c0 = codes[((long)s * maxf + *fstep) * 16];
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        out[(2L * s) * H + c] = h[(long)s * H + c];
        out[(2L * s + 1) * H + c] = emb0[(long)c0 * H + c];
    }
}

// Embedding of code j of the current frame for every slot (input of predictor step j). grid B, block 256.
extern "C" __global__ void code_embed(bf16* out, const bf16* table, const int* codes, const int* fstep, int maxf, int j, int H) {
    int s = blockIdx.x;
    int c = codes[((long)s * maxf + *fstep) * 16 + j];
    for (int i = threadIdx.x; i < H; i += blockDim.x) out[(long)s * H + i] = table[(long)c * H + i];
}

// Next talker input: sum of the 16 code embeddings of the frame (fp32 sum, one rounding, like torch's bf16 sum),
// plus the frame's trailing text embedding (or tts_pad once the text is used up). tables: 16 device pointers.
// grid B, block 256.
extern "C" __global__ void frame_in(bf16* out, const unsigned long long* tables, const int* codes, const int* fstep, int maxf,
                                    const bf16* trailing, const int* ntrail, int maxtrail, const bf16* pad, int H) {
    int s = blockIdx.x, fr = *fstep;
    const int* cs = codes + ((long)s * maxf + fr) * 16;
    const bf16* t = fr < ntrail[s] ? trailing + ((long)s * maxtrail + fr) * H : pad;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        float a = 0.f;
        for (int j = 0; j < 16; j++) a += f(((const bf16*)tables[j])[(long)cs[j] * H + c]);
        out[(long)s * H + c] = b(rb(a) + f(t[c]));
    }
}

__device__ unsigned int mix32(unsigned int h) {
    h ^= h >> 16; h *= 0x7feb352d; h ^= h >> 15; h *= 0x846ca68b; h ^= h >> 16;
    return h;
}

// Pick the next code of every slot from logits [B, V] (bf16, row stride ldl), like transformers' generate:
// repetition penalty over the codes seen so far (hist [B, V], when given), suppressed ids [sup0, sup1) except eos,
// eos blocked while the token index tok_ix + *fstep < min_eos, then argmax (greedy) or temperature + top-k sampling
// (as TopKLogitsWarper, every score equal to the k-th one is kept too: bf16 logits often tie there) with a
// counter-based generator keyed by (seed, frame, salt). Writes out[s * out_stride + *fstep * fstride];
// with eos >= 0 records in stop[s] the frame count when the slot first picks eos. With force (verification), the
// code from force is taken instead and stats[s] gets [picks equal to it, picks, max gap, sum of gaps], the gap
// being our best logit minus the forced code's logit. grid B, block 1024.
#define MAXV 3072
#define MAXK 64
extern "C" __global__ void sample(const bf16* logits, int ldl, int V, unsigned char* hist, float penalty, int sup0, int sup1,
                                  int eos, int min_eos, int tok_ix, const int* fstep, int greedy, int topk, float temp,
                                  const unsigned int* seeds, unsigned int salt, int* out, int out_stride, int fstride, int* stop,
                                  const int* force, float* stats) {
    __shared__ float l[MAXV];
    __shared__ float kv[MAXK];
    __shared__ int ki[MAXK];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int nties;
    int s = blockIdx.x, fr = *fstep;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float x = f(logits[(long)s * ldl + v]);
        if (hist && hist[(long)s * V + v]) x = x < 0.f ? x * penalty : x / penalty;
        if (v >= sup0 && v < sup1 && v != eos) x = -INFINITY;
        if (v == eos && tok_ix + fr < min_eos) x = -INFINITY;
        l[v] = x;
    }
    __syncthreads();
    // verification: the reference code is written instead, and the agreement of our pick is counted
    long oi = (long)s * out_stride + (long)fr * fstride;
    float lf = force ? l[force[oi]] : 0.f;
    __syncthreads();
    int rounds = greedy ? 1 : min(topk, MAXK);
    for (int k = 0; k < rounds; k++) {
        // block argmax, lowest index on ties (torch.argmax / topk order)
        float m = -INFINITY;
        int mi = 0x7fffffff;
        for (int v = threadIdx.x; v < V; v += blockDim.x)
            if (l[v] > m || (l[v] == m && v < mi)) { m = l[v]; mi = v; }
        for (int o = 16; o > 0; o >>= 1) {
            float om = __shfl_xor_sync(0xffffffff, m, o);
            int oi = __shfl_xor_sync(0xffffffff, mi, o);
            if (om > m || (om == m && oi < mi)) { m = om; mi = oi; }
        }
        int w = threadIdx.x >> 5, ln = threadIdx.x & 31;
        if (ln == 0) { bv[w] = m; bi[w] = mi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int i = 1; i < (int)(blockDim.x >> 5); i++)
                if (bv[i] > m || (bv[i] == m && bi[i] < mi)) { m = bv[i]; mi = bi[i]; }
            kv[k] = m; ki[k] = mi;
            if (mi >= 0 && mi < V) l[mi] = -INFINITY;
        }
        __syncthreads();
    }
    // the scores left that tie with the k-th one (they were not taken only because of the lower index first)
    float thr = kv[rounds - 1];
    if (threadIdx.x == 0) nties = 0;
    __syncthreads();
    if (!greedy && thr != -INFINITY) {
        int c = 0;
        for (int v = threadIdx.x; v < V; v += blockDim.x) c += l[v] == thr;
        if (c) atomicAdd(&nties, c);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int tok = ki[0];
        if (!greedy) {
            float mx = kv[0] / temp, sum = 0.f, p[MAXK];
            for (int k = 0; k < rounds; k++) { p[k] = kv[k] == -INFINITY ? 0.f : __expf(kv[k] / temp - mx); sum += p[k]; }
            float pt = nties ? __expf(thr / temp - mx) : 0.f;
            unsigned int h = mix32(seeds[s] * 0x9E3779B9u ^ mix32((unsigned int)(tok_ix + fr) * 0x85EBCA6Bu + salt));
            float u = (h >> 8) * (1.f / 16777216.f) * (sum + nties * pt), c = 0.f;
            bool picked = false;
            for (int k = 0; k < rounds; k++) { c += p[k]; if (u < c) { tok = ki[k]; picked = true; break; } }
            if (!picked && nties) {  // the j-th remaining tie in index order
                int j = min((int)((u - c) / pt), nties - 1);
                for (int v = 0; v < V; v++)
                    if (l[v] == thr && j-- == 0) { tok = v; break; }
            }
        }
        if (force) {
            int ft = force[oi];
            float* st = stats + s * 4;
            st[0] += tok == ft; st[1] += 1.f; st[2] = fmaxf(st[2], kv[0] - lf); st[3] += kv[0] - lf;
            tok = ft;
        }
        out[oi] = tok;
        if (hist) hist[(long)s * V + tok] = 1;
        if (eos >= 0 && tok == eos && stop[s] < 0) stop[s] = tok_ix + fr;
    }
}

// End of a frame: every slot's talker position and the frame counter advance by one.
extern "C" __global__ void advance(int* pos, int* fstep, int B) {
    int s = threadIdx.x;
    if (s < B) pos[s] += 1;
    if (s == 0) *fstep += 1;
}
#include "codec.cu"

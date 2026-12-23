// ShbeebHash "turbo 9" for NVIDIA cards with int8 tensor cores (RTX 30/40/50, compute capability 8.0+).
//
// The earlier engine (turbo.cu, v6) multiplies one row of every guess, then hashes that row: the tensor cores
// idle while the integer units run SHA-256 and the other way round. Here every warp does both at once:
//   - It multiplies row r of 8 groups of 16 guesses by 128 columns of the job table (256 tensor instructions
//     per group), and in the same instruction stream each of its 32 lanes runs one SHA-256 block per group of
//     row r-1 for its own guess. 8 groups = 8 SHA blocks = one 512-byte row, so the two jobs come out even.
//   - The 128-column slice of the job table stays in shared memory for the whole launch, already in the order
//     the tensor instruction wants, so nothing is reloaded and no barrier is needed after the first one.
//   - Each guess's table is made straight in registers. The order of the 512 inner terms doesn't matter as long
//     as both tables agree, so it is chosen to make one SplitMix64 word exactly one lane's piece.
//   - Table values are (byte & 127) - 64. The -64 only adds a fixed number to each column (-64 x the column's
//     sum), so it goes into the starting value of the sums instead of into every byte.
//   - The order of the columns is chosen so each lane ends up with 16 neighbouring output bytes: one store.
//
// Table for a job, made by the launcher (see turbo9_tables.py):
//   B9[4 slices][16 steps][8 pairs][32 lanes] as uint4, then C9[4 slices][16 n][8] as int (starting values)
// Buffers: L[c * cn + n] = bytes 16c..16c+15 of one row of guess n, as 4 big-endian words.

typedef unsigned int uint;
typedef unsigned long long u64;
typedef unsigned char uchar;
#ifndef WPB
#define WPB 8                  // warps per block; the chunk must be a multiple of 128 * WPB * REPS guesses
#endif
#ifndef FRAGS
#define FRAGS 1                // groups of 16 guesses multiplied together: 2 halves the shared-memory reads, costs registers, gained nothing on a 5090
#endif
#ifndef REPS
#define REPS 2                 // passes per block: more of them per copy of the table into shared memory
#endif
#define SLICE_BYTES 65536
#define START_BYTES 512

__device__ __forceinline__ uint rotr(uint x, int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ uint bswap32(uint x) { return __byte_perm(x, 0, 0x0123); }
#define SHA_KS 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, \
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, \
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, \
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, \
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, \
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, \
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, \
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2

struct Sha { uint a, b, c, d, e, f, g, h; };

__device__ __forceinline__ Sha sha_start() {
    Sha s = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    return s;
}
// round i (a constant once the loops are unrolled); w is the rolling schedule
__device__ __forceinline__ void sha_round(Sha &s, uint *w, const int i) {
    const uint K[64] = {SHA_KS};
    if (i >= 16) {
        const uint x = w[(i + 1) & 15], y = w[(i + 14) & 15];
        w[i & 15] += (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) + w[(i + 9) & 15] + (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10));
    }
    const uint t = (s.h + K[i] + w[i & 15]) + (rotr(s.e, 6) ^ rotr(s.e, 11) ^ rotr(s.e, 25)) + ((s.e & s.f) ^ (~s.e & s.g));
    const uint u = (rotr(s.a, 2) ^ rotr(s.a, 13) ^ rotr(s.a, 22)) + ((s.a & s.b) ^ (s.a & s.c) ^ (s.b & s.c));
    s.h = s.g; s.g = s.f; s.f = s.e; s.e = s.d + t; s.d = s.c; s.c = s.b; s.b = s.a; s.a = t + u;
}
__device__ __forceinline__ void sha_add(Sha &s, const Sha &o) {
    s.a += o.a; s.b += o.b; s.c += o.c; s.d += o.d; s.e += o.e; s.f += o.f; s.g += o.g; s.h += o.h;
}
__device__ __forceinline__ void sha_block(Sha &s, uint *w) {
    const Sha o = s;
    #pragma unroll
    for (int i = 0; i < 64; i++) sha_round(s, w, i);
    sha_add(s, o);
}
__device__ __forceinline__ Sha sha_32(const Sha &m) {   // SHA-256 of a 32-byte hash
    uint w[16] = {m.a, m.b, m.c, m.d, m.e, m.f, m.g, m.h, 0x80000000, 0, 0, 0, 0, 0, 0, 256};
    Sha s = sha_start(); sha_block(s, w); return s;
}
__device__ __forceinline__ void header(const uchar *prefix, uint nonce, uint *w) {
    #pragma unroll
    for (int i = 0; i < 19; i++)
        w[i] = ((uint)prefix[4 * i] << 24) | ((uint)prefix[4 * i + 1] << 16) | ((uint)prefix[4 * i + 2] << 8) | prefix[4 * i + 3];
    w[19] = bswap32(nonce);
}

// seeds: SHA256d(header) folded to 64 bits, plus the starting SHA state of the guess
extern "C" __global__ void seeds9(const uchar *prefix, uint start, u64 *seeds, uint *state, uint cn) {
    const uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= cn) return;
    uint h[20], w[16];
    header(prefix, start + n, h);
    Sha s = sha_start();
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = h[i];
    sha_block(s, w);
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = i < 4 ? h[16 + i] : 0;
    w[4] = 0x80000000; w[15] = 640;
    sha_block(s, w);
    s = sha_32(s);
    const u64 a = ((u64)bswap32(s.b) << 32) | bswap32(s.a), b = ((u64)bswap32(s.d) << 32) | bswap32(s.c);
    const u64 c = ((u64)bswap32(s.f) << 32) | bswap32(s.e), d = ((u64)bswap32(s.h) << 32) | bswap32(s.g);
    seeds[n] = a ^ b ^ c ^ d;
    s = sha_start();
    const uint v[8] = {s.a, s.b, s.c, s.d, s.e, s.f, s.g, s.h};
    #pragma unroll
    for (int j = 0; j < 8; j++) state[(size_t)j * cn + n] = v[j];
}

// 8 table values (byte & 127), z = seed + (word + 1) * golden
__device__ __forceinline__ u64 mix(u64 z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (z ^ (z >> 31)) & 0x7F7F7F7F7F7F7F7FULL;
}

#ifndef ON_CPU
// 16 rows x 8 columns += 16 x 32 bytes * 32 x 8 bytes. Not volatile: the compiler may slide SHA work around it.
__device__ __forceinline__ void mma_s8(int *c, const uint *a, uint b0, uint b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ uint pack(int a, int b, int c, int d) {  // four low bytes, first one highest
    return __byte_perm(__byte_perm(d, c, 0x0040), __byte_perm(b, a, 0x0040), 0x5410);
}

// One pass over a chunk of cn guesses: multiply row grow of the chunk behind `seeds` into Lout (grow < 32), and
// hash one row of the chunk behind `state` from Lin (if dohash). grid = cn / (32 * WPB * REPS), block = 32 * WPB,
// dynamic shared memory = SLICE_BYTES + START_BYTES.
extern "C" __global__ void __launch_bounds__(32 * WPB, 1)
fuse9(const u64 *__restrict__ seeds, const uint4 *__restrict__ B9, const int *__restrict__ C9, uint4 *__restrict__ Lout,
      const uint4 *__restrict__ Lin, uint *__restrict__ state, uint cn, uint grow, uint dohash) {
    extern __shared__ __align__(16) uchar sm[];
    uint4 *Bs = (uint4 *)sm; int *Cs = (int *)(sm + SLICE_BYTES);
    const uint tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint slice = blockIdx.x & 3;
    #pragma unroll 4
    for (uint i = tid; i < SLICE_BYTES / 16; i += 32 * WPB) Bs[i] = B9[slice * (SLICE_BYTES / 16) + i];
    for (uint i = tid; i < START_BYTES / 4; i += 32 * WPB) Cs[i] = C9[slice * (START_BYTES / 4) + i];
    __syncthreads();

    #pragma unroll 1
    for (uint rep = 0; rep < REPS; rep++) {
    const uint me = ((blockIdx.x * REPS + rep) * WPB + warp) * 32 + lane;      // the guess this lane hashes
    const uint first = (((blockIdx.x >> 2) * REPS + rep) * WPB + warp) * 128;      // the first of the 128 guesses this warp multiplies
    Sha s;
    s.a = state[me]; s.b = state[(size_t)cn + me]; s.c = state[(size_t)2 * cn + me]; s.d = state[(size_t)3 * cn + me];
    s.e = state[(size_t)4 * cn + me]; s.f = state[(size_t)5 * cn + me]; s.g = state[(size_t)6 * cn + me]; s.h = state[(size_t)7 * cn + me];

    #pragma unroll 1
    for (uint grp = 0; grp < 8; grp += FRAGS) {
        uint w[16];
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint4 v = Lin[(size_t)(grp * 4 + q) * cn + me];
            w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
        }
        Sha o = s;
        const uint n0 = first + grp * 16 + g;
        const u64 golden = 0x9E3779B97F4A7C15ULL, skip = golden * (u64)(grow * 64 + t + 1);
        u64 z[2 * FRAGS];
        #pragma unroll
        for (int i = 0; i < 2 * FRAGS; i++) z[i] = seeds[n0 + 8 * i] + skip;
        int acc[FRAGS][16][4];
        #pragma unroll
        for (int ni = 0; ni < 16; ni++) {
            const int c0 = Cs[ni * 8 + 2 * t], c1 = Cs[ni * 8 + 2 * t + 1];
            #pragma unroll
            for (int f = 0; f < FRAGS; f++) { acc[f][ni][0] = acc[f][ni][2] = c0; acc[f][ni][1] = acc[f][ni][3] = c1; }
        }
        #pragma unroll
        for (int k = 0; k < 16; k++) {                              // 32 inner terms and 4 SHA rounds per group and step
            if (FRAGS == 2 && k == 8) {                             // the second of this step's two SHA blocks
                sha_add(s, o); o = s;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const uint4 v = Lin[(size_t)(grp * 4 + 4 + q) * cn + me];
                    w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
                }
            }
            uint a[FRAGS][4];
            #pragma unroll
            for (int f = 0; f < FRAGS; f++) {
                const u64 x = mix(z[2 * f]), y = mix(z[2 * f + 1]);
                z[2 * f] += 4 * golden; z[2 * f + 1] += 4 * golden;
                a[f][0] = (uint)x; a[f][1] = (uint)y; a[f][2] = (uint)(x >> 32); a[f][3] = (uint)(y >> 32);
            }
            #pragma unroll
            for (int np = 0; np < 8; np++) {
                const uint4 b = Bs[(k * 8 + np) * 32 + lane];
                #pragma unroll
                for (int f = 0; f < FRAGS; f++) mma_s8(acc[f][2 * np], a[f], b.x, b.y);
                if (FRAGS == 2) sha_round(s, w, (8 * k + np) & 63);
                else if (np & 1) sha_round(s, w, 4 * k + (np >> 1));
                #pragma unroll
                for (int f = 0; f < FRAGS; f++) mma_s8(acc[f][2 * np + 1], a[f], b.z, b.w);
            }
        }
        sha_add(s, o);
        if (grow < 32) {
            #pragma unroll
            for (int f = 0; f < FRAGS; f++)
                #pragma unroll
                for (int half = 0; half < 2; half++)
                    #pragma unroll
                    for (int r = 0; r < 4; r += 2) {
                        uint v[4];
                        #pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const int ni = half * 8 + 2 * q;
                            v[q] = pack(acc[f][ni][r], acc[f][ni][r + 1], acc[f][ni + 1][r], acc[f][ni + 1][r + 1]);
                        }
                        Lout[(size_t)(slice * 8 + half * 4 + t) * cn + n0 + 16 * f + 4 * r] = make_uint4(v[0], v[1], v[2], v[3]);
                    }
        }
    }
    if (dohash) {
        state[me] = s.a; state[(size_t)cn + me] = s.b; state[(size_t)2 * cn + me] = s.c; state[(size_t)3 * cn + me] = s.d;
        state[(size_t)4 * cn + me] = s.e; state[(size_t)5 * cn + me] = s.f; state[(size_t)6 * cn + me] = s.g; state[(size_t)7 * cn + me] = s.h;
    }
    }
}

// The guess's proof of work from the state behind its last row: the padding block, then SHA256d(header || digest).
__device__ __forceinline__ void finish(const uchar *prefix, uint nonce, const uint *state, uint cn, uint n, uint *r) {
    Sha d;
    d.a = state[n]; d.b = state[(size_t)cn + n]; d.c = state[(size_t)2 * cn + n]; d.d = state[(size_t)3 * cn + n];
    d.e = state[(size_t)4 * cn + n]; d.f = state[(size_t)5 * cn + n]; d.g = state[(size_t)6 * cn + n]; d.h = state[(size_t)7 * cn + n];
    uint pad[16] = {0x80000000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16384 * 8};
    sha_block(d, pad);
    uint h[20], w[16];
    header(prefix, nonce, h);
    Sha s = sha_start();
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = h[i];
    sha_block(s, w);
    uint last[16] = {h[16], h[17], h[18], h[19], d.a, d.b, d.c, d.d, d.e, d.f, d.g, d.h, 0x80000000, 0, 0, 112 * 8};
    sha_block(s, last);
    s = sha_32(s);
    r[0] = bswap32(s.a); r[1] = bswap32(s.b); r[2] = bswap32(s.c); r[3] = bswap32(s.d);
    r[4] = bswap32(s.e); r[5] = bswap32(s.f); r[6] = bswap32(s.g); r[7] = bswap32(s.h);
}

// final9: checks the hashes against the target. off: the chunk's place in the batch; only the first `count`
// guesses of the chunk count. found: 1 + lowest winner (starts at 0xffffffff).
extern "C" __global__ void final9(const uchar *prefix, uint start, const uint *state, const uint *target, uint *found,
                                  uint *hashes, uint keep, uint cn, uint count, uint off) {
    const uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    uint r[8];
    finish(prefix, start + n, state, cn, n, r);
    if (keep)
        for (int i = 0; i < 8; i++) hashes[(size_t)(off + n) * 8 + i] = r[i];
    int below = 1;                                                  // little-endian numbers: word 7 is the highest
    for (int i = 7; i >= 0; i--) if (r[i] != target[i]) { below = r[i] < target[i]; break; }
    if (below) atomicMin(found, off + n + 1);
}

// list9: every guess whose highest 32 bits are at most `top`: hits[0] = how many, then up to `room` nonces.
extern "C" __global__ void list9(const uchar *prefix, uint start, const uint *state, uint *hits, uint room, uint top,
                                 uint cn, uint count) {
    const uint n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    uint r[8];
    finish(prefix, start + n, state, cn, n, r);
    if (r[7] <= top) {
        const uint i = atomicAdd(hits, 1u);
        if (i < room) hits[1 + i] = start + n;
    }
}

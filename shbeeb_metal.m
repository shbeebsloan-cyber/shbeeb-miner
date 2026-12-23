// Shbeeb Coin on Apple graphics: a small C library around turbo.metal, called from Python with ctypes.
// Build: ./build.sh   (needs only Apple's command line tools; the kernels are compiled when the miner starts)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

enum { SEEDS, EXPAND, GEMM, FINISH, KERNELS };
typedef struct {
    void *dev, *queue, *pso[KERNELS], *prefix, *B;
    void *seeds[2], *A[2], *L[2], *found[2], *hashes[2], *target[2];
    uint32_t chunk, rows, cols, awords, bwords; double t[KERNELS]; int timing; char err[512], name[128];
} Miner;
#define O(p) ((__bridge id)(p))
static void *keep(id x) { return (void *)CFBridgingRetain(x); }

int sm_cards(char *out, int size) { // one name per line
    @autoreleasepool {
        NSMutableArray *n = [NSMutableArray array];
        for (id<MTLDevice> d in MTLCopyAllDevices()) if ([d supportsFamily:MTLGPUFamilyApple7]) [n addObject:d.name];
        strlcpy(out, [n componentsJoinedByString:@"\n"].UTF8String, size); return (int)n.count;
    }
}
void sm_close(Miner *m) {
    if (!m) return; void **p[] = {&m->dev, &m->queue, &m->prefix, &m->B};
    for (int i = 0; i < 4; i++) if (*p[i]) CFRelease(*p[i]);
    for (int i = 0; i < KERNELS; i++) if (m->pso[i]) CFRelease(m->pso[i]);
    for (int i = 0; i < 2; i++) { void *q[] = {m->seeds[i], m->A[i], m->L[i], m->found[i], m->hashes[i], m->target[i]}; for (int j = 0; j < 6; j++) if (q[j]) CFRelease(q[j]); }
    free(m);
}
// The kernel file says how big its tables are: "// tables A <halves per guess> B <halves> tile <rows> <cols> threads <n>"
Miner *sm_open(int index, const char *source, uint32_t chunk, uint32_t a_halves, uint32_t b_halves, uint32_t rows, uint32_t cols) {
    @autoreleasepool {
        Miner *m = calloc(1, sizeof *m); m->chunk = chunk; m->rows = rows; m->cols = cols; m->bwords = b_halves; NSError *e = nil; int k = 0; id<MTLDevice> dev = nil;
        for (id<MTLDevice> d in MTLCopyAllDevices()) if ([d supportsFamily:MTLGPUFamilyApple7] && k++ == index) dev = d;
        if (!dev) { strlcpy(m->err, "no Apple graphics found", sizeof m->err); return m; }
        strlcpy(m->name, dev.name.UTF8String, sizeof m->name);
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(source) options:[MTLCompileOptions new] error:&e];
        if (!lib) { strlcpy(m->err, e.localizedDescription.UTF8String, sizeof m->err); return m; }
        NSArray *names = @[@"seeds", @"expand", @"gemm", @"finish"];
        for (int i = 0; i < KERNELS; i++) {
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:names[i]] error:&e];
            if (!p) { snprintf(m->err, sizeof m->err, "%s: %s", [names[i] UTF8String], e.localizedDescription.UTF8String); return m; }
            m->pso[i] = keep(p);
        }
        id<MTLBuffer> (^buf)(NSUInteger, bool) = ^(NSUInteger n, bool shared) { return [dev newBufferWithLength:n options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate]; };
        m->dev = keep(dev); m->queue = keep([dev newCommandQueue]); m->prefix = keep(buf(80, true)); m->B = keep(buf(2ul * b_halves, true));
        for (int i = 0; i < 2; i++) { m->seeds[i] = keep(buf(8ul * chunk, false)); m->A[i] = keep(buf(2ul * a_halves * chunk, false)); m->L[i] = keep(buf(16384ul * chunk, false)); m->found[i] = keep(buf(4, true)); m->hashes[i] = keep(buf(32ul * chunk, true)); m->target[i] = keep(buf(32, true)); }
        return m;
    }
}
const char *sm_error(Miner *m) { return m->err; }
const char *sm_name(Miner *m) { return m->name; }
void sm_timing(Miner *m, int on, double *out) { m->timing = on; if (out) memcpy(out, m->t, sizeof m->t); memset(m->t, 0, sizeof m->t); }
void sm_job(Miner *m, const uint8_t *prefix, const void *B) { memcpy([O(m->prefix) contents], prefix, 76); memcpy([O(m->B) contents], B, 2ul * m->bwords); }

static id<MTLCommandBuffer> batch(Miner *m, int i, uint32_t start, uint32_t n, uint32_t keepAll) {
    id<MTLCommandBuffer> cb = nil;
    for (int k = 0; k < KERNELS; k++) {
        if (!cb || m->timing) cb = [O(m->queue) commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder]; [e setComputePipelineState:O(m->pso[k])]; NSUInteger w = 64;
        #define BUF(b, at) [e setBuffer:O(b) offset:0 atIndex:at]
        #define NUM(v, at) [e setBytes:&v length:4 atIndex:at]
        if (k == SEEDS) { BUF(m->prefix, 0); NUM(start, 1); BUF(m->seeds[i], 2); NUM(n, 3); [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)]; }
        if (k == EXPAND) { BUF(m->seeds[i], 0); BUF(m->A[i], 1); NUM(n, 2); [e dispatchThreads:MTLSizeMake(n * 2048ul, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }
        if (k == GEMM) { BUF(m->A[i], 0); BUF(m->B, 1); BUF(m->L[i], 2); NUM(n, 3); [e dispatchThreadgroups:MTLSizeMake(512 / m->cols, (n * 32 + m->rows - 1) / m->rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; }
        if (k == FINISH) { BUF(m->prefix, 0); NUM(start, 1); BUF(m->L[i], 2); BUF(m->target[i], 3); BUF(m->found[i], 4); BUF(m->hashes[i], 5); NUM(keepAll, 6); NUM(n, 7); [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)]; }
        [e endEncoding];
        if (m->timing) { [cb commit]; [cb waitUntilCompleted]; m->t[k] += cb.GPUEndTime - cb.GPUStartTime; }
    }
    if (!m->timing) [cb commit]; return cb;
}
// Tries `count` guesses from `start`, two chunks in flight. Returns 1 + the lowest winner's offset, 0 for none,
// or -1 for a graphics error. With `hashes`, every hash is written out too (self-test).
int64_t sm_run(Miner *m, uint32_t start, uint32_t count, const uint8_t *target, uint8_t *hashes) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb[2] = {nil, nil}; uint32_t off[2] = {0, 0}, len[2] = {0, 0}; int64_t won = 0; int bad = 0, turn = 0;
        for (uint32_t o = 0; ; turn ^= 1) {
            int i = turn;
            if (cb[i]) {
                [cb[i] waitUntilCompleted]; if (cb[i].status == MTLCommandBufferStatusError) { bad = 1; strlcpy(m->err, cb[i].error.localizedDescription.UTF8String, sizeof m->err); }
                uint32_t f = *(uint32_t *)[O(m->found[i]) contents]; if (!bad && f != 0xffffffffu && (!won || off[i] + (int64_t)f < won)) won = off[i] + (int64_t)f;
                if (hashes) memcpy(hashes + 32ul * off[i], [O(m->hashes[i]) contents], 32ul * len[i]);
                cb[i] = nil;
            }
            if (o < count && !bad) {
                uint32_t n = MIN(m->chunk, count - o); memcpy([O(m->target[i]) contents], target, 32); *(uint32_t *)[O(m->found[i]) contents] = 0xffffffffu;
                off[i] = o; len[i] = n; cb[i] = batch(m, i, start + o, n, hashes != NULL); o += n;
            } else if (!cb[turn ^ 1]) break;
        }
        return bad ? -1 : won;
    }
}

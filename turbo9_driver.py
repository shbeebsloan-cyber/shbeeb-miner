"""Runs turbo9.cu through NVIDIA's own driver (ctypes, no CUDA toolkit needed once the code is compiled).

  python turbo9_driver.py --build 86,89,120     compile turbo9_smXX.cubin (needs pip's nvidia-cuda-nvrtc)
  python turbo9_driver.py --bench               self-test, then time this card
  python turbo9_driver.py --bench 8x43008 ...   the same for other shapes: warps x chunk [x groups x passes]
"""
import ctypes as c
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = c.c_void_p
SHARED = 65536 + 512          # fuse9's shared memory per block


def ok(code):
    if code:
        raise RuntimeError(f"CUDA driver error {code}")


def nvrtc():
    names = "nvrtc64_120_0.dll" if os.name == "nt" else "libnvrtc.so*"
    for base in [HERE] + [Path(p) for p in sys.path if p] + [Path("/usr/local/cuda/lib64")]:
        for pat in (names, f"nvidia/cuda_nvrtc/lib/{names}", f"nvidia/cuda_nvrtc/bin/{names}"):
            for hit in sorted(base.glob(pat)):
                if "builtins" not in hit.name:
                    if os.name == "nt":
                        os.add_dll_directory(str(hit.parent))
                    return c.CDLL(str(hit))
    raise RuntimeError("NVRTC not found: pip install nvidia-cuda-nvrtc-cu12")


def compile_cubin(arch, wpb=8, frags=1, reps=2):
    nv, prog, n = nvrtc(), P(), c.c_size_t()
    if nv.nvrtcCreateProgram(c.byref(prog), (HERE / "turbo9.cu").read_bytes(), b"turbo9.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    opts = [f"--gpu-architecture=sm_{arch}".encode(), f"-DWPB={wpb}".encode(), f"-DFRAGS={frags}".encode(), f"-DREPS={reps}".encode()] + os.environ.get("T9_OPTS", "").encode().split()
    r = nv.nvrtcCompileProgram(prog, len(opts), (c.c_char_p * len(opts))(*opts))
    nv.nvrtcGetProgramLogSize(prog, c.byref(n))
    log = c.create_string_buffer(n.value)
    nv.nvrtcGetProgramLog(prog, log)
    if r:
        raise RuntimeError(log.value.decode(errors="replace"))
    nv.nvrtcGetCUBINSize(prog, c.byref(n))
    out = c.create_string_buffer(n.value)
    nv.nvrtcGetCUBIN(prog, out)
    return out.raw


class Turbo9:
    gpu_expand = True

    def __init__(self, device=0, wpb=8, chunk=None, batch=None, frags=1, reps=2):
        self.cu = cu = c.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        ok(cu.cuInit(0))
        name, ctx, major, minor = c.create_string_buffer(256), P(), c.c_int(), c.c_int()
        ok(cu.cuDeviceGetName(name, 256, device))
        ok(cu.cuDevicePrimaryCtxRetain(c.byref(ctx), device))
        ok(cu.cuCtxSetCurrent(ctx))
        ok(cu.cuDeviceComputeCapability(c.byref(major), c.byref(minor), device))
        self.name, self.arch, self.wpb = name.value.decode(), f"{major.value}{minor.value}", wpb
        self.reps, unit = reps, 128 * wpb * reps
        if chunk is None:                                                   # as many blocks as the card has cores
            cores = c.c_int()
            ok(cu.cuDeviceGetAttribute(c.byref(cores), 16, device))
            blocks = cores.value if cores.value >= 100 else cores.value * {0: 1, 2: 2}.get(cores.value % 4, 4)
            chunk = blocks // 4 * unit                                      # blocks come in fours, one per slice
        self.chunk = max(unit, chunk // unit * unit)
        self.batch = batch or self.chunk * max(1, 524288 // self.chunk)
        path = HERE / f"turbo9_sm{self.arch}.cubin"
        code = path.read_bytes() if path.exists() and (wpb, frags, reps) == (8, 1, 2) else compile_cubin(self.arch, wpb, frags, reps)
        self.mod, self.fn, self.mem = P(), {}, []
        ok(cu.cuModuleLoadData(c.byref(self.mod), c.c_char_p(code)))
        for f in ("seeds9", "fuse9", "final9"):
            self.fn[f] = P()
            ok(cu.cuModuleGetFunction(c.byref(self.fn[f]), self.mod, f.encode()))
        ok(cu.cuFuncSetAttribute(self.fn["fuse9"], 8, SHARED))              # allow more than 48 KB of shared memory
        cn = self.chunk
        self.prefix_mem, self.B9, self.C9, self.target, self.found = map(self.alloc, (76, 262144, 2048, 32, 4))
        self.hashes = None
        self.seeds, self.state, self.L = ([self.alloc(n) for _ in range(2)] for n in (8 * cn, 32 * cn, 512 * cn))
        self.prefix = None

    def alloc(self, n):
        p = P()
        ok(self.cu.cuMemAlloc_v2(c.byref(p), c.c_size_t(n)))
        self.mem.append(p)
        return p

    def close(self):
        self.cu.cuCtxSynchronize()
        for p in self.mem:
            self.cu.cuMemFree_v2(p)
        self.cu.cuModuleUnload(self.mod)

    def put(self, p, data):
        ok(self.cu.cuMemcpyHtoD_v2(p, c.c_char_p(data), c.c_size_t(len(data))))

    def set_template(self, prefix):
        import numpy as np
        import gpu_miner as gm
        from turbo9_tables import tables
        b = gm.expand_batch_int8(np.array([gm.seed64(gm.sha256d(prefix))], dtype=np.uint64), 512 * 512)
        b9, c9 = tables(np.asarray(b).reshape(512, 512))
        self.put(self.prefix_mem, prefix)
        self.put(self.B9, b9)
        self.put(self.C9, c9)
        self.prefix = prefix

    def launch(self, name, grid, block, *args):
        vals = [a if isinstance(a, P) else c.c_uint32(a & 0xFFFFFFFF) for a in args]
        params = (P * len(vals))(*(c.addressof(v) for v in vals))
        ok(self.cu.cuLaunchKernel(self.fn[name], grid, 1, 1, block, 1, 1, SHARED if name == "fuse9" else 0, None, params, None))

    def run(self, start, count, target, keep=False):
        """Returns 1 + the offset of the lowest winner, or 0."""
        cu, cn = self.cu, self.chunk
        self.put(self.target, target.to_bytes(32, "little"))
        ok(cu.cuMemsetD32_v2(self.found, c.c_uint32(0xFFFFFFFF), c.c_size_t(1)))
        if keep and self.hashes is None:
            self.hashes = self.alloc(32 * self.batch)
        chunks, grid, rows, n = -(-count // cn), cn // (32 * self.wpb * self.reps), -(-cn // 256), 0
        for ch in range(chunks + 1):                 # the last row of a chunk is hashed beside the next one's first
            i, more = ch & 1, ch < chunks
            if more:
                self.launch("seeds9", rows, 256, self.prefix_mem, start + ch * cn, self.seeds[i], self.state[i], cn)
            for row in range(32 if more else 1):
                hashing = self.state[i if row else i ^ 1]
                self.launch("fuse9", grid, 32 * self.wpb, self.seeds[i], self.B9, self.C9, self.L[n & 1], self.L[(n & 1) ^ 1],
                            hashing, cn, row if more else 32, int(bool(row or ch)))
                n += 1
                if not row and ch:
                    off = (ch - 1) * cn
                    self.launch("final9", rows, 256, self.prefix_mem, start + off, hashing, self.target, self.found,
                                self.hashes or P(), int(keep), cn, min(cn, count - off), off)
        hit = c.c_uint32()
        ok(cu.cuMemcpyDtoH_v2(c.byref(hit), self.found, c.c_size_t(4)))
        return 0 if hit.value == 0xFFFFFFFF else hit.value

    def search(self, prefix, start, count, target):
        if prefix != self.prefix:
            self.set_template(prefix)
        r = self.run(start, count, target)
        return prefix + ((start + r - 1) & 0xFFFFFFFF).to_bytes(4, "little") if r else None

    def self_test(self):
        """Hashes across a chunk edge and the end of the nonce range must equal the coin's own code."""
        from shbeebhash import pow_hash
        prefix, start, count = bytes(range(76)), 0xFFFFFF00, min(self.batch, self.chunk + 300)
        self.set_template(prefix)
        self.run(start, count, 0, True)
        out = c.create_string_buffer(32 * count)
        ok(self.cu.cuMemcpyDtoH_v2(out, self.hashes, c.c_size_t(len(out))))
        picks = {0, 1, 255, 256, self.chunk // 2, self.chunk - 1, self.chunk, count - 1} | set(range(5, count, max(1, count // 40)))
        for i in picks:
            if i < count and out.raw[32 * i:32 * i + 32] != pow_hash(prefix + ((start + i) & 0xFFFFFFFF).to_bytes(4, "little")):
                raise RuntimeError(f"turbo 9 self-test failed at {i}")


def main():
    if "--build" in sys.argv:
        for arch in sys.argv[sys.argv.index("--build") + 1].split(","):
            data = compile_cubin(arch)
            (HERE / f"turbo9_sm{arch}.cubin").write_bytes(data)
            print(arch, len(data), flush=True)
        return
    pick = sys.argv[sys.argv.index("--bench") + 1:] if "--bench" in sys.argv else []      # e.g. 12x32768 16x65536
    todo = [tuple(map(int, p.split("x"))) for p in pick] or [(8, None)]
    for w, chunk, *more in todo:
        try:
            h = Turbo9(0, w, chunk, None, *more)
            if h.batch < h.chunk + 300:
                h.batch = 2 * h.chunk
            if not os.environ.get("T9_OPTS"):
                h.self_test()
        except RuntimeError as e:
            print(f"{w} warps, chunk {chunk}: {e}", flush=True)
            continue
        h.run(0, h.batch, 0)
        t, n = time.time(), 0
        while time.time() - t < 4:
            h.run(n & 0xFFFFFFFF, h.batch, 0)
            n += h.batch
        rate = n / (time.time() - t)
        regs = c.c_int()
        h.cu.cuFuncGetAttribute(c.byref(regs), 4, h.fn["fuse9"])                    # registers per thread
        size = c.c_int()
        h.cu.cuFuncGetAttribute(c.byref(size), 0, h.fn["fuse9"])
        print(f"{h.name}: {w} warps x{(more or [1])}, chunk {h.chunk}: {rate:,.0f} guesses/s, hashes right, {regs.value} registers, {size.value} threads max", flush=True)
        h.close()


if __name__ == "__main__":
    main()

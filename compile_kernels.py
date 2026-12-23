"""Offline build step. The driver loads the same cubins on Windows and Linux."""
import ctypes, os, sys
from pathlib import Path
root=Path(sys.prefix)/('Lib/site-packages/nvidia/cuda_nvrtc/bin' if os.name=='nt' else f'lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/nvidia/cuda_nvrtc/lib')
if os.name=='nt':
    dll_dir=os.add_dll_directory(str(root))
    os.environ["PATH"]=str(root)+os.pathsep+os.environ["PATH"]
nv=ctypes.CDLL(str(next(root.glob('nvrtc64_120_0.dll' if os.name=='nt' else 'libnvrtc.so*'))))
def _nvrtc_cubin(src_text, arch):
    prog = ctypes.c_void_p()
    r = nv.nvrtcCreateProgram(ctypes.byref(prog), src_text.encode(), b"turbo.cu", 0, None, None)
    if r:
        raise RuntimeError(f"nvrtcCreateProgram error {r}")
    opts = [f"--gpu-architecture=sm_{arch}".encode(), b"-default-device"]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    r = nv.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t()
    nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetProgramLog(prog, log)
    if r:
        raise RuntimeError("NVRTC failed to compile turbo.cu:\n" + log.value.decode(errors="replace"))
    nv.nvrtcGetCUBINSize(prog, ctypes.byref(n))
    if not n.value:
        raise RuntimeError(f"this NVRTC cannot make code for sm_{arch}; it is too old for this card")
    buf = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetCUBIN(prog, buf)
    nv.nvrtcDestroyProgram(ctypes.byref(prog))
    return buf.raw
for arch in ('86','89','120'):
    data=_nvrtc_cubin(Path('turbo.cu').read_text(encoding='utf8'),arch)
    Path('sm'+arch+'.cubin').write_bytes(data)
    print(arch,len(data))

from turbo9_driver import compile_cubin
for arch in ('86','89','120'):
    data=compile_cubin(arch)
    Path('turbo9_sm'+arch+'.cubin').write_bytes(data)
    print('turbo 9',arch,len(data))

"""Minimal CUDA Driver API backend for the original Shbeeb Turbo v6 kernels."""
import ctypes as c
from pathlib import Path
import sys

Ptr=c.c_void_p
ref=c.byref

def check(code):
    if code:
        raise RuntimeError(f'CUDA driver error {code}')

def driver():
    lib=c.CDLL('nvcuda.dll' if sys.platform=='win32' else 'libcuda.so.1')
    check(lib.cuInit(0))
    return lib

def cards():
    if sys.platform=='darwin':return []
    try:
        lib=driver()
        count=c.c_int()
        check(lib.cuDeviceGetCount(ref(count)))
        result=[]
        for i in range(count.value):
            name=c.create_string_buffer(256)
            check(lib.cuDeviceGetName(name,256,i))
            result.append(name.value.decode())
        return result
    except (OSError,RuntimeError):
        return []

def make(batch,device_index):
    # Imports stay out of the device discovery process.
    import numpy as np
    import gpu_miner as gm
    from shbeebhash import N,K,M,seed64,sha256d,pow_hash
    cu=driver()
    class Turbo(gm.OpenCLHasher):
        def __init__(self):
            self.name=cards()[device_index]
            self.batch=batch
            self.chunk=32768
            self.context=Ptr()
            check(cu.cuDevicePrimaryCtxRetain(ref(self.context),device_index))
            check(cu.cuCtxSetCurrent(self.context))
            major,minor=c.c_int(),c.c_int()
            check(cu.cuDeviceComputeCapability(ref(major),ref(minor),device_index))
            path=Path(__file__).with_name(f'sm{major.value}{minor.value}.cubin')
            self.module=Ptr()
            check(cu.cuModuleLoadData(ref(self.module),c.c_char_p(path.read_bytes())))
            self.functions={}
            for name in ('seeds','gemm_v6','sha_v6'):
                fn=Ptr()
                check(cu.cuModuleGetFunction(ref(fn),self.module,name.encode()))
                self.functions[name]=fn
            def alloc(n):
                p=Ptr()
                check(cu.cuMemAlloc_v2(ref(p),c.c_size_t(n)))
                return p
            self.prefix_mem,self.bt,self.target,self.found,self.hashes=map(alloc,[76,K*M,32,4,batch*32])
            self.lanes=[]
            for _ in range(2):
                stream=Ptr()
                check(cu.cuStreamCreate(ref(stream),0))
                self.lanes.append((stream,alloc(8*self.chunk),alloc(self.chunk*M),alloc(32*self.chunk)))
        def set_template(self,prefix):
            self.prefix=prefix
            seeds=np.array([seed64(sha256d(prefix))],dtype=np.uint64)
            bt=gm.expand_batch_int8(seeds,K*M).reshape(K,M).T.tobytes()
            check(cu.cuMemcpyHtoD_v2(self.bt,c.c_char_p(bt),c.c_size_t(len(bt))))
            check(cu.cuMemcpyHtoD_v2(self.prefix_mem,c.c_char_p(prefix),c.c_size_t(76)))
        def launch(self,name,x,y,stream,*args):
            vals=[a if isinstance(a,Ptr) else c.c_uint32(a) for a in args]
            params=(Ptr*len(vals))(*(c.addressof(a) for a in vals))
            check(cu.cuLaunchKernel(self.functions[name],x,y,1,256,1,1,0,stream,params,None))
        def _run(self,start,count,target,keep):
            check(cu.cuMemcpyHtoD_v2(self.target,c.c_char_p(target.to_bytes(32,'little')),c.c_size_t(32)))
            check(cu.cuMemsetD32_v2(self.found,c.c_uint32(0xffffffff),c.c_size_t(1)))
            check(cu.cuCtxSynchronize())
            for j,off in enumerate(range(0,count,self.chunk)):
                s,seeds,low,state=self.lanes[j%2]
                n=min(self.chunk,count-off)
                st=(start+off)&0xffffffff
                blocks=(n+255)//256
                self.launch('seeds',blocks,1,s,self.prefix_mem,st,seeds,n)
                for row in range(N):
                    self.launch('gemm_v6',M//128,(n+127)//128,s,seeds,self.bt,low,n,row)
                    self.launch('sha_v6',blocks,1,s,self.prefix_mem,st,low,state,self.target,self.found,self.hashes,int(keep),n,off,row)
            check(cu.cuCtxSynchronize())
            hit=c.c_uint32()
            check(cu.cuMemcpyDtoH_v2(ref(hit),self.found,c.c_size_t(4)))
            return count,hit.value
        def pow_hashes(self,prefix,nonces):
            self.set_template(prefix)
            self._run(nonces[0],len(nonces),0,True)
            out=c.create_string_buffer(32*len(nonces))
            check(cu.cuMemcpyDtoH_v2(out,self.hashes,c.c_size_t(len(out))))
            data=out.raw
            return [data[i:i+32] for i in range(0,len(data),32)]
    h=Turbo()
    prefix=bytes(range(76))
    results=h.pow_hashes(prefix,range(h.chunk+128))
    for i in (0,1,32767,32768,32895):
        if results[i]!=pow_hash(prefix+i.to_bytes(4,'little')):
            raise RuntimeError('Super Miner v6 self-test failed')
    print('Super Miner v6 passed the dual-stream self-test',flush=True)
    return h

"""Turbo Metal for Macs with Apple silicon: turbo.metal through a small C library (shbeeb_metal.m)."""
import ctypes as c
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
P=c.c_void_p

def library():
    lib=c.CDLL(str(HERE/'libshbeebmetal.dylib'))
    lib.sm_cards.argtypes=[c.c_char_p,c.c_int]
    lib.sm_open.restype=P;lib.sm_open.argtypes=[c.c_int,c.c_char_p]+[c.c_uint32]*5
    lib.sm_error.restype=lib.sm_name.restype=c.c_char_p
    lib.sm_error.argtypes=lib.sm_name.argtypes=lib.sm_close.argtypes=[P]
    lib.sm_job.argtypes=[P,c.c_char_p,P]
    lib.sm_run.restype=c.c_int64;lib.sm_run.argtypes=[P,c.c_uint32,c.c_uint32,c.c_char_p,P]
    return lib

def cards():
    """Names of the Apple graphics chips this engine can use (M1 and newer)."""
    if sys.platform!='darwin':return []
    try:
        out=c.create_string_buffer(1024)
        n=library().sm_cards(out,1024)
        return out.value.decode().split('\n')[:n]
    except (OSError,AttributeError):
        return []

def make(batch,platform=None,device_index=0):
    import numpy as np
    import gpu_miner as gm
    from shbeebhash import N,K,M,pow_hash
    lib=library()
    class Metal:
        gpu_expand=True
        def __init__(self,chunk=2048):
            self.chunk,self.batch,self.prefix=chunk,batch,None
            self.m=lib.sm_open(device_index,(HERE/'turbo.metal').read_bytes(),chunk,N*K,K*M,64,64)
            self.check()
            self.name=lib.sm_name(self.m).decode()
        def check(self):
            error=lib.sm_error(self.m)
            if error: raise RuntimeError('Metal: '+error.decode(errors='replace'))
        def set_template(self,prefix):
            b=gm.expand_batch_int8(np.array([gm.seed64(gm.sha256d(prefix))],dtype=np.uint64),K*M)
            b=np.ascontiguousarray(np.asarray(b).reshape(-1),dtype=np.float16)
            lib.sm_job(self.m,prefix,b.ctypes.data)
            self.prefix=prefix
        def run(self,start,count,target,out=None):
            r=lib.sm_run(self.m,start&0xffffffff,count,target.to_bytes(32,'little'),out)
            if r<0: self.check()
            return r
        def search(self,prefix,start,count,target):
            if prefix!=self.prefix: self.set_template(prefix)
            r=self.run(start,count,target)
            return prefix+((start+r-1)&0xffffffff).to_bytes(4,'little') if r else None
        def pow_hashes(self,prefix,nonces):
            self.set_template(prefix)
            out=c.create_string_buffer(32*len(nonces))
            self.run(nonces[0],len(nonces),0,out)
            return [out.raw[i:i+32] for i in range(0,len(nonces)*32,32)]
    h=Metal()
    prefix=bytes(range(76))
    got=h.pow_hashes(prefix,range(1000,1000+h.chunk*2+6))
    for i in (0,1,2047,2048,2049,4095,4096,4101):
        if got[i]!=pow_hash(prefix+(1000+i).to_bytes(4,'little')):
            raise RuntimeError('Turbo Metal self-test failed')
    print('Turbo Metal passed the self-test',flush=True)
    return h

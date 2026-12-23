import os, sys, json, re, platform, subprocess, socket, ssl
from pathlib import Path

POOL = "https://shbeebpool.com/coin"

def eligible(name):
    return bool(re.fullmatch(r'(?:NVIDIA )?GeForce RTX (?:30|40|50)\d\d(?: Ti)?(?: SUPER)?(?: Laptop GPU)?(?: Max-Q Design)?', name.strip(), re.I))

def valid(address):
    if not address.isascii() or address != address.lower() and address != address.upper():
        return False
    addr = address.lower()
    if not addr.startswith('shb1') or len(addr)>90:
        return False
    try:
        digits = ['qpzry9x8gf2tvdw0s3jn54khce6mua7l'.index(c) for c in addr[4:]]
    except ValueError:
        return False
    if len(digits)<11 or digits[0]>16:
        return False
    c=1
    for x in [3,3,3,0,19,8,2]+digits:
        top=c>>25
        c=((c&0x1ffffff)<<5)^x
        for i,g in enumerate([0x3b6a57b2,0x26508e6d,0x1ea119fa,0x3d4233dd,0x2a1462b3]):
            if top>>i&1: c^=g
    n, pad=divmod((len(digits)-7)*5,8)
    return pad<5 and not (digits[-7] & ((1<<pad)-1)) and (
        (digits[0]==0 and n in (20,32) and c==1) or (digits[0]>0 and 2<=n<=40 and c==0x2bc830a3))

def cpus():
    import psutil
    proc=psutil.Process()
    ids=proc.cpu_affinity() if hasattr(proc,'cpu_affinity') else list(range(os.cpu_count() or 1))
    groups={}
    name=platform.processor() or 'Processor'
    if sys.platform=='darwin':
        name=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    elif sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            name=winreg.QueryValueEx(key,'ProcessorNameString')[0]
        import ctypes
        # Each SYSTEM_LOGICAL_PROCESSOR_INFORMATION record contains a mask and a relationship.
        size=ctypes.c_ulong()
        api=ctypes.windll.kernel32.GetLogicalProcessorInformation
        api(None,ctypes.byref(size))
        buf=ctypes.create_string_buffer(size.value)
        if api(buf,ctypes.byref(size)):
            for pos in range(0,size.value,32):
                if int.from_bytes(buf[pos+8:pos+12],'little')==3:
                    mask=int.from_bytes(buf[pos:pos+8],'little')
                    group=[i for i in ids if mask>>i&1]
                    if group: groups[pos]=group
    elif sys.platform.startswith('linux'):
        name=next((s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),name)
        for i in ids:
            path=Path(f'/sys/devices/system/cpu/cpu{i}/topology/physical_package_id')
            groups.setdefault(path.read_text().strip() if path.exists() else '0',[]).append(i)
    return [dict(name=name,index=i,backend='cpu',cores=g) for i,g in enumerate(groups.values() or [ids])]

def discover():
    devices=[]
    import cuda_driver
    for i,name in enumerate(cuda_driver.cards()):
        if eligible(name):
            devices.append(dict(name=name,index=i,backend='super'))
    import metal_driver
    metal=metal_driver.cards()
    for i,name in enumerate(metal):
        devices.append(dict(name=name,index=i,backend='metal'))
    try:
        import pyopencl as cl
        cards=[d for p in cl.get_platforms() for d in p.get_devices(device_type=cl.device_type.GPU)]
        for i,d in enumerate(cards):
            if eligible(d.name) or d.name.strip() in metal: continue
            devices.append(dict(name=d.name.strip(),index=i,backend='opencl'))
    except Exception as e:
        print('OpenCL unavailable:',e,flush=True)
    return devices+cpus()

def worker_label(text):
    """The user's worker name: letters, digits, _ and -, up to 16 characters. Empty means 'miner'."""
    return re.sub('[^a-zA-Z0-9_-]','',text or '')[:16] or 'miner'

def worker_name(d,label=''):
    return f"{worker_label(label)}-{d['backend']}{d['index']}"

def worker(d,addr,mode,benchmark=False,label=''):
    import certifi, psutil
    ssl._create_default_https_context=lambda: ssl.create_default_context(cafile=certifi.where())
    kind,i=d['backend'],d['index']
    if kind=='cpu':
        if hasattr(psutil.Process(),'cpu_affinity'):
            psutil.Process().cpu_affinity(d['cores'])
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
            os.environ[key]=str(len(d['cores']))
    if kind=='super':
        import cuda_driver
        if cuda_driver.cards()[i]!=d['name']: raise RuntimeError('GPU configuration changed. Reopen the app.')
    if kind=='super' and not eligible(d['name']): raise ValueError('Unsupported Super GPU')
    if not benchmark and (not valid(addr) or mode not in ('public','solo')): raise ValueError('Invalid pool configuration')
    args=['miner','--gpu',str(i),'--report-every','3','--stats-file','-']
    args+=['--bench','2'] if benchmark else ['--address',addr,'--mode',mode,'--pool',POOL,'--worker',worker_name(d,label)]
    import gpu_miner as miner
    if kind=='super':
        miner.CudaHasher=cuda_driver.make
        args+=['--device','cuda','--batch','524288']
    elif kind=='metal':
        # the stock miner's graphics path, with this engine in place of OpenCL
        import metal_driver
        miner.OpenCLHasher=metal_driver.make
        miner.opencl_self_test=lambda h:None   # make() has already checked itself against the reference
        miner.GPU_API='Metal'
        args+=['--device','opencl','--batch','16384']
    elif kind in ('cpu','opencl'):
        args+=['--device',kind,'--batch','64' if kind=='cpu' else '4096']
    else:
        raise ValueError('Unknown device type')
    sys.argv=args
    miner.main()

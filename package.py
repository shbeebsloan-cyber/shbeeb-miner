import sys, subprocess
p=[sys.executable,'-m','PyInstaller','--noconfirm','--windowed','--onedir','--name','Shbeeb Miner','--icon','icon.png','--collect-all','pyopencl','--exclude-module','torch','--exclude-module','cupy','--noupx']
files=['shbeebhash.cl','icon.png','LICENSE']
if sys.platform=='darwin':
    files+=['turbo.metal','libshbeebmetal.dylib']
else:
    files+=['sm86.cubin','sm89.cubin','sm120.cubin','turbo9_sm86.cubin','turbo9_sm89.cubin','turbo9_sm120.cubin']
for f in files:
    p+=['--add-data',f+':.']
subprocess.run(p+['main.py'],check=True)

import json,sys,subprocess,os,shutil
from pathlib import Path
binary=Path('dist/Shbeeb Miner')/('Shbeeb Miner.exe' if os.name=='nt' else 'Shbeeb Miner')
if sys.platform=='darwin':binary=Path('dist/Shbeeb Miner.app/Contents/MacOS/Shbeeb Miner')
def run(*args):
    r=subprocess.run([str(binary),*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=100)
    s=r.stdout.decode(errors='replace')
    print(s,flush=True)
    r.check_returncode()
    return s
devices=json.loads(next(line[8:] for line in run('--discover').splitlines() if line.startswith('DEVICES ')))
for d in devices:
    s=run('--benchmark',json.dumps(d),'0','public')
    assert 'self-test passed' in s and 'Shbeeb benchmark' in s
if os.name=='nt':
    archive=shutil.make_archive('Shbeeb-Miner-Windows-x64','zip','dist','Shbeeb Miner')
    print('ZIP bytes',os.stat(archive).st_size)

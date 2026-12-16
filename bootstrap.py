"""Create an isolated installation next to the launcher on first use."""
from pathlib import Path
import subprocess, sys, os, venv
base=Path(__file__).resolve().parent
os.chdir(base)
env=base/'.desktop-env'
exe=env/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
if not (env/'installed-v1').exists():
    if sys.version_info[:2] not in [(3,11),(3,12),(3,13)]:
        sys.exit('Install 64-bit Python 3.12 and run again.')
    venv.EnvBuilder(with_pip=True).create(env)
    def install(*args):
        subprocess.run([str(exe),'-m','pip','install','--no-cache-dir',*args],check=True)
    install('-r','requirements.txt')
    (env/'installed-v1').touch()
if '--build' in sys.argv:
    subprocess.run([str(exe),'-m','pip','install','pyinstaller>=6.16','pillow'],check=True)
    subprocess.run([str(exe),'package.py'],check=True)
else:
    subprocess.run([str(exe),'main.py'],check=True)

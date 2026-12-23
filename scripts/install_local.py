"""Install into task-owned directories with inherited Windows directory ACLs.

Python's Windows mkdir(mode=0o700) omits the restricted sandbox token from its
ACL. Retain inherited ACLs for directories created by this local installer.
TLS verification stays enabled (certifi rather than Windows credential APIs).
"""
import os
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[2]
allowed = [root / 'branch3-runtime-packages', root / 'branch3-cuda-packages', root / 'tmp-install']
mkdir = os.mkdir

def inherited_mkdir(path, mode=0o777, *, dir_fd=None):
    resolved = Path(path).resolve()
    if mode == 0o700 and any(resolved == p or p in resolved.parents for p in allowed):
        mode = 0o777
    return mkdir(path, mode, dir_fd=dir_fd)

os.mkdir = inherited_mkdir
allowed[-1].mkdir(exist_ok=True)
os.environ['TEMP'] = os.environ['TMP'] = str(allowed[-1])
sys.argv = ['pip', '--isolated', *sys.argv[1:], '--use-deprecated=legacy-certs',
            '--keyring-provider', 'disabled', '--disable-pip-version-check',
            '--no-cache-dir', '--timeout', '20', '--retries', '1']
runpy.run_module('pip', run_name='__main__')

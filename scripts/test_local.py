"""Run the unchanged test suite with inherited ACLs for task temp directories."""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
temp_root = Path(os.environ['TEMP']).resolve()
mkdir = os.mkdir

def inherited_mkdir(path, mode=0o777, *, dir_fd=None):
    resolved = Path(path).resolve()
    if mode == 0o700 and temp_root in resolved.parents:
        mode = 0o777
    return mkdir(path, mode, dir_fd=dir_fd)

os.mkdir = inherited_mkdir
suite = unittest.defaultTestLoader.discover('tests')
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)

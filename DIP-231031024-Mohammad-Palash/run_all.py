"""Shob folder-er script eksathe chalay (window na khule)."""
import os
import subprocess
import sys
from pathlib import Path

env = dict(os.environ, MPLBACKEND="Agg")
for script in sorted(Path(__file__).resolve().parent.glob("*_Work/*.py")):
    print("==", script.parent.name, flush=True)
    subprocess.run([sys.executable, str(script)], check=True, env=env)

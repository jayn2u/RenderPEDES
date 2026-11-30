"""Shared command runner for the paper's data preparation entry points."""

from pathlib import Path
import shlex
import subprocess
import sys


def run(*args: str | Path, stdout=None):
    command = [sys.executable, *map(str, args)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True, stdout=stdout)

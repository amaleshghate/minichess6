"""Shared helpers for play.py and train_overnight.py: locate/build the native engine, logging."""
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(ROOT, 'native')
IS_WINDOWS = platform.system() == 'Windows'
NO_WINDOW = 0x08000000 if IS_WINDOWS else 0  # CREATE_NO_WINDOW


def _works(exe):
    try:
        out = subprocess.run([exe, 'perft', '3'], capture_output=True, text=True, timeout=30,
                             creationflags=NO_WINDOW).stdout
        return 'perft 3 = 696' in out
    except Exception:
        return False


def find_engine():
    """Return the path of a working engine binary, building it on Linux/macOS if needed."""
    if IS_WINDOWS:
        for name in ('minichess6-avx2.exe', 'minichess6.exe'):
            exe = os.path.join(NATIVE, name)
            if os.path.exists(exe) and _works(exe):
                return exe
        raise SystemExit('The engine (native\\minichess6.exe) did not run on this computer.')
    exe = os.path.join(NATIVE, 'minichess6')
    if not (os.path.exists(exe) and _works(exe)):
        print('building the engine (needs g++ or clang++)...', flush=True)
        subprocess.run(['bash', os.path.join(NATIVE, 'build.sh')], check=True)
    if not _works(exe):
        raise SystemExit('could not build or run native/minichess6')
    return exe


def cpu_count():
    return os.cpu_count() or 2


def keep_awake(on=True):
    """Stop Windows from sleeping while training runs (no-op elsewhere)."""
    if not IS_WINDOWS:
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


class Log:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, msg):
        line = time.strftime('%H:%M:%S ') + msg
        print(line, flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')

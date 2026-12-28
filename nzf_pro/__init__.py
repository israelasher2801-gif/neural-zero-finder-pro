"""
NZF PRO SDK v117.0 — Interface Python Multi-OS (Linux/WSL2 libnzfpro.so & Windows nzfpro.dll, 0 % SciPy)
"""
import ctypes
import os
import platform
import sys

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

_BUILD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build"))
_LIB_NAME = "nzfpro.dll" if platform.system() == "Windows" else "libnzfpro.so"
_LIB_PATH = os.path.join(_BUILD_DIR, _LIB_NAME)
_LIB = ctypes.CDLL(_LIB_PATH)

_LIB.nzfpro_version.argtypes = []
_LIB.nzfpro_version.restype = ctypes.c_char_p
_LIB.nzfpro_kernel_count.argtypes = []
_LIB.nzfpro_kernel_count.restype = ctypes.c_int

def get_version() -> str:
    assert "scipy" not in sys.modules
    return _LIB.nzfpro_version().decode("utf-8")

def get_kernel_count() -> int:
    return int(_LIB.nzfpro_kernel_count())

def get_native_c_abi():
    assert "scipy" not in sys.modules
    return _LIB

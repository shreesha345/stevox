"""Load MSVC (vcvars64) environment into os.environ so torch.utils.cpp_extension can find cl.exe."""
import os, subprocess, glob

def ensure_msvc():
    if os.name != "nt":
        return
    from shutil import which
    if which("cl"):
        return
    cands = glob.glob(r"C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat")
    if not cands:
        raise RuntimeError("MSVC Build Tools not found (need 'Desktop development with C++').")
    out = subprocess.check_output(f'"{cands[0]}" >nul && set', shell=True, text=True, errors="ignore",
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ[k] = v

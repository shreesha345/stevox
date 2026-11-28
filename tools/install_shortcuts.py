r"""Create (or remove) stevox shortcuts: Start Menu "stevox" + "Stop stevox", and a Desktop "stevox".

    .venv\Scripts\python tools\install_shortcuts.py            # create
    .venv\Scripts\python tools\install_shortcuts.py --remove   # remove
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "stevox.exe"
ICO = ROOT / "assets" / "stevox.ico"
START = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "stevox"


def desktop() -> Path:
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                         capture_output=True, text=True, creationflags=0x08000000).stdout.strip()
    return Path(out or Path.home() / "Desktop")


def make(lnk: Path, args: str, desc: str):
    lnk.parent.mkdir(parents=True, exist_ok=True)
    ps = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}');"
          f"$s.TargetPath='{EXE}';$s.Arguments='{args}';$s.WorkingDirectory='{ROOT}';"
          f"$s.IconLocation='{ICO},0';$s.Description='{desc}';$s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, creationflags=0x08000000)
    print("created", lnk)


def main():
    links = [(START / "stevox.lnk", "", "Voice to clear instructions for coding agents"),
             (START / "Stop stevox.lnk", "--stop", "Stop the running stevox"),
             (desktop() / "stevox.lnk", "", "Voice to clear instructions for coding agents")]
    if "--remove" in sys.argv:
        for lnk, *_ in links:
            if lnk.exists():
                lnk.unlink()
                print("removed", lnk)
        if START.exists() and not any(START.iterdir()):
            START.rmdir()
        return
    if not EXE.exists():
        sys.exit("stevox.exe not found - run tools\\build_launcher.py first")
    for lnk, args, desc in links:
        make(lnk, args, desc)


if __name__ == "__main__":
    main()

r"""Build stevox.exe (native launcher with icon) in the project root (icon: assets/stevox.ico).

    .venv\Scripts\python tools\build_launcher.py
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image, ImageDraw

from stevox.runtime._msvc import ensure_msvc

SRC = ROOT / "tools" / "launcher"
OUT = SRC / "build"


def make_icon(path: Path):
    S = 256
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8, 8, S - 8, S - 8], radius=64, fill=(22, 30, 27, 255), outline=(47, 180, 124, 255), width=6)
    bars = [0.35, 0.7, 1.0, 0.55, 0.3]
    bw, gap = 22, 14
    x = (S - (len(bars) * bw + (len(bars) - 1) * gap)) // 2
    for b in bars:
        h = int(150 * b)
        d.rounded_rectangle([x, (S - h) // 2, x + bw, (S + h) // 2], radius=bw // 2, fill=(61, 220, 151, 255))
        x += bw + gap
    img.save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ico = ROOT / "assets" / "stevox.ico"
    make_icon(ico)
    (OUT / "launcher.rc").write_text(f'1 ICON "{ico.as_posix()}"\n', encoding="utf-8")
    ensure_msvc()
    def run(*a):
        r = subprocess.run(a, cwd=OUT, capture_output=True, text=True, creationflags=0x08000000)
        if r.returncode:
            sys.exit(r.stdout + r.stderr)
    run("rc", "/nologo", "/fo", "launcher.res", "launcher.rc")
    run("cl", "/nologo", "/O2", "/W3", "/DUNICODE", "/D_UNICODE", str(SRC / "launcher.c"), "launcher.res",
        "/Fe:" + str(ROOT / "stevox.exe"), "/link", "/SUBSYSTEM:WINDOWS", "user32.lib")
    print("built", ROOT / "stevox.exe")


if __name__ == "__main__":
    main()

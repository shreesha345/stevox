# Double-click / shortcut entry point (pythonw: no console window).
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stevox.desktop.app import main
sys.exit(main())

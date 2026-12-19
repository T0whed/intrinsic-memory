"""Write a self-contained Kaggle cell for one Round 2 phase.

Round 2 ran as Kaggle notebook versions v4-v7. Each version's code cell was
round2_runner.py with PHASE_NAME replaced by the phase name, wrapped in base64
so it pastes into a single cell intact.

Usage: python kaggle/make_cell.py v7 > cell_v7.txt
"""
import base64
import os
import sys

phase = sys.argv[1]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "round2_runner.py")).read()
src = src.replace("PHASE = PHASE_NAME", f"PHASE = {phase!r}")
print(f'import base64; exec(base64.b64decode("{base64.b64encode(src.encode()).decode()}").decode())', end="")

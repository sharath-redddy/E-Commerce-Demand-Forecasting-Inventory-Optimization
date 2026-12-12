"""Regenerate synthetic source data and all analytical exports."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    for script in ("generate_data.py", "forecast_inventory.py"):
        subprocess.run([sys.executable, str(ROOT / "Scripts" / script)], cwd=ROOT, check=True)

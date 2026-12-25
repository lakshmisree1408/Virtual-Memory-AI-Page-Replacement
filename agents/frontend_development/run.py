#!/usr/bin/env python3
"""Independent entry point for FRONTEND_DEVELOPMENT_AGENT."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agents"))
from development_common import execute
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit Streamlit structure and responsiveness without editing it")
    parser.add_argument("--root", type=Path, default=ROOT)
    raise SystemExit(execute("frontend", parser.parse_args().root))

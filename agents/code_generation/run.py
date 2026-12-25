#!/usr/bin/env python3
"""Independent entry point for CODE_GENERATION_AGENT."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "agents"))
from development_common import execute
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate and validate code in isolated staging only")
    parser.add_argument("--root", type=Path, default=ROOT)
    raise SystemExit(execute("codegen", parser.parse_args().root))

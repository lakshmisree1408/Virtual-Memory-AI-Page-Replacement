"""Command-line entry point; no model or browser server required."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pipeline import main
if __name__=='__main__':main()

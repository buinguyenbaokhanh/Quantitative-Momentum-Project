"""Legacy entry point. From the repository root, prefer python -m src."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.__main__ import main

    main()

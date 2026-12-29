"""Run the v3 audit and packer from the repository root."""
import sys
from src.data import main

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("STOP:", type(error).__name__, str(error), file=sys.stderr)
        sys.exit(1)

"""Entry point for ``streamlit run app.py`` and Streamlit Community Cloud. Prefer ``vssim app``."""

import sys
from pathlib import Path

try:
    from vssim.dashboard import main
except ModuleNotFoundError:  # a host that installed the dependencies but not the project
    sys.path.insert(0, str(Path(__file__).parent / "src"))
    from vssim.dashboard import main

if __name__ == "__main__":  # see vssim.dashboard: sweep workers import this file
    main()

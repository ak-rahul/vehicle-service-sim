"""Entry point for ``streamlit run app.py`` and Streamlit Community Cloud. Prefer ``vssim app``."""

from vssim.dashboard import main

if __name__ == "__main__":  # see vssim.dashboard: sweep workers import this file
    main()

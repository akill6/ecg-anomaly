"""Entry point of the PUBLIC site (e.g. Streamlit Community Cloud): the same app with the public
protections switched on. Locally use start.bat or ``streamlit run scripts/app.py``."""
import os
import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["ECG_PUBLIC"] = "1"
st.set_option("client.showErrorDetails", "none")          # visitors never see internal errors
runpy.run_path(str(ROOT / "scripts" / "app.py"), run_name="__main__")

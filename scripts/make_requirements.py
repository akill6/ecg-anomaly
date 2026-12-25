"""Write requirements.txt for the public site with exactly the versions installed here (the saved
detectors load only with the same scikit-learn).

    python scripts/make_requirements.py
"""
from importlib.metadata import version
from pathlib import Path

PACKAGES = ["numpy", "scipy", "pandas", "PyWavelets", "wfdb", "scikit-learn", "matplotlib", "streamlit"]

Path("requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in PACKAGES))
print(Path("requirements.txt").read_text())

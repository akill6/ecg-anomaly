"""Assemble the folder that is deployed to Vercel: only what the public API needs.

    python scripts/make_vercel.py          # writes vercel_app/
    cd vercel_app
    npx vercel --prod

The library versions of THIS computer are pinned, so the saved detectors load on the server.
The folder holds no data of users, no keys and no tests.
"""

from __future__ import annotations

import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "vercel_app"
PINNED = ("numpy", "scipy", "pandas", "scikit-learn", "PyWavelets", "matplotlib")
WEB = ("fastapi>=0.117.1", "python-multipart>=0.0.9")

def portable_copy(source: Path, target: Path) -> None:
    """The same detector without pyarrow inside: pandas keeps text in pyarrow when it is installed
    (Streamlit installs it), and that library alone would not fit on the server."""
    sys.path.insert(0, str(ROOT / "src"))
    import pandas as pd

    from ecg_anomaly.demo.store import load_detector, save_detector

    det = load_detector(source)
    det.sweep = pd.DataFrame({str(c): det.sweep[c].to_numpy() for c in det.sweep.columns},
                             index=det.sweep.index.to_numpy())
    det.sweep.columns = pd.Index([str(c) for c in det.sweep.columns], dtype=object)
    det.cols = [str(c) for c in det.cols]
    save_detector(det, target, note="copy for the web deploy")


ENTRY = '''"""Entry point for Vercel (made by scripts/make_vercel.py, do not edit)."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
os.environ.setdefault("ECG_MODELS", str(HERE / "models"))
os.environ.setdefault("ECG_DEMO_DATA", str(HERE / "demo_data"))
os.environ.setdefault("ECG_MAX_MB", "4")          # Vercel takes requests up to 4.5 MB
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")   # the only writable place there

from ecg_anomaly.web.api import app  # noqa: E402,F401
'''


def build(out: Path = OUT, models: Path = ROOT / "models") -> Path:
    found = sorted(models.glob("detector_*.pkl"))
    if not found:
        raise SystemExit(f"No detector files in {models}: run scripts/build_detector.py first.")
    out.mkdir(exist_ok=True)
    for old in ("src", "models"):                  # .vercel (the link to the project) is kept
        if (out / old).is_dir():
            shutil.rmtree(out / old)
    shutil.copytree(ROOT / "src" / "ecg_anomaly", out / "src" / "ecg_anomaly",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "models").mkdir()
    deep = models / "detector_deep.npz"
    for f in found:
        portable_copy(f, out / "models" / f.name)
    if deep.exists():
        shutil.copy2(deep, out / "models" / deep.name)
    if (ROOT / "demo_data" / "index.json").exists():          # the demo recordings offered on the page
        shutil.copytree(ROOT / "demo_data", out / "demo_data", dirs_exist_ok=True)
    for f in ("LICENSE", "DATA_LICENSES.md"):
        if (ROOT / f).exists():
            shutil.copy2(ROOT / f, out / f)
    (out / "app.py").write_text(ENTRY, encoding="utf-8")
    pins = [f"{name}=={version(name)}" for name in PINNED]
    (out / "requirements.txt").write_text("\n".join([*pins, *WEB]) + "\n", encoding="utf-8")
    (out / ".python-version").write_text("3.12\n", encoding="utf-8")
    config = {"$schema": "https://openapi.vercel.sh/vercel.json", "regions": ["fra1"],
              "functions": {"app.py": {"maxDuration": 120}}}
    (out / "vercel.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"{out}: {len(found)} forest detectors, autoencoder {'yes' if deep.exists() else 'no'}, "
          f"{size:.0f} MB of files")
    return out


if __name__ == "__main__":
    build()

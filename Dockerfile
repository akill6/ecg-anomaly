# ECG Anomaly Search: one image, runs the app on port 8501.
#   python scripts/make_demo_data.py          (once: demo recordings in demo_data/, shipped in the image)
#   docker build -t ecg-anomaly .            (needs data/processed next to this file; 5-10 minutes)
#   docker run --rm -p 127.0.0.1:8501:8501 ecg-anomaly   (this computer only)
# The detectors are fitted INSIDE the build (same scikit-learn as at run time, so the saved models
# always load); the development data is only in the build stage and is not part of the final image.

FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . "streamlit>=1.30"

FROM base AS builder
ARG METHODS="dct dft haar db2"
COPY scripts ./scripts
COPY data/processed ./data/processed
RUN python scripts/build_detector.py --features data/processed --out /models --transform $METHODS

FROM base AS runtime
COPY scripts ./scripts
COPY --from=builder /models ./models
# research mode: trained beforehand with PyTorch, the image needs NumPy only
COPY models/detector_deep.npz ./models/
COPY demo_data ./demo_data
RUN useradd --create-home app && chown -R app /app
USER app
ENV ECG_MODELS=/app/models
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "scripts/app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.maxUploadSize=1000", "--browser.gatherUsageStats=false"]

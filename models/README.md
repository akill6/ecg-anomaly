Detectors used by the programs (see ../DATA_LICENSES.md):

- `detector_{dct,dft,haar,db2}.pkl`: Isolation Forests fitted on MIT-BIH Arrhythmia DS1
  (`scripts/build_detector.py`). Python pickle files: load only files you trust or built yourself.
- `detector_deep.npz`: autoencoders trained on MIT-BIH Normal Sinus Rhythm
  (`scripts/build_deep_detector.py`); plain numeric arrays.

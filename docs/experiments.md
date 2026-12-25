# Experiments

**English** | [Slovenčina](experiments.sk.md)

Labels were never used to fit the unsupervised detector, only to measure it (and to set the verdict
rule). DS1 = development patients, DS2 = test patients (de Chazal split). DS2 and SVDB were looked at
several times during the project, so they are not untouched test sets; the one-shot checks are marked.
The numbers come from runs of `scripts/phase*.py`; the result files are not stored in the repository.

## Adopted

| Question | Result | Decision |
|---|---|---|
| Scale features per patient? | DS2 AUPRC 0.33 -> 0.43 (early feature set) | yes |
| Which sparsity basis? (DS1 cross-validation, AUPRC) | DCT 0.787, Haar 0.771, db2 0.767, DFT 0.763 | DCT default, all four selectable |
| Sparsity features alone? | AUPRC at most 0.55 | only together with the others |
| One forest or five, threshold in or out of fold? | five forests, out-of-fold: more sensitive than one forest at about the same false-alarm transfer | five, out of fold |
| Find atrial fibrillation: forest or one RR number? | DS2: forest found 9 of 24 AF intervals, the RR rule 24 of 24 | simple RR rule |
| RR rule on AFDB (one-shot) | window sensitivity 0.95, AUROC 0.96, 224 of 226 intervals | kept |
| Irregular rhythm as a verdict criterion | AFDB sensitivity 0.96, specificity 0.82; NSRDB specificity 0.97 | kept |
| Detector on LTDB (one-shot) | episode sensitivity 0.70 (V 0.73, S 0.39), 5.4 false alarms/h | reported |

## Not adopted, and why

| Tried | Result | Why not |
|---|---|---|
| Separate detectors per feature group, combined; per-patient score calibration | AUPRC 0.66 and 0.58 against 0.79 | clearly worse |
| 1D-CNN autoencoder **instead of** features (DS1 CV) | AUPRC 0.22-0.31 (PCA 0.29-0.31) against 0.79 | much worse |
| Autoencoder code **added to** features | DS2 AUPRC 0.54 -> 0.57 (confidence interval of the difference includes 0), AUROC 0.880 -> 0.868; SVDB 0.55 -> 0.58 | small, uncertain gain; needs PyTorch |
| More unlabelled patients and several seeds for the autoencoder | no clear gain | more cost, same result |
| Threshold from the first minutes of each recording | DS2 episode sensitivity 0.20 | much worse |
| Removing alarms in noisy stretches | no gate was better than none on development data | not used; noisy beats are only marked and left out of the verdict |
| Alarm rate as a verdict criterion | fired on almost everything | shown as a note only |
| Explaining irregular rhythm by premature beats | no setting was safe for atrial fibrillation (errors above the 2 % limit) | rejected |
| Excluding windows without ECG (kurtosis, correlation) | failed the rule fixed in advance | rejected |
| Combined quality classifier | caught only 34 % of electrode-motion noise (93 % of muscle noise; at least 90 % was required); its warning version caught 1 of 3 noise types | rejected; only the simple text hint was added |
| Extra work on supraventricular beats | no useful improvement | reverted |

## With labels (reference only)

Gradient boosting on the same features, 10 false alarms/h on DS2: episode sensitivity 0.89 against 0.53
(V: 1.00 against 0.58; S: 0.54 against 0.36). The app stays label-free: that is the aim of the project.

## Weak result of the verdict rule

Calibrated on DS1, then frozen and applied once to LTDB (10-minute units): sensitivity 0.95,
specificity 0.25, "review" for 90 % of units. "Always review" would have sensitivity 1.0. The verdict
is therefore only a weak filter.

## Over- and underfitting

What is known for the Isolation Forest (same scaling in both columns):

| | DS1 cross-validation | DS2 (new patients) |
|---|---|---|
| AUROC | 0.965 | 0.880 |
| AUPRC | 0.787 | 0.541 |

Quality on new patients is clearly lower than on development data. Part of the gap comes from choosing
the configuration on DS1 and from different patients; these numbers cannot separate the two. SVDB
(AUROC 0.87-0.89) is close to DS2.

### 1D-CNN autoencoder

`scripts/check_fit.py`, DS1 only, 4 patient-wise folds, mean of the folds:

| | Training patients | New patients |
|---|---|---|
| Reconstruction error (PCA with 16 numbers: 0.031 on new) | 0.023 | 0.045 |
| AUPRC, autoencoder | 0.29 | 0.24 |
| AUPRC, Isolation Forest | 0.69 | 0.72 |

![Learning curves](img/26_check_fit.png)

- **It does not generalise well:** the error on new patients is about twice the training error.
- **It is also weak:** on new patients it reconstructs worse than plain PCA.
- AUPRC differs a lot between folds (0.09 to 0.49 on new patients), so the small train/new gap in AUPRC
  says little by itself.
- More patients lower the error but do not raise AUPRC. A possible reason (not tested): the network also
  learns to reconstruct the atypical beats that are in the unlabelled data.
- The Isolation Forest shows no such gap inside DS1.

The autoencoder is not part of the application, so this changes no result of the app.

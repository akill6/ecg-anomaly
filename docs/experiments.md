# Experiments

**English** | [Slovenčina](experiments.sk.md)

DS1 = development patients, DS2 = test patients (de Chazal split). Settings were chosen on DS1.
DS2 and SVDB were looked at several times, so they are not untouched test sets. Scripts are in
[scripts/research](../scripts/research), saved outputs in [results](results).

## Final evaluation (`phase33_final.py`)

Threshold fixed for 10 false episodes per hour on DS1. F = Isolation Forest, AE = autoencoder.

| | DS2 F | DS2 AE | SVDB F | SVDB AE | LTDB F | LTDB AE | ST-T F | ST-T AE |
|---|---|---|---|---|---|---|---|---|
| Sensitivity (beats) | 0.296 | 0.498 | 0.279 | 0.361 | 0.471 | 0.681 | 0.715 | 0.699 |
| Specificity | 0.986 | 0.977 | 0.986 | 0.976 | 0.995 | 0.978 | 0.984 | 0.990 |
| Precision | 0.727 | 0.722 | 0.738 | 0.670 | 0.943 | 0.832 | 0.220 | 0.308 |
| F1 | 0.421 | 0.590 | 0.405 | 0.469 | 0.628 | 0.749 | 0.337 | 0.428 |
| Recall S | 0.065 | 0.056 | 0.120 | 0.150 | 0.022 | 0.172 | 0.149 | 0.085 |
| Recall V | 0.461 | 0.789 | 0.475 | 0.622 | 0.495 | 0.703 | 0.881 | 0.880 |
| Recall F | 0.034 | 0.203 | 0.087 | 0.174 | 0.182 | 0.525 | 0.729 | 0.693 |
| Episodes found | 0.702 | 0.826 | 0.544 | 0.669 | 0.603 | 0.679 | 0.776 | 0.778 |
| False episodes per hour | 13.1 | 18.7 | 6.2 | 10.4 | 1.4 | 26.1 | 28.3 | 25.1 |
| AUROC | 0.887 | 0.833 | 0.891 | 0.852 | 0.971 | 0.959 | 0.975 | 0.955 |
| AUPRC | 0.590 | 0.610 | 0.587 | 0.540 | 0.857 | 0.824 | 0.323 | 0.478 |

Sensitivity at equal false-episode rates, F / AE, with the 95 % interval of the difference AE - F
(records resampled; LTDB has 7 records, so its intervals are unreliable):

| Rate | DS2 | SVDB | LTDB | European ST-T |
|---|---|---|---|---|
| 5/h | 0.121 / 0.220 [-0.017, +0.279] | 0.209 / 0.221 [-0.037, +0.062] | 0.559 / 0.499 [-0.521, +0.225] | 0.125 / 0.329 [+0.054, +0.424] |
| 10/h | 0.189 / 0.372 [+0.038, +0.344] | 0.386 / 0.353 [-0.099, +0.027] | 0.602 / 0.566 [-0.506, +0.274] | 0.260 / 0.475 [+0.073, +0.410] |
| 20/h | 0.501 / 0.505 [-0.081, +0.079] | 0.588 / 0.518 [-0.134, -0.009] | 0.661 / 0.644 [-0.489, +0.307] | 0.548 / 0.652 [+0.026, +0.188] |

European ST-T: lead MLIII where present, else the first lead; fixed before the data were opened.

## Figures

![Fixed threshold on each database](img/fig_app_threshold.png)

![Share of beats found by type](img/fig_beat_types.png)

![Autoencoder improvements on DS2](img/fig_autoencoder_progress.png)

## Adopted for the Isolation Forest

| Question | Result | Decision |
|---|---|---|
| Scale features per patient? | DS2 AUPRC 0.33 to 0.43 (early feature set) | yes |
| Sparsity basis (DS1 cross-validation, AUPRC) | DCT 0.787, Haar 0.771, db2 0.767, DFT 0.763 | DCT default, all four selectable |
| Sparsity features alone? | AUPRC at most 0.55 | only with the other features |
| Atrial fibrillation: forest or one RR number? | DS2 intervals found: 9 of 24 against 24 of 24 | RR rule |
| RR rule on AFDB (one look) | window sensitivity 0.95, AUROC 0.96, 224 of 226 intervals | kept |
| Irregular rhythm in the verdict | AFDB sensitivity 0.96, specificity 0.82; NSRDB specificity 0.97 | kept |

## Development of the autoencoder

| Step | DS2 AUPRC | Note |
|---|---|---|
| Healthy-only, input signal / DFT / Haar / db2 | 0.346 / 0.348 / 0.418 / 0.403 | console output, not kept in `results` |
| Best single autoencoder (`phase25`) | 0.438 | chosen on DS1 |
| Shape and feature autoencoders (`phase26`) | 0.554 | |
| Wide, masked and features (`phase28`) | 0.609 | used in the app; forest in the same run 0.584 |

## Not adopted

| Tried | Result | Why not |
|---|---|---|
| Detectors per feature group; per-patient score calibration | AUPRC 0.66 and 0.58 against 0.79 | clearly worse |
| First autoencoder, reconstruction error (DS1 cross-validation) | AUPRC 0.22-0.31 (PCA 0.29-0.31) against 0.79 | much worse |
| First autoencoder code plus forest | DS1 AUPRC 0.70-0.72 against 0.79 | lower |
| Codes of the final autoencoders plus forest (`phase32`), sensitivity at 10/h | DS2 0.18 to 0.31, SVDB 0.40 to 0.33, LTDB 0.61 to 0.46 | failed the rule fixed in advance |
| Forest and autoencoder averaged (`phase30`), sensitivity at 10/h | DS2 0.34, SVDB 0.37, LTDB 0.62 (forest 0.19, 0.39, 0.60) | gain not consistent |
| Premature-beat rule (`phase31`), DS1 sensitivity at 10/h | 0.47 without, at most 0.33 with | worse |
| Threshold from the first minutes of each recording | DS2 episodes found 0.20 | much worse |
| Removing alarms in noisy stretches | no gate beat "none" on development data | noisy beats are only marked |
| Excluding windows without ECG; combined quality classifier | caught 34 % of electrode-motion noise, 90 % was required | only a text hint added |
| User-set "false alarms per hour" slider | the real rate differs from the set one | removed; the app counts alarms |

## Reference with labels

Gradient boosting on the same features, 10 false episodes per hour on DS2: episodes found 0.89 against
0.53 (V 1.00 against 0.58, S 0.54 against 0.36). The project stays label-free on purpose.

## Verdict rule

Calibrated on DS1, frozen, applied once to LTDB (10-minute units): sensitivity 0.95, specificity 0.25,
"review" for 90 % of units. It is only a weak filter.

## Over- and underfitting

| Isolation Forest | DS1 cross-validation | DS2 |
|---|---|---|
| AUROC | 0.965 | 0.880 |
| AUPRC | 0.787 | 0.541 |

(Version of the detector at the time of the check.) Quality on new patients is clearly lower; these
numbers cannot separate the effect of choosing settings on DS1 from the difference between patients.

### Autoencoders used in the app (`scripts/check_deep_fit.py`)

The three networks were retrained with the settings, seeds and split of the app; the retrained wide and
masked networks reproduce the validation error of the shipped weights exactly, the feature network
closely (0.0377 against 0.0372). Verdict limits for held-out / training error were fixed before the run:
up to 1.2 no marked overfitting, up to 1.5 moderate, above that overfitting.

![Fit check of the app's autoencoders](img/fig_autoencoder_fit.png)

Four folds by person, so every healthy subject is held out once (training loss, mean of folds):

| Network | Training | Held out | Linear model | Held out / training (range of folds) | Verdict |
|---|---|---|---|---|---|
| Wide | 0.0260 | 0.1078 | 0.4522 | 4.44 (1.6-8.9) | overfitting |
| Masked | 0.0475 | 0.2827 | 0.3875 | 6.09 (1.6-16.0) | overfitting |
| Features | 0.0345 | 0.0374 | 0.0388 | 1.10 (0.8-1.5) | no marked overfitting |

- None of the three is underfitted against a linear model (PCA or ridge regression) in any fold.
- The masked mean is pulled up by one fold (held out 0.74, the other three 0.09-0.17); without it the
  gap is smaller but still above the limit.
- The wide network was still improving at the limit of 40 epochs, so its validation error might fall
  further; longer training was not tested.

Shipped weights, error on normal beats (median over people; wide and masked: error of the central beat):

| Group | People | Wide | Masked | Features |
|---|---|---|---|---|
| Healthy, trained on | 14 | 0.020 | 0.037 | 0.067 |
| Healthy, held out (validation) | 3 | 0.072 | 0.125 | 0.088 |
| Healthy, never used (16265) | 1 | 0.034 | 0.057 | 0.096 |
| MIT-BIH DS1 | 22 | 0.168 | 0.316 | 0.133 |
| MIT-BIH DS2 | 22 | 0.258 | 0.436 | 0.140 |
| SVDB | 78 | 0.293 | 0.508 | 0.186 |

On other databases the error is higher again: patients and recording conditions differ from the healthy
training subjects.

Training on fewer people (held out: fold 1; one run each):

| Training people | Wide, held out | Masked, held out | Features, held out | DS1 AUPRC of the combined score |
|---|---|---|---|---|
| 2 | 0.183 | 0.204 | 0.042 | 0.764 |
| 4 | 0.159 | 0.183 | 0.042 | 0.708 |
| 7 | 0.097 | 0.129 | 0.038 | 0.717 |
| 10 | 0.084 | 0.130 | 0.038 | 0.737 |

More people reduce the reconstruction error on new people (the wide network had not levelled off), but
DS1 AUPRC did not rise with it. A probable reason, not tested separately: the score divides each
waveform error by the median of the previous 300 beats of the same recording, which removes much of the
person's own error level.

### More healthy people (`scripts/research/phase34_more_healthy.py`)

The same three networks were trained again with 24 healthy people of the Fantasia database added (38
training people instead of 14). The rule was fixed before the run: replace the model only if DS1 AUPRC
rises by at least 0.01 and not fewer episodes are found.

Held-out error / training error (1 = no gap):

| Network | NSRDB held out: old, new | Fantasia test (8 people): old, new |
|---|---|---|
| Wide | 3.81, 3.26 | 6.90, 2.67 |
| Masked | 2.91, 3.01 | 7.05, 5.12 |
| Features | 1.20, 1.06 | 1.33, 1.12 |

| DS1 | AUPRC | AUROC | Episodes found | False episodes per hour |
|---|---|---|---|---|
| App model | 0.735 | 0.942 | 0.732 | 10.0 |
| With Fantasia | 0.728 | 0.929 | 0.686 | 9.0 |

AUPRC changed by -0.007 (95% interval over records -0.041 to +0.017), so the app model was kept. The gap
shrank mostly on Fantasia, where the comparison favours the new model because it learned from the same
database. On the NSRDB people it changed little. More healthy people did not improve detection here.
Full output: [results/phase34.txt](results/phase34.txt).

# Data licences / Licencie dát

The MIT licence in [LICENSE](LICENSE) covers the **code and documentation** of this project. It does
**not** cover the ECG data. / Licencia MIT sa vzťahuje na **kód a dokumentáciu**, **nie** na EKG dáta.

All databases are from [PhysioNet](https://physionet.org) under the
[Open Data Commons Attribution License v1.0 (ODC-By 1.0)](https://opendatacommons.org/licenses/by/1-0/).
Reuse requires attribution. / Všetky databázy sú z PhysioNet pod ODC-By 1.0; pri použití treba uviesť zdroj.

| Database | Used for / Použitie | Page |
|---|---|---|
| MIT-BIH Arrhythmia | model fitting (DS1), testing (DS2), demos 100, 119, 207 | https://physionet.org/content/mitdb/1.0.0/ |
| MIT-BIH Supraventricular Arrhythmia | external evaluation | https://physionet.org/content/svdb/1.0.0/ |
| MIT-BIH Long-Term ECG | one-shot check | https://physionet.org/content/ltdb/1.0.0/ |
| MIT-BIH Atrial Fibrillation | irregular rhythm check, demo 04015 | https://physionet.org/content/afdb/1.0.0/ |
| MIT-BIH Normal Sinus Rhythm | healthy check, demo 16265 | https://physionet.org/content/nsrdb/1.0.0/ |
| Fantasia | experiment with more healthy people / pokus s viac zdravými osobami | https://physionet.org/content/fantasia/1.0.0/ |
| European ST-T | final evaluation / záverečné overenie | https://physionet.org/content/edb/1.0.0/ |
| MIT-BIH Noise Stress Test | signal-quality experiments | https://physionet.org/content/nstdb/1.0.0/ |
| PhysioNet/CinC Challenge 2017 | signal-quality experiments | https://physionet.org/content/challenge-2017/1.0.0/ |

**What this repository redistributes / Čo repozitár ďalej šíri**
- `demo_data/`: 30-minute excerpts of one channel, resampled to 250 Hz (modified from the originals).
  30-minútové výrezy jedného kanála, prevzorkované na 250 Hz (upravené).
- `models/`: Isolation Forests fitted on features of MIT-BIH Arrhythmia DS1; autoencoder weights trained
  on MIT-BIH Normal Sinus Rhythm; no raw recordings inside.
  Isolation Forest natrénovaný na príznakoch z DS1, autoenkodér na NSRDB; surové záznamy neobsahujú.
- `docs/results/`, `docs/img/`: evaluation numbers and ECG pictures derived from the databases above.
  Výsledky a obrázky EKG odvodené z uvedených databáz.

**Citations / Citácie**
- Taddei A et al. The European ST-T database. European Heart Journal 13:1164-1172, 1992.
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol 20(3):45-50, 2001.
- Goldberger A et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215-e220, 2000.
- Moody GB, Mark RG. A new method for detecting atrial fibrillation using R-R intervals. Computers in Cardiology 10:227-230, 1983.
- Clifford GD et al. AF Classification from a short single lead ECG recording: the PhysioNet/CinC Challenge 2017. Computing in Cardiology 44, 2017.

Please also follow the citation note on each database page. / Riaďte sa aj pokynmi na stránke každej databázy.

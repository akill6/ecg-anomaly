# Research log

Scripts of the experiments, in the order of the questions they answer. The app does not depend on them.
Numbers and decisions: [docs/experiments.md](../../docs/experiments.md), raw outputs: `docs/results/`.

| Topic | Scripts | What was checked |
|---|---|---|
| Finding heartbeats | `phase1_check`, `phase1_by_class`, `phase1_tune` | R-peak detector, which beats it misses, tuning |
| Features and first models | `phase2_build_features`, `phase2_baseline`, `phase2_report`, `phase3_select`, `phase3_final` | feature table, unsupervised baselines, model chosen by patient-wise cross-validation |
| Spectral bases | `phase4_transforms` | DCT, DFT, DWT Haar and db2 |
| First autoencoders | `phase5_autoencoder`, `phase6_autoencoder_v2`, `phase7_final_ae`, `phase8_more_data` | 1D-CNN autoencoder against PCA and hand features, more data and seeds |
| Long recordings and alarms | `phase9_stream`, `phase10_thresholds`, `phase11_calibration`, `phase12_noise_gate`, `phase13_rhythm` | episodes, false alarms per hour, threshold, noise, other rhythms |
| Irregular rhythm | `phase14_af`, `phase18_af_report`, `phase20_irregular` | atrial fibrillation from RR intervals |
| Checks and reference | `phase15_fresh`, `phase16_supervised`, `phase19_verdict` | unused databases, what labels would add, verdict rule |
| Signal quality | `phase22_noise`, `phase23_quality` | telling windows without ECG from real ECG |
| Autoencoders on healthy people | `prepare_healthy`, `phase24_ae_normal`, `phase25_ae_improve`, `phase26_two_autoencoders`, `phase28_context_ae` | training on normal beats only, up to the version used in the app |
| Comparing the two detectors | `phase29_metrics`, `phase30_equal_alarms`, `phase31_premature`, `phase32_latent_forest` | equal false-alarm rates, combinations, new rules |
| Final evaluation | `phase33_final` | frozen models, European ST-T opened once |
| More healthy people | `phase34_more_healthy` | Fantasia added to training: detection did not improve |

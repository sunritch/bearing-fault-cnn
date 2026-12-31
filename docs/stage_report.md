# Rolling Bearing Fault Diagnosis with a Convolutional Neural Network

## Phase 1–2 Technical Report

### 1. Research objective and workflow

This project investigates four bearing conditions: normal, inner-race fault,
outer-race fault and rolling-element fault. Periodic impacts caused by localized
damage are studied using drive-end vibration sequences. A lightweight CNN is
compared with a conventional support vector machine (SVM). The workflow is
fault mechanism → mathematical simulation and envelope analysis → official CWRU
data acquisition and inspection → source-record split by load → anti-alias
resampling and windowing → model training → independent test → noise robustness
comparison → training-time noise augmentation.

### 2. Phase 1 — Foundations and baseline development

#### 2.1 Literature and design rationale

| Reference | Key concepts | Project application |
|---|---|---|
| Randall & Antoni (2011) | Localized defects produce impacts; structural resonance carries impact periodicity. Hilbert envelope demodulation can extract repetition frequencies; band-pass filtering can precede demodulation. | `simulate`, `signal_plot` |
| Smith & Randall (2015) | CWRU test rig, characteristic frequencies, record differences and benchmark diagnosis; measurements need not match a simple periodic model. | Dataset selection, envelope spectra |
| Zhang et al. (2017) | A wide first convolution and narrower subsequent convolutions learn features from raw vibration; noise and cross-load tests assess robustness. | Lightweight CNN, noise evaluation |
| Lei et al. (2020) | Diagnosis has progressed from handcrafted features to machine learning and deep feature learning; industrial deployment must account for domain shift. | Workflow and limitations |
| Kiranyaz et al. (2021) | One-dimensional convolution slides along the sequence with shared weights; activations, pooling and fully connected layers form a classifier. | Conv1d, MaxPool1d |
| Cortes & Vapnik (1995) | Maximum-margin classification with kernels for nonlinear decision boundaries. | RBF-SVM |
| Kingma & Ba (2015) | Adam uses first and second gradient moments and bias correction for adaptive optimization. | Adam, learning rate 0.001 |
| Ioffe & Szegedy (2015) | Batch normalization assists training and uses running statistics at inference. | BatchNorm1d |
| Srivastava et al. (2014) | Dropout randomly suppresses activations to mitigate overfitting. | Dropout=0.2 |
| Wheat et al. (2024) | Window splitting can substantially affect evaluation; mixing segments from the same source across training and test can overestimate generalization. | Source-record and load separation |

#### 2.2 Characteristic fault frequencies

Assume a stationary outer race, rotating inner race and no rolling-element
slip. Let shaft speed be n (rpm), rotational frequency fr=n/60 (Hz), number of
rolling elements Z, rolling-element diameter d, pitch diameter D and contact
angle θ. Define q=(d/D)cosθ. The cage frequency is FTF=fr(1−q)/2, so the
outer-race ball-pass frequency is BPFO=Z·FTF. The inner race rotates relative
to the cage at fr−FTF, giving BPFI=Z(fr−FTF). The pure-rolling constraints at
the two contacts give BSF=(D/2d)fr(1−q²).

| Characteristic frequency | Formula | Theoretical value at 1800 rpm (Hz) |
|---|---|---:|
| BPFI | Z fr(1+q)/2 | 162.456 |
| BPFO | Z fr(1−q)/2 | 107.544 |
| BSF | (D/2d)fr(1−q²) | 70.703 |
| 2×BSF | Approximate impact frequency from two contacts | 141.405 |
| FTF | fr(1−q)/2 | 11.948 |

The SKF 6205 frequency multipliers specified in the project brief are used.
Actual values may deviate because of slip.

#### 2.3 Simulation and spectral analysis

The normal signal consists of a low-frequency rotational background and
random noise. Fault signals add a damped sinusoidal response
h(t)=exp(−βt)sin(2πfₙt) for t≥0 (zero otherwise), with impact spacing of
approximately 1/f_fault and timing jitter SD of 0.15 ms. Inner-race amplitudes
are modulated by shaft rotation, rolling-element amplitudes by the cage
frequency, and outer-race impacts are approximately stationary. The decay
coefficient β is 180–360 s⁻¹ and resonance frequency is 2200–3200 Hz. The
plotting protocol uses 5 dB, 1800 rpm, 12 kHz sampling and two-second records.
The envelope e=|x+jH(x)| is mean-centered, Hann-windowed and transformed by
FFT with 0.5 Hz frequency resolution. Simulated training, validation and test
signals use independent seeds 10/20/30, respectively, with 240/60/60 windows
per class and random SNR from 0 to 12 dB.

![Simulated inner-race fault](../results/sim/Inner_signal.png)

Other figures and local peaks within ±5 Hz of theoretical frequencies are in
`results/sim/` and its `frequency_check.csv`. The simulated theoretical/local
peak frequencies (Hz) are Inner 162.456/162.5, Outer 107.544/107.5 and
Ball 141.405/141.5. For measured 3 HP data the values are Inner 155.326/155.0,
Outer 103.063/103.5 and Ball 135.199/132.0. The rolling-element peak deviates
by about 3.2 Hz; consider slip, modulation and resonance instead of claiming
exact agreement. Local peaks check candidate frequencies, not independent
unsupervised fault detection. Full-band Hilbert envelopes are used here; a
resonance band may be selected first in practical applications.

#### 2.4 Measured dataset

CWRU drive-end records use 0.007-inch (0.1778 mm) defects, with the outer-race
fault centered at six o'clock, and loads from 0 to 3 HP. All 16 official records
were downloaded and verified in the original experiment. Fault recordings
come from the official 48 kHz page. The main protocol assumes a 48 kHz
normal baseline based on the project brief and reference [11]. Published
descriptions of the normal baseline rate vary; the official overview does not
individually label the sampling rates of the four normal records, and the MAT
files do not contain a reliable sampling-rate field. This assumption is a
limitation, not a quantity verified from MAT metadata.

The main protocol uses `resample_poly(1,4)` to obtain 12 kHz and 2048-point
nonoverlapping windows (0.17067 s), with per-window z-score normalization.
Labels are Normal=0, Inner=1, Outer=2 and Ball=3. Original records are split by
load before windowing, without mixing files. Official `Normal_2.mat` contains
`X098_DE_time` from `Normal_1.mat`; select `X099_DE_time` instead. The 16
selected channel SHA-256 hashes were checked for uniqueness.

| Split | Load | Number of files | Windows per class | Total windows |
|---|---|---:|---:|---:|
| Training | 0, 1 HP | 8 | 88 | 352 |
| Validation | 2 HP | 4 | 59 | 236 |
| Test | 3 HP | 4 | 59 | 236 |

Exact source lengths, channel names, speed (nominal if missing from the MAT
record), hashes and split assignments are in `docs/cwru_preprocessing_manifest.csv`.
The three NPZ files contain X, y, raw, source and start; their shapes,
normalization and source separation were checked.

#### 2.5 CNN implementation

| Layer | Configuration | Output shape |
|---|---|---|
| Input | One-dimensional vibration window | 1×2048 |
| Convolution block 1 | k=63, s=4, p=31; BN/ReLU/pooling 2 | 16×256 |
| Convolution block 2 | k=7, s=1, p=3; BN/ReLU/pooling 2 | 32×128 |
| Convolution block 3 | k=5, s=1, p=2; BN/ReLU/pooling 2 | 64×64 |
| Adaptive average pooling | Length 8, flatten, dropout 0.2 | 512 |
| Fully connected | 512→4 | 4 logits |

The historical verified model has 17,220 trainable parameters, using Adam,
cross-entropy loss, learning rate 0.001, 20 epochs, batch size 64 and seed 42.
Weights are saved at the best validation accuracy; test data are not used to
select the baseline checkpoint. The first kernel covers 63 samples (about
5.25 ms), inspired by WDCNN rather than an exact replication of its architecture.

### 3. Phase 2 — Verified evaluation and robustness

The SVM baseline uses peak-to-peak amplitude, crest factor, kurtosis, skewness,
ordinary spectral band-energy ratios and envelope spectral energy ratios on
normalized windows. A StandardScaler is fitted on training features and an RBF
kernel is used. Candidate C values 1, 10 and 100 are selected using validation
accuracy, with ties resolved toward smaller C. CNN and SVM use identical
training, validation and test windows.

Added noise is defined by Pn=Ps/10^(SNR/10). Gaussian white noise is added to the
original windows at 20, 10, 5 and 0 dB, each repeated with seeds 101/102/103,
followed by per-window normalization. These are added-noise ratios relative to
original input power, not total SNR of a measured signal.

During each training epoch of the historical augmented experiment, 40% of
windows remain unchanged; 10%, 15%, 20% and 15% receive added noise at
20, 10, 5 and 0 dB, respectively. Checkpoints are selected by mean validation
accuracy across clean, 5 and 0 dB conditions. Validation noise seeds differ
from test noise seeds. This exploratory optimization was introduced after the
baseline test was observed. Although test samples were not used for training
or checkpoint selection, the test outcomes had informed the research direction;
the augmentation result is not a new blind test. Confirmation requires
unobserved operating conditions or bearing specimens.

#### 3.1 Archived independent test results

| Experiment | Model | Accuracy | Macro-F1 | Correct / total |
|---|---|---:|---:|---:|
| Simulation | CNN | 99.17% | 0.9917 | 238/240 |
| Simulation | SVM | 97.50% | 0.9750 | 234/240 |
| Measured 3 HP | CNN | 100.00% | 1.0000 | 236/236 |
| Measured 3 HP | SVM | 100.00% | 1.0000 | 236/236 |
| Measured 3 HP (augmented) | CNN | 100.00% | 1.0000 | 236/236 |

The measured baseline CNN and SVM made no errors on the clean test set;
precision, recall and F1 were 1.000 for every class. The original README's
98.31% (232/236) is the Phase 1 historical result, distinct from the Phase 2
reproduction. The simulated CNN misclassified two Inner windows as Outer.
The verified SVM uses validation-selected C instead of the earlier fixed C=10.

#### 3.2 CWRU noise robustness

| Added SNR | Baseline CNN | Baseline SVM | Augmented CNN |
|---|---:|---:|---:|
| Clean | 100.00% | 100.00% | 100.00% |
| 20 dB | 99.86% ± 0.24 | 100.00% ± 0.00 | 100.00% ± 0.00 |
| 10 dB | 95.90% ± 1.07 | 93.50% ± 1.29 | 100.00% ± 0.00 |
| 5 dB | 76.98% ± 0.65 | 25.00% ± 0.00 | 100.00% ± 0.00 |
| 0 dB | 48.73% ± 0.42 | 25.00% ± 0.00 | 99.15% ± 0.00 |

The ± values are sample standard deviations over the three noise seeds,
expressed in percentage points. Clean evaluation is performed once; there is
no repeated-noise estimate for it.

![CWRU noise robustness comparison](../results/cwru_robustness_comparison.png)

- Baseline CNN at 0 dB, summed over three repetitions: Ball→Inner 177,
  Outer→Inner 170, Normal→Inner 11 and Outer→Ball 5.
- Baseline SVM at 5 dB, summed over three repetitions: Normal→Inner 177,
  Outer→Inner 177 and Ball→Inner 177.
- Augmented CNN at 0 dB, summed over three repetitions: Ball→Inner 6.

Baseline CNN performance declines markedly at 0 dB and the SVM collapses
toward one class, showing how noise can alter handcrafted feature distributions.
Training-time noise augmentation improves robustness in this experiment,
but only for the same fault size, sensor placement and artificial white noise.
The results do not establish equal performance with industrial noise or
unseen bearing specimens. The network size is unchanged; the improvement
comes from the combination of augmentation and validation strategy. Because
augmentation followed observation of baseline results, confirm it on a
separate bearing or dataset.

### 4. Deliverables and limitations

- Phase 1: literature review, characteristic frequency analysis, four-class
  simulation and envelope spectra, measured-data acquisition, 16-channel
  inspection, anti-alias resampling, record splitting and CNN training.
- Phase 2: separate test set, classification metrics, confusion matrices,
  learning curves, SVM baseline, 20/10/5/0 dB noise evaluation, cross-load
  assessment, documentation and exploratory augmentation.
- Phase 3: multi-training-seed and rotated-load experiments are implemented in
  `src/optimize_experiment.py`. See [the optimization guide](optimization.md)
  for current settings and the provenance of earlier optimization runs.
- Same-bearing cross-load data may contain shared specimen characteristics.
  Perfect classification does not establish generalization to unseen bearings.
  A single training seed cannot establish training stability, and repeated
  noise seeds quantify noise variation rather than training variation.
  Independent cross-bearing or cross-dataset evaluation remains future work.
- This technical report describes research phases and their evidence; it is
  not the institution's final formatted thesis.

### 5. References and recommended reading order

1. Randall R B, Antoni J. Rolling element bearing diagnostics—A tutorial. MSSP, 2011. https://doi.org/10.1016/j.ymssp.2010.07.017
2. Smith W A, Randall R B. Rolling element bearing diagnostics using the CWRU data: A benchmark study. MSSP, 2015. https://doi.org/10.1016/j.ymssp.2015.04.021
3. Zhang W, et al. A New Deep Learning Model for Fault Diagnosis with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals. Sensors, 2017, 17:425. https://doi.org/10.3390/s17020425
4. Lei Y, et al. Applications of machine learning to machine fault diagnosis: A review and roadmap. MSSP, 2020. https://doi.org/10.1016/j.ymssp.2019.106587
5. Kiranyaz S, et al. 1D convolutional neural networks and applications: A survey. MSSP, 2021. https://doi.org/10.1016/j.ymssp.2020.107398
6. Cortes C, Vapnik V. Support-Vector Networks. Machine Learning, 1995. https://doi.org/10.1007/BF00994018
7. Kingma D P, Ba J. Adam: A Method for Stochastic Optimization. ICLR, 2015. https://arxiv.org/abs/1412.6980
8. Ioffe S, Szegedy C. Batch Normalization. ICML, 2015. https://proceedings.mlr.press/v37/ioffe15.html
9. Srivastava N, et al. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR, 2014. https://jmlr.org/papers/v15/srivastava14a.html
10. Wheat et al. Impact of Data Leakage in Vibration Signals Used for Bearing Fault Diagnosis, 2024. https://experts.mcmaster.ca/scholarly-works/3490310
11. Lite and Efficient Deep Learning Model for Bearing Fault Diagnosis Using the CWRU Dataset. https://pmc.ncbi.nlm.nih.gov/articles/PMC10054387/ (reference for normal baseline sampling rate)
12. CWRU Bearing Data Center. https://engineering.case.edu/bearingdatacenter

Recommended reading: 1 → 2 → 3 → 5 → 10, followed by 4 and 6–9 for background
and model theory. The notes summarize prior literature review and formula
derivation; they do not assert that every reference was read page by page.

### 6. Recorded independent verification of Phase 2

- File SHA-256, selected-channel SHA-256, lengths, source identifiers and load
  labels for all 16 official MAT records matched the manifests. Repeating the
  anti-alias resampling and windowing reproduced all 824 raw windows,
  normalized arrays, labels, start indices and sources element by element.
  All 824 raw window hashes were distinct (this rules out exact duplicates,
  but not correlation from similar signals or common specimens).
- Reloaded the simulation, CWRU baseline and CWRU augmented CNN/SVM models;
  recomputed 78 model/condition/noise-seed combinations, checking per-class
  metrics, confusion matrices, noise amplitudes, means and standard
  deviations, selected validation epoch and SVM C. All checks passed.
- A fresh 20-epoch CWRU baseline training from raw MAT records with seed 42
  in the same CPU environment reproduced the archived learning curves,
  CNN/SVM files, predictions, classification reports and noise results
  byte for byte. This does not guarantee identical results across platforms
  or random seeds.
- A separate experiment assumes 12 kHz for normal records and 48 kHz for
  fault records to assess sensitivity to conflicting published sampling-rate
  descriptions. The original 48 kHz main protocol remains unchanged; sampling
  rate was not selected on test performance.

| Assumption | Test windows (Normal/Inner/Outer/Ball) | CNN clean accuracy | CNN clean Macro-F1 | CNN 0 dB accuracy | CNN 0 dB Macro-F1 |
|---|---|---:|---:|---:|---:|
| Main: normal 48 kHz | 236 (59/59/59/59) | 100.00% | 1.0000 | 48.73% | 0.3717 |
| Sensitivity: normal 12 kHz | 414 (237/59/59/59) | 96.38% | 0.9354 | 71.50% | 0.3750 |

Different rate assumptions change normal-record window counts and class
balance, so these rows are not a matched model ranking. Under the 12 kHz
assumption, most test windows are Normal; 71.50% overall accuracy at 0 dB
does not imply good diagnosis of all fault classes. Determine actual sampling
rate from acquisition metadata, not classification accuracy. Sensitivity
results are archived in `results/sampling_rate_sensitivity/`; associated
weights can be regenerated. The main experiment results remain unchanged.

To repeat the Phase 2 audit, regenerate the prepared data in
`prepared_diagnosis/` and the three experiments under `results/reproduced/`
using the [dedicated reproduction environment](diagnosis_readme.md), then
run `python src/audit_experiments.py` with that interpreter. The recorded
output is in `docs/final_audit.txt`. Track the verified CSV/JSON/PNG results
and relevant metadata, not raw MAT files, NPZ files or model weights.
Independent confirmation should use bearing specimens or datasets not used
for the earlier research decisions.

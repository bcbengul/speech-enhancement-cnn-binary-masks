# Speech Enhancement Using CNN Binary Masks

A reproducible PyTorch implementation of monaural speech enhancement using a compact, pooling-free dilated convolutional neural network (`MaskNet`, 250,081 parameters) trained to estimate the Ideal Binary Mask (IBM) from noisy log-magnitude STFT spectrograms. Every experiment enforces a strict speaker-disjoint split of LibriSpeech `dev-clean` and benchmarks `MaskNet` between classical spectral subtraction (Boll, 1979) and the oracle IBM upper bound.

| Field | Details |
| --- | --- |
| Course | Introduction to Speech Processing |
| Instructor | Assoc. Prof. Dr. Gökay Dişken (Department of Artificial Intelligence Engineering, Faculty of Computer and Informatics, Adana Alparslan Türkeş Science and Technology University) |
| Author | Bengi Can Bengül (Student ID: 220103034) |
| Framework | PyTorch 2.8.0, torchaudio 2.8.0, matplotlib, soundfile |
| Dataset | LibriSpeech `dev-clean` (40 speakers, 2,703 utterances, 5.39 h, 16 kHz mono) |
| Reproducibility | Deterministic evaluation (`SEED = 0`, saved checkpoint `outputs/masknet_final.pt`) |
| License | MIT |

---

## Overview and Motivation

Single-channel (monaural) speech enhancement seeks to recover intelligible target speech from recordings corrupted by additive background noise. This problem affects both human listening comprehension and downstream systems such as automatic speech recognition (ASR), speaker verification, and hearing aids.

Classical subtraction-based methods estimate the background noise spectrum from low-energy pauses and subtract it from the noisy magnitude spectrum (Boll, 1979). While effective under stationary noise such as white Gaussian noise, that assumption breaks down under non-stationary multi-talker babble, where overlapping voices fluctuate rapidly and occupy the same frequency bands as the target speech (Abdulatif et al., 2024).

Supervised time-frequency (T-F) masking reformulates enhancement as per-cell binary classification. Rather than subtracting an averaged noise spectrum, the network predicts whether speech or noise dominates each STFT cell. This repository evaluates three systems under identical conditions:

1. **Classical Lower Baseline:** Spectral subtraction (Boll, 1979) using quiet-frame noise estimation, over-subtraction, and a spectral floor.
2. **Proposed Model (`MaskNet`):** A lightweight, pooling-free dilated CNN predicting the Ideal Binary Mask from noisy log-magnitude STFT spectrograms.
3. **Oracle Upper Bound (`Oracle IBM`):** The ground-truth binary mask computed from separated clean speech and noise spectra, establishing the maximum achievable SNR gain of magnitude-only binary masking.

Beyond standard benchmarking, the evaluation pipeline investigates two specific questions:
- **Babble realism ablation (8 vs. 25 talkers):** How speaker count in synthetic babble alters task difficulty, F1 accuracy, and SNR gain.
- **F1 vs. SNR energy analysis:** Why a mask with modest binary F1 (~0.40) still achieves more than +3 dB SNR improvement under 0 dB babble.

---

## System Architecture and Signal Processing

![System Pipeline](assets/system_pipeline.png)

### STFT Front-End and Ideal Binary Mask

Waveforms sampled at 16 kHz (mono) are transformed using a 512-point STFT with a 400-sample (25 ms) Hann window and a 200-sample (12.5 ms, 50% overlap) hop. Zero-padding from 400 to 512 samples enables power-of-two FFT computation, and conjugate symmetry yields 257 non-negative frequency bins per frame. The network consumes standardized log-magnitude spectrograms:

```text
X(f, t) = log(|Y(f, t)| + 1e-8)
```

Because clean speech `S(f, t)` and noise `N(f, t)` are synthesized separately before mixing, the ground-truth Ideal Binary Mask target at Local Criterion `LC = 0 dB` is defined per time-frequency cell as:

```text
IBM(f, t) = 1   if  20 * log10(|S(f, t)| / |N(f, t)|) > LC
            0   otherwise   (LC = 0 dB)
```

During inference, sigmoid probabilities are binarized using the validation-tuned threshold (`0.25`) and multiplied element-wise with the noisy magnitude spectrum `|Y(f, t)|`. The unprocessed noisy phase `angle(Y(f, t))` bypasses the network and is reused unchanged. All waveform reconstructions pass `length=len(y)` explicitly to `torch.istft` so output signals remain sample-aligned with the clean reference; omitting `length` introduces a sample shift and invalidates waveform-domain SNR.

### Dilated MaskNet and Classical Baseline Parameters

`MaskNet` (`src/model.py`) is fully convolutional and contains no pooling layers, keeping exact `(1, 257, T)` spatial alignment between inputs and masks and supporting arbitrary utterance lengths at inference time (trained on 3.0 s segments, evaluated on 8.0 s demo recordings). Five `Conv2d-BatchNorm2d-ReLU` blocks with `3x3` kernels and exponential dilations `(1, 2, 4, 8, 1)` (`padding = dilation`) expand the receptive field over harmonic and temporal context before a `1x1` head emits raw logits.

| Component | Parameter | Value |
| --- | --- | --- |
| STFT | Sampling rate | 16,000 Hz (mono) |
| STFT | Window / Hop | 400 samples (25 ms Hann) / 200 samples (12.5 ms, 50% overlap) |
| STFT | FFT size / Freq bins | 512 / 257 non-negative bins |
| Target | IBM threshold (`LC`) | 0.0 dB |
| `MaskNet` | Channel schedule | `1 -> 48 -> 96 -> 96 -> 96 -> 48 -> 1` |
| `MaskNet` | Dilation schedule | `1, 2, 4, 8, 1` (`padding = dilation`, no pooling) |
| `MaskNet` | Trainable parameters | 250,081 (~1.0 MB checkpoint) |
| Training | Loss / Optimizer / Schedule | `BCEWithLogitsLoss`, `AdamW(lr=2e-3, wd=1e-2)`, `OneCycleLR` |
| Training | Epochs / Batch size | 30 / 16 |
| Inference | Decision threshold | 0.25 (validation F1 sweep over `[0.20, 0.80]`, step `0.05`) |
| Baseline | Spectral subtraction (Boll, 1979) | `alpha = 2.0`, `beta = 0.02`, `quiet_frac = 0.10` |
| Determinism | Global seed | `SEED = 0` |

---

## Dataset and Experimental Protocol

All clean speech originates from the **LibriSpeech `dev-clean`** subset (Panayotov et al., 2015; [openslr.org/12](https://www.openslr.org/12/)).

| Property | Value |
| --- | --- |
| Subset | LibriSpeech `dev-clean` |
| Speakers | 40 (20 female, 20 male) |
| Utterances | 2,703 |
| Total duration | 5.39 hours |
| Mean utterance duration | 7.18 seconds |
| Utterances per speaker | Min 36, max 101, mean 67.6 |
| Sampling rate / channels | 16 kHz, single channel (mono) |
| Recording condition | Clean read audiobook speech |

### Speaker-Disjoint Split

The dataset is partitioned strictly by **speaker ID** rather than file order, and every execution asserts zero speaker overlap across subsets so the network cannot memorize speaker timbre:

| Split | Speakers | Utterances | Role |
| --- | --- | --- | --- |
| Training | 28 (70%) | 1,927 | 1,200 3.0-s mixtures (`[0, 10]` dB); normalization `mean` and `std` |
| Validation | 6 (15%) | 393 | 200 3.0-s mixtures; checkpoint selection and threshold tuning |
| Test | 6 (15%) | 383 | Unseen speakers for SNR table, babble ablation, energy analysis, and demo |

### Programmatic Noise Synthesis

Noise signals are synthesized in code rather than loaded from an external noisy dataset because computing the ground-truth IBM requires exact access to clean speech `S(f, t)` and noise `N(f, t)` separately:
- **White Gaussian noise:** Stationary broadband interference generated via `torch.randn_like`.
- **25-talker babble:** Non-stationary cafeteria-like noise formed by summing 25 randomly drawn utterances and peak-normalizing the sum.

Training and validation mixtures are balanced evenly between white and 25-talker babble noise at random input SNRs sampled uniformly from `[0, 10]` dB. Log-magnitude spectrograms are standardized using only the training set mean and standard deviation to prevent data leakage.

---

## Experimental Results

### Output SNR Comparison (20 Test Mixtures per Condition)

The table below reports average output SNR (dB), binary mask F1, and the fraction of oracle SNR gain recovered by `MaskNet` for both the initial unseeded proposal run and the deterministic `SEED = 0` evaluation (`outputs/run_log.txt`).

| Noise | Input SNR | Unprocessed | SpecSub (`Prop / SEED=0`) | MaskNet CNN (`Prop / SEED=0`) | Oracle IBM (`Prop / SEED=0`) | CNN F1 (`SEED=0`) | CNN / Oracle Gain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| White | 0 dB | 0.00 dB | 8.19 / 8.22 dB | 10.02 / 10.01 dB | 12.61 / 12.62 dB | 0.673 | 79% |
| White | 10 dB | 10.00 dB | 14.66 / 14.68 dB | 16.89 / 16.86 dB | 19.17 / 19.13 dB | 0.737 | 75% |
| Babble (25) | 0 dB | 0.00 dB | 0.96 / 1.09 dB | 3.06 / 3.17 dB | 8.66 / 8.97 dB | 0.402 | 35% |
| Babble (25) | 10 dB | 10.00 dB | 10.83 / 10.94 dB | 12.58 / 12.58 dB | 15.43 / 15.32 dB | 0.627 | 48% |

`MaskNet` outperforms classical spectral subtraction under every tested condition. Under 0 dB 25-talker babble, where the stationary noise assumption fails, `MaskNet` delivers nearly triple the gain of spectral subtraction (+3.17 dB vs. +1.09 dB). Small differences relative to the initial proposal numbers (at most 0.13 dB across SpecSub/CNN and 0.31 dB on babble 0 dB oracle) come solely from unseeded noise draws in the original run.

### Training Convergence

Validation BCE loss tracks training BCE loss closely across all 30 epochs under `OneCycleLR`, showing stable generalization to unseen validation speakers without overfitting.

![Training Curves](assets/training_curves.png)

### Qualitative Spectrogram Inspection

Six-panel view on an unseen test speaker mixed with 25-talker babble at 0 dB input SNR. Spectral subtraction leaves dense babble residue during speech pauses and between harmonic peaks, whereas `MaskNet` tracks the dominant harmonic ridges of the oracle IBM and suppresses interference inside pauses.

![Spectrogram Comparison](assets/spectrograms.png)

### Babble Realism Ablation (8 vs. 25 Talkers)

Evaluating the exact same checkpoint (`outputs/masknet_final.pt`) on 8-talker versus 25-talker babble reveals that binary mask F1 barely moves at 0 dB (`0.396` vs. `0.398`), yet CNN SNR gain more than doubles (`1.44 dB` to `3.16 dB`).

| Talkers | Input SNR | IBM Pos % | SpecSub (dB) | CNN (dB) | Oracle IBM (dB) | CNN / Oracle Gain | CNN F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 talkers | 0 dB | 23.6% | 0.55 | 1.44 (`Prop: 1.28`) | 8.99 (`Prop: 9.56`) | 16% (`Prop: 13%`) | 0.396 (`Prop: 0.400`) |
| 8 talkers | 10 dB | 42.4% | 10.61 | 11.57 | 15.79 | 27% | 0.623 |
| 25 talkers | 0 dB | 17.6% | 1.01 | 3.16 (`Prop: 3.20`) | 8.77 (`Prop: 8.85`) | 36% (`Prop: 36%`) | 0.398 (`Prop: 0.402`) |
| 25 talkers | 10 dB | 34.6% | 10.98 | 12.45 | 15.22 | 47% | 0.628 |

**Open Point (Training Mismatch):** Because `MaskNet` was trained exclusively on 25-talker babble, the 8-talker condition introduces both higher intrinsic task difficulty (distinct interfering voices) and an unseen noise character. The exact contribution of each factor cannot be separated from the current experiment alone.

### Cell-Level Energy Analysis: Why F1 and SNR Disagree

Across 20 babble test mixtures at 0 dB (`SEED = 0`), `MaskNet` detects **60.8%** of oracle speech-dominant cells (`161,455` detected, `104,060` missed; proposal: `61.8%`), yet those detected cells contain **94.1%** of total clean speech energy (proposal: `93.6%`). The missed cells carry **9.4x lower median energy** (proposal: `~10x`). F1 weights every T-F cell equally, whereas SNR weights errors proportionally to energy; missing quiet peripheral cells penalizes F1 heavily while barely reducing SNR.

![Energy Analysis](assets/energy_analysis.png)

### Offline Live Demo Benchmark (`demo_live.py`)

`demo_live.py` loads `outputs/masknet_final.pt` on CPU and enhances either a representative unseen test clip (default `index 1851`, speaker `6241`, 8.0 s, selected objectively as the closest match to average babble gains) or an arbitrary WAV file via `--wav`.

| Condition (clip `1851`, 8.0 s, 0 dB) | SpecSub (dB) | MaskNet CNN (dB) | Oracle IBM (dB) | Warm CPU Runtime |
| --- | --- | --- | --- | --- |
| Babble (25 talkers) | 2.65 | 3.46 | 9.12 | ~0.4-0.6 s total (~0.3-0.4 s CNN) |
| White Gaussian | 7.38 | 8.65 | 11.37 | ~0.4-0.5 s total |

---

## Repository Structure

```text
speech-enhancement-cnn-binary-masks/
|-- assets/
|   |-- energy_analysis.png       # Detected vs. missed speech cell energy histogram (300 DPI)
|   |-- spectrograms.png          # Six-panel qualitative comparison (babble, 0 dB, 300 DPI)
|   |-- system_pipeline.png       # End-to-end MaskNet architecture diagram (300 DPI)
|   `-- training_curves.png       # 30-epoch BCE loss and validation F1 curves (300 DPI)
|-- docs/
|   |-- Final_Report.pdf          # Final project report (7 pages)
|   `-- Project_Proposal.pdf      # Submitted project proposal (3 pages)
|-- outputs/
|   |-- masknet_final.pt          # Trained MaskNet checkpoint (weights, threshold 0.25, mean/std)
|   `-- run_log.txt               # Deterministic SEED=0 evaluation log
|-- src/
|   |-- __init__.py
|   |-- baseline.py               # Classical spectral subtraction (Boll, 1979)
|   |-- config.py                 # Central constants (STFT, LC=0 dB, SEED=0, training, paths)
|   |-- data.py                   # LibriSpeech dev-clean loader, noise synthesis, speaker split
|   |-- dsp.py                    # STFT, length-guarded iSTFT, SNR mixing, IBM, masking, SNR
|   |-- evaluate.py               # SNR table, 8 vs. 25 talker ablation, energy analysis
|   |-- figures.py                # 300-DPI plots, representative clip selector, WAV export
|   |-- model.py                  # Dilated MaskNet (250,081 params) and enhance() inference
|   `-- train.py                  # 30-epoch AdamW + OneCycleLR loop and val threshold sweep
|-- .gitignore
|-- demo_live.py                  # Offline CPU demo CLI (dataset clip or custom --wav)
|-- LICENSE                       # MIT License
|-- main.py                       # End-to-end pipeline runner (--skip-train supported)
|-- README.md
`-- requirements.txt              # Python dependencies
```

---

## Installation and Usage

### Setup

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

*Note:* `requirements.txt` pins `torch>=2.0,<2.9` and `torchaudio>=2.0,<2.9` to avoid the Windows `torchcodec` dependency change introduced in `torchaudio 2.9`.

### Running the Pipeline

LibriSpeech `dev-clean` (~322 MB) downloads automatically into `./data` on the first run.

```bash
# Reproduce all tables, figures, run log, and demo WAVs using the saved checkpoint
python main.py --skip-train

# Train from scratch (30 epochs; ~30 min on CPU, a few minutes on GPU) and evaluate
python main.py

# Shorter training run
python main.py --epochs 10
```

### Running the Offline Live Demo

```bash
# Default representative unseen test clip (index 1851, 8.0 s, 0 dB babble)
python demo_live.py

# White noise test clip
python demo_live.py --noise white --snr 0

# Enhance any custom mono or stereo WAV recording (auto-downmixed and resampled to 16 kHz)
python demo_live.py --wav path/to/recording.wav
```

All generated 16-bit PCM WAV files are saved under `outputs/live_demo/`.

---

## Limitations and Future Work

- **Noisy Phase Retention:** Magnitude-only masking reuses the unprocessed noisy STFT phase, which caps perceptual quality at low input SNR even under the oracle IBM (Kothapally and Hansen, 2022).
- **Hard Binary Boundaries:** Thresholding mask probabilities into strict 0/1 values leaves abrupt T-F transitions that can introduce subtle musical noise.
- **8-Talker Babble Mismatch:** Training solely on 25-talker babble prevents separating intrinsic difficulty from unseen-noise mismatch on the 8-talker ablation.
- **Synthetic Noise and Single Corpus:** Evaluation relies on LibriSpeech `dev-clean` mixed with programmatically generated white and babble noise rather than real recorded noisy environments.

Natural next steps include replacing the binary target with a soft Ideal Ratio Mask (IRM) or complex T-F mask (joint magnitude and phase refinement), adding perceptual evaluation metrics (PESQ and STOI), and training across diverse babble talker counts.

---

## Documentation

- [Final Project Report (`docs/Final_Report.pdf`)](docs/Final_Report.pdf)
- [Submitted Project Proposal (`docs/Project_Proposal.pdf`)](docs/Project_Proposal.pdf)

---

## References

1. Abdulatif, S., Cao, R., & Yang, B. (2024). CMGAN: Conformer-based metric-GAN for monaural speech enhancement. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 32, 2477-2493. `doi:10.1109/TASLP.2024.3393718` | [GitHub](https://github.com/ruizhecao96/CMGAN)
2. Bartolewska, J., Kacprzak, S., & Kowalczyk, K. (2022). Refining DNN-based mask estimation using CGMM-based EM algorithm for multi-channel noise reduction. *Proc. Interspeech 2022*, 2923-2927. `doi:10.21437/Interspeech.2022-10632`
3. Boll, S. (1979). Suppression of acoustic noise in speech using spectral subtraction. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 27(2), 113-120. `doi:10.1109/TASSP.1979.1163209`
4. Kothapally, V., & Hansen, J. H. L. (2022). SkipConvGAN: Monaural speech dereverberation using generative adversarial networks via complex time-frequency masking. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 30. `doi:10.1109/TASLP.2022.3155286`
5. Lu, Y.-X., Ai, Y., & Ling, Z.-H. (2023). MP-SENet: A speech enhancement model with parallel denoising of magnitude and phase spectra. *Proc. Interspeech 2023*, 3834-3838. `doi:10.21437/Interspeech.2023-1441` | [GitHub](https://github.com/yxlu-0102/MP-SENet)
6. Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). LibriSpeech: An ASR corpus based on public domain audio books. *Proc. IEEE ICASSP 2015*, 5206-5210. `doi:10.1109/ICASSP.2015.7178964` | [OpenSLR](https://www.openslr.org/12/)

---

## Acknowledgments and License

This project was developed for the *Introduction to Speech Processing* course taught by **Assoc. Prof. Dr. Gökay Dişken** at the Department of Artificial Intelligence Engineering, Faculty of Computer and Informatics, Adana Alparslan Türkeş Science and Technology University (ATÜ).

**AI Tool Usage Note:** AI coding assistants (Claude and Antigravity AI Assistant) were used for bounded tasks including drafting modular PyTorch boilerplate, auditing checkpoint loading and `SEED = 0` reproducibility, discussing experimental diagnostics, and structuring documentation and diagrams. Experimental design, execution, verification of all reported metrics and references, and final responsibility rest with the author.

Released under the [MIT License](LICENSE).

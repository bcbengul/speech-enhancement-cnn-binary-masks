"""Central configuration. Every other module imports from here."""

import torch

# ---- STFT ----
SR = 16000          # sampling rate
N_FFT = 512         # FFT size, power of 2
WIN = 400           # window length, 25 ms
HOP = 200           # hop length, 12.5 ms -> 50% overlap
WINDOW = torch.hann_window(WIN)
EPS = 1e-8          # guards log(0) and division by zero

# ---- Ideal binary mask ----
LC = 0.0            # local criterion threshold, in dB

# ---- Data ----
SEED = 0            # fixes global RNG so noise draws stay repeatable across runs
SECONDS = 3.0       # length of one training mixture
SNR_RANGE = (0, 10) # random SNR range for the mixtures, in dB
N_TRAIN = 1200
N_VAL = 200
N_BABBLE_SPEAKERS = 25

# ---- Model ----
CHANNELS = 48
DILATIONS = (1, 2, 4, 8)

# ---- Training ----
EPOCHS = 30
BATCH_SIZE = 16
LR = 2e-3
WEIGHT_DECAY = 1e-2

# ---- Spectral subtraction baseline ----
SS_ALPHA = 2.0      # over-subtraction factor
SS_BETA = 0.02      # spectral floor
SS_QUIET_FRAC = 0.10  # fraction of lowest-energy frames used for noise estimate

# ---- Paths ----
DATA_ROOT = "./data"
OUTPUT_DIR = "./outputs"
MODEL_PATH = "./outputs/masknet.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

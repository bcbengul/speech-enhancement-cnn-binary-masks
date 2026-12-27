"""Dataset: LibriSpeech loading, noise generation, speaker-disjoint split."""

import os
import random
from collections import defaultdict

import torch
import torchaudio
from torch.utils.data import TensorDataset, DataLoader

from .config import (SR, EPS, SECONDS, SNR_RANGE, N_BABBLE_SPEAKERS,
                     BATCH_SIZE, DATA_ROOT)
from .dsp import stft, mix_at_snr, ideal_binary_mask

_dataset = None


def get_dataset():
    """Load LibriSpeech dev-clean once and keep it."""
    global _dataset
    if _dataset is None:
        os.makedirs(DATA_ROOT, exist_ok=True)
        _dataset = torchaudio.datasets.LIBRISPEECH(
            root=DATA_ROOT, url="dev-clean", download=True)
    return _dataset


def load_utterance(index, seconds=SECONDS):
    """Load one utterance, convert to mono, crop or zero-pad to a fixed length."""
    ds = get_dataset()
    w = ds[index][0].mean(dim=0)
    L = int(SR * seconds)
    if w.shape[-1] < L:
        w = torch.nn.functional.pad(w, (0, L - w.shape[-1]))
    return w[:L]


def make_babble(n_speakers=N_BABBLE_SPEAKERS, seconds=SECONDS):
    """Babble noise built from overlapping talkers.

    With few speakers the individual voices stay separable, which makes the
    task artificially hard. Around 25 talkers the sum approaches a
    stationary noise floor, closer to real cafeteria babble.
    """
    ds = get_dataset()
    mix = sum(load_utterance(random.randint(0, len(ds) - 1), seconds)
              for _ in range(n_speakers))
    return mix / (mix.abs().max() + EPS)


def speaker_disjoint_split(seed=0):
    """Split by speaker ID, not by file order.

    A random file-level split would let the model learn the speaker instead
    of the speech, and the test score would not be meaningful.
    """
    ds = get_dataset()
    by_speaker = defaultdict(list)
    for i in range(len(ds)):
        by_speaker[ds[i][3]].append(i)

    speaker_ids = sorted(by_speaker)
    random.Random(seed).shuffle(speaker_ids)
    n = len(speaker_ids)
    tr_spk = speaker_ids[: int(.70 * n)]
    va_spk = speaker_ids[int(.70 * n): int(.85 * n)]
    te_spk = speaker_ids[int(.85 * n):]

    assert not (set(tr_spk) & set(va_spk) or set(tr_spk) & set(te_spk)
                or set(va_spk) & set(te_spk)), "speaker overlap"

    train_idx = [i for s in tr_spk for i in by_speaker[s]]
    val_idx = [i for s in va_spk for i in by_speaker[s]]
    test_idx = [i for s in te_spk for i in by_speaker[s]]
    return train_idx, val_idx, test_idx, (len(tr_spk), len(va_spk), len(te_spk))


def build_dataset(n_samples, indices, snr_range=SNR_RANGE, seed=0, verbose=True):
    """Generate mixtures and their ideal binary masks.

    Returns (X, M): log-magnitude spectrograms and the IBM targets.
    The noise is generated here, not downloaded: computing the IBM requires
    the clean speech and the noise to be known separately.
    """
    rng = random.Random(seed)
    X, M = [], []
    for k in range(n_samples):
        sp = load_utterance(rng.choice(indices))
        nz = torch.randn_like(sp) if k % 2 == 0 else make_babble()
        sp, noisy, nz = mix_at_snr(sp, nz, rng.uniform(*snr_range))
        S, Y, N = stft(sp), stft(noisy), stft(nz)
        X.append(torch.log(Y.abs() + EPS))
        M.append(ideal_binary_mask(S, N))
        if verbose and (k + 1) % 200 == 0:
            print(f"  {k + 1}/{n_samples}")
    return torch.stack(X), torch.stack(M)


def make_loaders(X_tr, M_tr, X_va, M_va, batch_size=BATCH_SIZE):
    """Normalise with the training statistics and wrap in DataLoaders."""
    mean, std = X_tr.mean(), X_tr.std()

    def prepare(X, M):
        return TensorDataset(((X - mean) / std).unsqueeze(1), M.unsqueeze(1))

    train_loader = DataLoader(prepare(X_tr, M_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(prepare(X_va, M_va), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, mean, std

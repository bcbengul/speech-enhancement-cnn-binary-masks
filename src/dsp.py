"""Signal processing: STFT, mixing, ideal binary mask, masking, SNR."""

import torch

from .config import SR, N_FFT, WIN, HOP, WINDOW, EPS, LC


def stft(x):
    """Complex STFT of a 1-D waveform."""
    return torch.stft(x, N_FFT, HOP, WIN, WINDOW, return_complex=True)


def istft(X, length):
    """Inverse STFT.

    `length` is required. Without it the output shifts by a few samples
    and every SNR measurement becomes meaningless.
    """
    return torch.istft(X, N_FFT, HOP, WIN, WINDOW, length=length)


def mix_at_snr(speech, noise, snr_db):
    """Scale the noise to reach the target SNR and add it to the speech.

    Returns (speech, mixture, scaled_noise).
    """
    scale = (speech.norm() / (noise.norm() + EPS)) * 10 ** (-snr_db / 20)
    noise = scale * noise
    return speech, speech + noise, noise


def ideal_binary_mask(S, N, lc=LC):
    """IBM: a cell is kept when its local SNR is above the threshold.

    S and N are the complex spectra of the clean speech and the noise.
    """
    local_snr = 20 * torch.log10(S.abs() / (N.abs() + EPS) + EPS)
    return (local_snr > lc).float()


def apply_mask(Y, mask, length):
    """Mask the magnitude of Y and reuse its phase, then synthesise."""
    return istft(mask * Y.abs() * torch.exp(1j * Y.angle()), length)


def snr(reference, estimate):
    """Signal-to-noise ratio in dB. Both signals are cropped to equal length."""
    L = min(len(reference), len(estimate))
    reference, estimate = reference[:L], estimate[:L]
    return 10 * torch.log10(
        reference.pow(2).sum() / ((reference - estimate).pow(2).sum() + EPS)
    )

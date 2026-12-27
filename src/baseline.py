"""Classical baseline: spectral subtraction (Boll, 1979)."""

import torch

from .config import SS_ALPHA, SS_BETA, SS_QUIET_FRAC
from .dsp import stft, istft


def spectral_subtraction(noisy, alpha=SS_ALPHA, beta=SS_BETA,
                         quiet_frac=SS_QUIET_FRAC):
    """Estimate the noise from the lowest-energy frames and subtract it.

    A voice activity detector is not used; the noise magnitude comes from
    the quietest frames of the recording. `alpha` is the over-subtraction
    factor and `beta` the spectral floor that limits musical noise.
    """
    Y = stft(noisy)
    mag = Y.abs()

    frame_energy = mag.pow(2).sum(dim=0)
    k = max(1, int(quiet_frac * len(frame_energy)))
    quiet = torch.topk(frame_energy, k, largest=False).indices
    noise_mag = mag[:, quiet].mean(dim=1, keepdim=True)

    est = torch.maximum(mag - alpha * noise_mag, beta * mag)
    return istft(est * torch.exp(1j * Y.angle()), len(noisy))

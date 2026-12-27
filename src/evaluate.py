"""Evaluation: SNR comparison, babble ablation, energy analysis."""

import random

import torch

from .config import DEVICE
from .dsp import stft, mix_at_snr, ideal_binary_mask, apply_mask, snr
from .data import load_utterance, make_babble
from .model import enhance
from .baseline import spectral_subtraction


def _mixture(rng, test_idx, noise_type, snr_db, n_speakers=25, seconds=None):
    """Build one test mixture with the requested noise type."""
    sp = load_utterance(rng.choice(test_idx)) if seconds is None \
        else load_utterance(rng.choice(test_idx), seconds)
    if noise_type == "white":
        nz = torch.randn_like(sp)
    else:
        nz = make_babble(n_speakers) if seconds is None \
            else make_babble(n_speakers, seconds)
    return mix_at_snr(sp, nz, snr_db)


def compare_methods(model, mean, std, threshold, test_idx,
                    noise_types=("white", "babble"), snr_levels=(0, 10),
                    n_test=20, seed=99, device=DEVICE, verbose=True):
    """Compare the CNN with spectral subtraction and the ideal mask.

    Returns {(noise_type, snr_db): (input, specsub, cnn, oracle, f1)}.
    """
    results = {}
    if verbose:
        print(f"\n{'noise':<8}{'SNRin':>7}{'noisy':>8}{'SpecSub':>9}"
              f"{'CNN':>8}{'oracle':>8}{'F1':>7}")
        print("-" * 55)

    for nt in noise_types:
        for s_db in snr_levels:
            rng = random.Random(seed)
            acc = [0.0] * 5
            for _ in range(n_test):
                sp, noisy, nz = _mixture(rng, test_idx, nt, s_db)
                est, mask = enhance(model, noisy, mean, std, threshold, device)
                ss = spectral_subtraction(noisy)
                ibm = ideal_binary_mask(stft(sp), stft(nz))
                orc = apply_mask(stft(noisy), ibm, len(sp))

                tp = ((mask == 1) & (ibm == 1)).sum()
                fp = ((mask == 1) & (ibm == 0)).sum()
                fn = ((mask == 0) & (ibm == 1)).sum()

                acc[0] += snr(sp, noisy).item()
                acc[1] += snr(sp, ss).item()
                acc[2] += snr(sp, est).item()
                acc[3] += snr(sp, orc).item()
                acc[4] += (2 * tp / (2 * tp + fp + fn + 1e-9)).item()

            vals = tuple(v / n_test for v in acc)
            results[(nt, s_db)] = vals
            if verbose:
                print(f"{nt:<8}{s_db:>7}{vals[0]:>8.2f}{vals[1]:>9.2f}"
                      f"{vals[2]:>8.2f}{vals[3]:>8.2f}{vals[4]:>7.3f}")
    return results


def babble_ablation(model, mean, std, threshold, test_idx,
                    speaker_counts=(8, 25), snr_levels=(0, 10),
                    n_test=20, seed=99, device=DEVICE, verbose=True):
    """How the number of talkers in the babble changes the task.

    The model is trained on 25-talker babble, so the 8-talker case is also
    an unseen noise character. Both effects are present and cannot be
    separated from this experiment alone.
    """
    results = {}
    if verbose:
        print(f"\n{'talkers':<9}{'SNRin':>7}{'IBM pos%':>10}{'SpecSub':>9}"
              f"{'CNN':>8}{'oracle':>8}{'F1':>7}")
        print("-" * 58)

    for n_talk in speaker_counts:
        for s_db in snr_levels:
            rng = random.Random(seed)
            acc = [0.0] * 6
            for _ in range(n_test):
                sp, noisy, nz = _mixture(rng, test_idx, "babble", s_db, n_talk)
                est, mask = enhance(model, noisy, mean, std, threshold, device)
                ibm = ideal_binary_mask(stft(sp), stft(nz))
                orc = apply_mask(stft(noisy), ibm, len(sp))

                tp = ((mask == 1) & (ibm == 1)).sum()
                fp = ((mask == 1) & (ibm == 0)).sum()
                fn = ((mask == 0) & (ibm == 1)).sum()

                acc[0] += snr(sp, noisy).item()
                acc[1] += snr(sp, spectral_subtraction(noisy)).item()
                acc[2] += snr(sp, est).item()
                acc[3] += snr(sp, orc).item()
                acc[4] += (2 * tp / (2 * tp + fp + fn + 1e-9)).item()
                acc[5] += ibm.mean().item()

            vals = tuple(v / n_test for v in acc)
            results[(n_talk, s_db)] = vals
            if verbose:
                print(f"{n_talk:<9}{s_db:>7}{vals[5] * 100:>9.1f}%{vals[1]:>9.2f}"
                      f"{vals[2]:>8.2f}{vals[3]:>8.2f}{vals[4]:>7.3f}")
    return results


def energy_analysis(model, mean, std, threshold, test_idx,
                    n_test=20, seed=7, device=DEVICE, verbose=True):
    """Why mask accuracy and SNR gain disagree.

    F1 weights every cell equally, SNR weights by energy. The cells the
    model misses are mostly low-energy ones, so they cost little SNR.
    """
    rng = random.Random(seed)
    hit, miss = [], []
    for _ in range(n_test):
        sp, noisy, nz = _mixture(rng, test_idx, "babble", 0)
        _, mask = enhance(model, noisy, mean, std, threshold, device)
        ibm = ideal_binary_mask(stft(sp), stft(nz))
        energy = stft(sp).abs().pow(2)
        hit.append(energy[(ibm == 1) & (mask == 1)])
        miss.append(energy[(ibm == 1) & (mask == 0)])

    hit, miss = torch.cat(hit), torch.cat(miss)
    total = hit.sum() + miss.sum()
    stats = {
        "cells_detected": len(hit),
        "cells_missed": len(miss),
        "detection_rate": len(hit) / (len(hit) + len(miss)),
        "energy_captured": (hit.sum() / total).item(),
        "median_ratio": (hit.median() / miss.median()).item(),
        "hit_energies": hit,
        "miss_energies": miss,
    }

    if verbose:
        print(f"\nSpeech cells detected : {stats['cells_detected']:>8}  "
              f"({stats['detection_rate']:.1%} of cells)")
        print(f"Speech cells missed   : {stats['cells_missed']:>8}")
        print(f"Energy captured       : {stats['energy_captured']:.1%} "
              f"of total clean-speech energy")
        print(f"Median energy ratio   : missed cells are "
              f"{stats['median_ratio']:.1f}x weaker")
    return stats

"""Figures and demo audio for the report and the presentation."""

import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchaudio

from .config import SR, EPS, OUTPUT_DIR, DEVICE
from .dsp import stft, mix_at_snr, ideal_binary_mask, apply_mask, snr
from .data import load_utterance, make_babble
from .model import enhance
from .baseline import spectral_subtraction


def _db(X, floor=80):
    m = 20 * torch.log10(X.abs() + EPS)
    return m.clamp(min=m.max() - floor).numpy()


def spectrogram_figure(model, mean, std, threshold, test_idx,
                       out_dir=OUTPUT_DIR, device=DEVICE):
    """Six panels: clean, noisy, spectral subtraction, IBM, CNN mask, CNN output."""
    os.makedirs(out_dir, exist_ok=True)
    sp = load_utterance(test_idx[0])
    sp, noisy, nz = mix_at_snr(sp, make_babble(), 0)

    cnn_out, cnn_mask = enhance(model, noisy, mean, std, threshold, device)
    ss_out = spectral_subtraction(noisy)
    ibm = ideal_binary_mask(stft(sp), stft(nz))

    ext = [0, len(sp) / SR, 0, SR / 2000]
    panels = [
        (_db(stft(sp)), "Clean", "magma"),
        (_db(stft(noisy)), "Noisy (babble, 0 dB)", "magma"),
        (_db(stft(ss_out)), "Spectral subtraction", "magma"),
        (ibm.numpy(), "Ideal binary mask", "gray"),
        (cnn_mask.numpy(), "CNN estimated mask", "gray"),
        (_db(stft(cnn_out)), "CNN enhanced", "magma"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 7))
    for ax, (data, title, cmap) in zip(axes.ravel(), panels):
        ax.imshow(data, origin="lower", aspect="auto", extent=ext, cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Freq (kHz)")
    plt.tight_layout()
    path = os.path.join(out_dir, "spectrograms.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def training_curves(history, out_dir=OUTPUT_DIR):
    """Loss and validation F1 against the epoch."""
    os.makedirs(out_dir, exist_ok=True)
    tr = [h[0] for h in history]
    va = [h[1] for h in history]
    f1 = [h[3] for h in history]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(tr, label="train")
    ax[0].plot(va, label="val")
    ax[0].set_title("Binary cross-entropy loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[0].grid(alpha=.3)
    ax[1].plot(f1, color="tab:green")
    ax[1].set_title("Validation F1")
    ax[1].set_xlabel("epoch")
    ax[1].grid(alpha=.3)
    plt.tight_layout()
    path = os.path.join(out_dir, "training_curves.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def energy_figure(stats, out_dir=OUTPUT_DIR):
    """Histogram showing that the missed cells carry little energy."""
    os.makedirs(out_dir, exist_ok=True)
    hit, miss = stats["hit_energies"], stats["miss_energies"]

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = torch.logspace(-10, 1, 60)
    ax.hist(hit.numpy(), bins=bins, alpha=.65, label="detected", color="#2E74B5")
    ax.hist(miss.numpy(), bins=bins, alpha=.65, label="missed", color="#C55A11")
    ax.set_xscale("log")
    ax.set_xlabel("Clean speech energy per T-F cell")
    ax.set_ylabel("Number of cells")
    ax.set_title("Missed cells are concentrated at low energy")
    ax.legend()
    ax.grid(alpha=.3)
    plt.tight_layout()
    path = os.path.join(out_dir, "energy_analysis.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def find_representative_clip(model, mean, std, threshold, test_idx,
                             target_ss, target_cnn, seconds=8.0,
                             n_candidates=15, device=DEVICE, verbose=True):
    """Pick the demo clip whose gains are closest to the reported averages.

    This is the opposite of cherry-picking: the clip chosen is the one that
    represents the mean result, not the best case.
    """
    from .data import get_dataset
    ds = get_dataset()
    candidates = [i for i in test_idx
                  if ds[i][0].shape[-1] >= SR * seconds][:n_candidates]

    rows = []
    for i in candidates:
        sp = load_utterance(i, seconds)
        sp, noisy, nz = mix_at_snr(sp, make_babble(seconds=seconds), 0)
        g_ss = snr(sp, spectral_subtraction(noisy)).item()
        g_cnn = snr(sp, enhance(model, noisy, mean, std, threshold, device)[0]).item()
        rows.append((abs(g_ss - target_ss) + abs(g_cnn - target_cnn), i, g_ss, g_cnn))
        if verbose:
            print(f"  idx {i:5d}   SpecSub {g_ss:6.2f} dB   CNN {g_cnn:6.2f} dB")

    rows.sort()
    if verbose:
        print(f"\nSelected index {rows[0][1]} "
              f"(SpecSub {rows[0][2]:.2f} dB, CNN {rows[0][3]:.2f} dB)")
    return rows[0][1]


def export_demo_audio(model, mean, std, threshold, demo_idx,
                      seconds=8.0, out_dir=None, device=DEVICE, verbose=True):
    """Write clean / noisy / specsub / cnn / oracle for both noise types."""
    out_dir = out_dir or os.path.join(OUTPUT_DIR, "demo")
    os.makedirs(out_dir, exist_ok=True)
    paths = []

    for noise_name in ["white", "babble"]:
        sp = load_utterance(demo_idx, seconds)
        nz = (torch.randn_like(sp) if noise_name == "white"
              else make_babble(seconds=seconds))
        sp, noisy, nz = mix_at_snr(sp, nz, 0)

        cnn_out, _ = enhance(model, noisy, mean, std, threshold, device)
        ss_out = spectral_subtraction(noisy)
        orc_out = apply_mask(stft(noisy), ideal_binary_mask(stft(sp), stft(nz)), len(sp))

        if verbose:
            print(f"\n=== {noise_name.upper()} NOISE, 0 dB ===")
        for tag, sig in [("1_clean", sp), ("2_noisy", noisy), ("3_specsub", ss_out),
                         ("4_cnn", cnn_out), ("5_oracle", orc_out)]:
            path = os.path.join(out_dir, f"{noise_name}_{tag}.wav")
            torchaudio.save(path, (sig / sig.abs().max()).unsqueeze(0), SR,
                            encoding="PCM_S", bits_per_sample=16)
            paths.append(path)
            if verbose and tag != "1_clean":
                print(f"{tag}   SNR = {snr(sp, sig):.2f} dB")
    return paths

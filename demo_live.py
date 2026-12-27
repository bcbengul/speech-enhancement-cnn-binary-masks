"""Lightweight offline demo for live presentation playback.

    python demo_live.py                                 # dataset test clip
    python demo_live.py --noise white --snr 0           # white noise clip
    python demo_live.py --wav recording.wav             # custom mono/stereo WAV
"""

import argparse
import os
import random
import time
import warnings

import torch
import torchaudio

# Suppress torchaudio 2.8 -> 2.9 deprecation chatter during live demo playback.
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")

from src.baseline import spectral_subtraction
from src.config import EPS, OUTPUT_DIR, SEED, SR
from src.data import load_utterance, make_babble
from src.dsp import apply_mask, ideal_binary_mask, mix_at_snr, snr, stft
from src.model import MaskNet, enhance


def _load_checkpoint(checkpoint_path):
    """Load saved weights, threshold, and normalisation stats on CPU."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = MaskNet()
    model.load_state_dict(ckpt["model"])
    model.eval()
    threshold = float(ckpt["threshold"])
    mean = torch.as_tensor(ckpt["mean"], dtype=torch.float32)
    std = torch.as_tensor(ckpt["std"], dtype=torch.float32)
    return model, mean, std, threshold


def _save_pcm16(path, sig):
    """Normalise peak to avoid clipping and write 16-bit PCM WAV."""
    peak = sig.abs().max()
    norm = sig / (peak + EPS) if peak > 0 else sig
    torchaudio.save(path, norm.unsqueeze(0), SR,
                    encoding="PCM_S", bits_per_sample=16)


def _run_dataset_mode(args, model, mean, std, threshold, out_dir):
    random.seed(SEED)
    torch.manual_seed(SEED)

    t0 = time.perf_counter()
    sp = load_utterance(args.index, args.seconds)
    nz = (torch.randn_like(sp) if args.noise == "white"
          else make_babble(seconds=args.seconds))
    sp, noisy, nz = mix_at_snr(sp, nz, args.snr)

    t_ss = time.perf_counter()
    ss_out = spectral_subtraction(noisy)
    ss_ms = (time.perf_counter() - t_ss) * 1000.0

    t_cnn = time.perf_counter()
    cnn_out, _ = enhance(model, noisy, mean, std, threshold, torch.device("cpu"))
    cnn_ms = (time.perf_counter() - t_cnn) * 1000.0

    ibm = ideal_binary_mask(stft(sp), stft(nz))
    orc_out = apply_mask(stft(noisy), ibm, len(sp))

    prefix = f"{args.noise}"
    files = [
        (f"{prefix}_1_clean.wav", sp),
        (f"{prefix}_2_noisy.wav", noisy),
        (f"{prefix}_3_specsub.wav", ss_out),
        (f"{prefix}_4_cnn.wav", cnn_out),
        (f"{prefix}_5_oracle.wav", orc_out),
    ]
    for name, sig in files:
        _save_pcm16(os.path.join(out_dir, name), sig)

    total_s = time.perf_counter() - t0
    print(f"Dataset clip index : {args.index} ({args.seconds:.1f} s, {args.noise}, {args.snr:.1f} dB)")
    print(f"Input SNR          : {snr(sp, noisy):6.2f} dB")
    print(f"Spectral sub. SNR  : {snr(sp, ss_out):6.2f} dB  ({ss_ms:.1f} ms)")
    print(f"CNN MaskNet SNR    : {snr(sp, cnn_out):6.2f} dB  ({cnn_ms:.1f} ms)")
    print(f"Oracle IBM SNR     : {snr(sp, orc_out):6.2f} dB")
    print(f"Total elapsed      : {total_s:.2f} s")
    print(f"Saved 16-bit WAVs  : {out_dir}")


def _run_wav_mode(args, model, mean, std, threshold, out_dir):
    if not os.path.exists(args.wav):
        raise FileNotFoundError(f"Input WAV not found: {args.wav}")

    t0 = time.perf_counter()
    wav, orig_sr = torchaudio.load(args.wav)
    # Downmix multi-channel recordings and resample to match STFT parameters.
    sig = wav.mean(dim=0)
    if orig_sr != SR:
        sig = torchaudio.functional.resample(sig, orig_sr, SR)

    t_ss = time.perf_counter()
    ss_out = spectral_subtraction(sig)
    ss_ms = (time.perf_counter() - t_ss) * 1000.0

    t_cnn = time.perf_counter()
    cnn_out, _ = enhance(model, sig, mean, std, threshold, torch.device("cpu"))
    cnn_ms = (time.perf_counter() - t_cnn) * 1000.0

    stem = os.path.splitext(os.path.basename(args.wav))[0]
    _save_pcm16(os.path.join(out_dir, f"{stem}_1_input.wav"), sig)
    _save_pcm16(os.path.join(out_dir, f"{stem}_2_specsub.wav"), ss_out)
    _save_pcm16(os.path.join(out_dir, f"{stem}_3_cnn.wav"), cnn_out)

    total_s = time.perf_counter() - t0
    dur = len(sig) / SR
    print(f"Custom WAV         : {args.wav} ({orig_sr} Hz -> {SR} Hz, {dur:.2f} s)")
    print(f"Spectral sub. time : {ss_ms:.1f} ms")
    print(f"CNN MaskNet time   : {cnn_ms:.1f} ms")
    print(f"Total elapsed      : {total_s:.2f} s")
    print(f"Saved 16-bit WAVs  : {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Offline live demo for MaskNet speech enhancement.")
    parser.add_argument("--index", type=int, default=1851,
                        help="LibriSpeech dev-clean utterance index (default: 1851)")
    parser.add_argument("--noise", choices=["babble", "white"], default="babble",
                        help="noise type for dataset mode (default: babble)")
    parser.add_argument("--snr", type=float, default=0.0,
                        help="input SNR in dB for dataset mode (default: 0.0)")
    parser.add_argument("--seconds", type=float, default=8.0,
                        help="clip duration in seconds for dataset mode (default: 8.0)")
    parser.add_argument("--wav", type=str, default=None,
                        help="optional custom WAV file to enhance directly")
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(OUTPUT_DIR, "masknet_final.pt"),
                        help="saved checkpoint path")
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join(OUTPUT_DIR, "live_demo"),
                        help="output directory for 16-bit PCM WAV files")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model, mean, std, threshold = _load_checkpoint(args.checkpoint)

    if args.wav:
        _run_wav_mode(args, model, mean, std, threshold, args.out_dir)
    else:
        _run_dataset_mode(args, model, mean, std, threshold, args.out_dir)


if __name__ == "__main__":
    main()

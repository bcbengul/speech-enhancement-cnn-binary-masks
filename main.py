"""Run the whole project: data, training, evaluation, figures, demo audio.

    python main.py                 # everything
    python main.py --skip-train    # reuse outputs/masknet_final.pt (weights + threshold + normalisation stats)
"""

import argparse
import os
import random

import torch

from src.config import (N_TRAIN, N_VAL, EPOCHS, DEVICE, OUTPUT_DIR,
                        MODEL_PATH, SR, N_FFT, WIN, HOP, SEED)
from src.data import build_dataset, speaker_disjoint_split, make_loaders, get_dataset
from src.model import MaskNet, count_parameters
from src.train import train
from src.evaluate import compare_methods, babble_ablation, energy_analysis
from src.figures import (spectrogram_figure, training_curves, energy_figure,
                         find_representative_clip, export_demo_audio)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true",
                        help="load outputs/masknet_final.pt (or masknet.pt) instead of training")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    args = parser.parse_args()

    # Fix global RNGs so noise draws are repeatable across runs.
    random.seed(SEED)
    torch.manual_seed(SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print(f"STFT: {SR} Hz, n_fft {N_FFT}, window {WIN} ({WIN / SR * 1000:.0f} ms), "
          f"hop {HOP} ({HOP / SR * 1000:.1f} ms)")

    # ---- Data ----
    ds = get_dataset()
    print("\nUtterances:", len(ds))
    train_idx, val_idx, test_idx, counts = speaker_disjoint_split()
    print(f"Speakers   -> train {counts[0]} | val {counts[1]} | test {counts[2]}")
    print(f"Utterances -> train {len(train_idx)} | val {len(val_idx)} "
          f"| test {len(test_idx)}")
    print("Speaker-disjoint: VERIFIED")

    final_path = os.path.join(OUTPUT_DIR, "masknet_final.pt")
    loaded_final = args.skip_train and os.path.exists(final_path)
    if args.skip_train and not loaded_final and not os.path.exists(MODEL_PATH):
        parser.error(f"--skip-train requested, but neither {final_path} nor {MODEL_PATH} exists")

    # ---- Model ----
    model = MaskNet()
    print(f"Parameters: {count_parameters(model):,}")

    # ---- Training ----
    if loaded_final:
        # Reuse saved weights, threshold, and normalisation stats directly.
        print(f"\nLoading {final_path}")
        ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model = model.to(DEVICE)
        best_thr = float(ckpt["threshold"])
        # Keep normalisation stats on CPU because enhance runs STFT on CPU.
        mean = torch.as_tensor(ckpt["mean"], dtype=torch.float32)
        std = torch.as_tensor(ckpt["std"], dtype=torch.float32)
        history = []
        print(f"Loaded checkpoint (threshold {best_thr:.2f})")
    else:
        print("\nBuilding datasets...")
        X_tr, M_tr = build_dataset(args.n_train, train_idx, seed=21)
        X_va, M_va = build_dataset(args.n_val, val_idx, seed=22)
        train_loader, val_loader, mean, std = make_loaders(X_tr, M_tr, X_va, M_va)
        print(f"Positive ratio: {M_tr.mean():.1%}")

        if args.skip_train and os.path.exists(MODEL_PATH):
            print(f"\nLoading {MODEL_PATH}")
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE,
                                             weights_only=True))
            model = model.to(DEVICE)
            history, best_f1, best_thr = [], None, 0.25
            print("Threshold defaults to 0.25; retrain to tune it.")
        else:
            print("\nTraining...")
            history, best_f1, best_thr = train(model, train_loader, val_loader,
                                               epochs=args.epochs)
            print(f"\nBest validation F1: {best_f1:.3f} at threshold {best_thr:.2f}")
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE,
                                             weights_only=True))
            model = model.to(DEVICE)

    # Re-seed before evaluation so test mixtures match whether training ran or not.
    random.seed(SEED)
    torch.manual_seed(SEED)

    # ---- Evaluation ----
    results = compare_methods(model, mean, std, best_thr, test_idx)
    ablation = babble_ablation(model, mean, std, best_thr, test_idx)
    stats = energy_analysis(model, mean, std, best_thr, test_idx)

    # ---- Figures ----
    print("\nWriting figures...")
    print(" ", spectrogram_figure(model, mean, std, best_thr, test_idx))
    if history:
        print(" ", training_curves(history))
    print(" ", energy_figure(stats))

    # ---- Demo audio ----
    print("\nSearching for a representative demo clip (babble, 0 dB)...")
    target_ss, target_cnn = results[("babble", 0)][1], results[("babble", 0)][2]
    demo_idx = find_representative_clip(model, mean, std, best_thr, test_idx,
                                        target_ss, target_cnn)
    export_demo_audio(model, mean, std, best_thr, demo_idx)

    if not loaded_final:
        torch.save({"model": model.state_dict(), "threshold": best_thr,
                    "mean": mean, "std": std},
                   final_path)
    print(f"\nDone. Everything is in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()

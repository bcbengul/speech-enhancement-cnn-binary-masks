"""Training loop and threshold tuning."""

import torch
import torch.nn as nn

from .config import EPOCHS, LR, WEIGHT_DECAY, DEVICE, MODEL_PATH


def best_threshold(probs, targets, lo=0.20, hi=0.81, step=0.05):
    """Pick the decision threshold that maximises F1 on the validation set."""
    best = (0.5, 0.0)
    for t in torch.arange(lo, hi, step):
        pred = (probs > t).float()
        tp = ((pred == 1) & (targets == 1)).sum()
        fp = ((pred == 1) & (targets == 0)).sum()
        fn = ((pred == 0) & (targets == 1)).sum()
        f1 = (2 * tp / (2 * tp + fp + fn + 1e-9)).item()
        if f1 > best[1]:
            best = (t.item(), f1)
    return best


@torch.no_grad()
def collect_predictions(model, loader, device=DEVICE):
    model.eval()
    probs, targets = [], []
    for x, m in loader:
        probs.append(torch.sigmoid(model(x.to(device))).cpu())
        targets.append(m)
    return torch.cat(probs), torch.cat(targets)


def train(model, train_loader, val_loader, epochs=EPOCHS, lr=LR,
          weight_decay=WEIGHT_DECAY, device=DEVICE, model_path=MODEL_PATH,
          verbose=True):
    """Train the mask estimator.

    Returns (history, best_f1, best_threshold). History holds one tuple per
    epoch: (train_loss, val_loss, accuracy, f1).
    """
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, steps_per_epoch=len(train_loader), epochs=epochs)

    history, best_f1, best_thr = [], 0.0, 0.5

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, m in train_loader:
            x, m = x.to(device), m.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), m)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_loader.dataset)

        probs, targets = collect_predictions(model, val_loader, device)
        thr, f1 = best_threshold(probs, targets)
        val_loss = criterion(torch.logit(probs.clamp(1e-6, 1 - 1e-6)), targets).item()
        acc = ((probs > thr).float() == targets).float().mean().item()
        history.append((train_loss, val_loss, acc, f1))

        flag = ""
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
            torch.save(model.state_dict(), model_path)
            flag = "  <- saved"

        if verbose:
            print(f"Epoch {epoch:02d} | train {train_loss:.4f} | val {val_loss:.4f} "
                  f"| thr {thr:.2f} | acc {acc:.3f} | F1 {f1:.3f}{flag}")

    return history, best_f1, best_thr

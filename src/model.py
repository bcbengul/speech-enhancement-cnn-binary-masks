"""The mask estimation network."""

import torch
import torch.nn as nn

from .config import CHANNELS, DILATIONS, EPS
from .dsp import stft, apply_mask


class MaskNet(nn.Module):
    """Fully convolutional network: input and output have the same size.

    No pooling, so every time-frequency cell keeps its position. The
    dilation factors 1-2-4-8 widen the receptive field along the frequency
    axis, which is what separating one talker from a noise background needs.
    """

    def __init__(self, ch=CHANNELS):
        super().__init__()

        def block(cin, cout, dilation):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        d1, d2, d3, d4 = DILATIONS
        self.body = nn.Sequential(
            block(1, ch, d1),
            block(ch, ch * 2, d2),
            block(ch * 2, ch * 2, d3),
            block(ch * 2, ch * 2, d4),
            block(ch * 2, ch, d1),
        )
        # Logits: the sigmoid lives inside the loss function
        self.head = nn.Conv2d(ch, 1, 1)

    def forward(self, x):
        return self.head(self.body(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def enhance(model, noisy, mean, std, threshold, device):
    """Full inference: noisy waveform -> estimated mask -> enhanced waveform.

    Returns (enhanced_waveform, estimated_mask).
    """
    model.eval()
    Y = stft(noisy)
    X = ((torch.log(Y.abs() + EPS) - mean) / std).unsqueeze(0).unsqueeze(0).to(device)
    prob = torch.sigmoid(model(X))[0, 0].cpu()
    mask = (prob > threshold).float()
    return apply_mask(Y, mask, len(noisy)), mask

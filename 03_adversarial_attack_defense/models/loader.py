"""Load the WideResNet34-FSR checkpoint used for the Stage 1 evaluation."""

from pathlib import Path

import torch
from torch import nn

from models.wideresnet34_fsr import WideResNet34_FSR


DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / 'checkpoints' / 'stage_1.pth'


class Stage1Wrapper(nn.Module):
    """Return class logits with the feature separation module in evaluation mode."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        logits, *_ = self.net(x, is_eval=True)
        return logits


def build_stage1(device, ckpt=None):
    net = WideResNet34_FSR(tau=0.1, num_classes=10, image_size=(32, 32)).to(device)
    state = torch.load(ckpt or DEFAULT_CHECKPOINT, map_location=device, weights_only=False)
    sd = state.get('net', state.get('state_dict', state))
    net.load_state_dict(sd)
    return Stage1Wrapper(net).eval()

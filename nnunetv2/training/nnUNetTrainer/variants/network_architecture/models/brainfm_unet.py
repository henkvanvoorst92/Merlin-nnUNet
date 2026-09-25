"""
BrainFM (https://github.com/jhuldr/BrainFM) as an nnU-Net segmentation network.

BrainFM releases a feature extractor: Trainer/models/unet3d/model.py -> UNet3D, configured
(default_train.yaml + demo_test.yaml) as UNet3D(in_channels=1, f_maps=64, layer_order='gcl',
num_groups=8, num_levels=6), weights in ckp/brainfm_pretrained.pth under the "model" key. Its
own class is imported (not reimplemented) because the checkpoint is a state_dict of exactly
those modules, so $BRAINFM_REPO or PYTHONPATH must point at a checkout.

Caveat: pretrained on brain MRI at 1 mm with max-normalized intensities, so CTA is a real
domain shift - a decent multi-scale init, not foundation-model behaviour.
"""

import os
import sys
from typing import List

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.fm_unet_decoder import (
    FeaturePyramidUNetDecoder,
    adapt_first_conv,
    load_pretrained_state_dict,
    probe_encoder,
)

BRAINFM_REPO_ENV = "BRAINFM_REPO"
BRAINFM_WEIGHTS_ENV = "BRAINFM_WEIGHTS"
BRAINFM_WEIGHTS_FILENAME = "brainfm_pretrained.pth"
BRAINFM_URL = "https://github.com/jhuldr/BrainFM"

# cfgs/trainer/default_train.yaml + cfgs/trainer/test/demo_test.yaml
BRAINFM_UNET_KWARGS = dict(f_maps=64, layer_order="gcl", num_groups=8, num_levels=6)


def _import_brainfm_unet3d():
    """Import UNet3D from a BrainFM checkout, with a message that says what to do if absent."""
    repo = os.environ.get(BRAINFM_REPO_ENV, None)
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    try:
        from Trainer.models.unet3d.model import UNet3D  # noqa: E402
    except ImportError as e:
        raise ImportError(
            f"could not import BrainFM's UNet3D ({e}). Clone {BRAINFM_URL} and point "
            f"{BRAINFM_REPO_ENV} at the checkout (the directory that contains Trainer/), or "
            f"put it on PYTHONPATH."
        )
    return UNet3D


def find_brainfm_weights(weights_path: str = None) -> str:
    """brainfm_pretrained.pth is distributed over OneDrive, so it cannot be fetched here."""
    repo = os.environ.get(BRAINFM_REPO_ENV, "")
    candidates = [
        weights_path,
        os.environ.get(BRAINFM_WEIGHTS_ENV, None),
        os.path.join(repo, "ckp", BRAINFM_WEIGHTS_FILENAME) if repo else None,
        os.path.join(os.path.dirname(__file__), BRAINFM_WEIGHTS_FILENAME),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"could not find BrainFM's {BRAINFM_WEIGHTS_FILENAME}. Download it from the OneDrive "
        f"link in {BRAINFM_URL} and either pass --pretrained_weights, set "
        f"{BRAINFM_WEIGHTS_ENV}, or place it in ${BRAINFM_REPO_ENV}/ckp/. "
        f"Looked at: {[c for c in candidates if c]}"
    )


class BrainFMEncoder(nn.Module):
    """BrainFM's UNet3D encoder path, returning one feature map per level (its own forward
    only yields the final 64-channel map)."""

    def __init__(self, num_input_channels: int = 1, **unet_kwargs):
        super().__init__()
        UNet3D = _import_brainfm_unet3d()
        # 1 input channel so the pretrained stem loads; adapt_input_channels() fixes it after
        self.unet = UNet3D(in_channels=1, **{**BRAINFM_UNET_KWARGS, **unet_kwargs})
        self.num_input_channels = num_input_channels

    def load_pretrained(self, weights_path: str = None, verbose: bool = True):
        # keys arrive as e.g. "model" -> "backbone.encoders.0...."; the loader strips prefixes
        checkpoint = torch.load(find_brainfm_weights(weights_path), map_location="cpu")
        return load_pretrained_state_dict(self.unet, checkpoint, verbose=verbose)

    def adapt_input_channels(self):
        if self.num_input_channels == 1:
            return
        first = self.unet.encoders[0]
        for name, module in first.named_modules():
            if isinstance(module, nn.Conv3d):
                parent = first
                *path, leaf = name.split(".")
                for part in path:
                    parent = getattr(parent, part)
                setattr(parent, leaf, adapt_first_conv(module, self.num_input_channels))
                return
        raise RuntimeError("no Conv3d found in BrainFM's first encoder block")

    def forward(self, x) -> List[torch.Tensor]:
        feats = []
        for encoder in self.unet.encoders:
            x = encoder(x)
            feats.append(x)
        return feats  # highest resolution first


class BrainFMUnet(nn.Module):
    """BrainFM encoder + nnU-Net style decoder with deep supervision."""

    def __init__(
        self,
        num_input_channels: int,
        num_output_channels: int,
        patch_size,
        enable_deep_supervision: bool = True,
        weights_path: str = None,
        load_pretrained: bool = True,
        verbose: bool = True,
    ):
        super().__init__()
        self.num_output_channels = num_output_channels
        self.deep_supervision = enable_deep_supervision

        self.encoder = BrainFMEncoder(num_input_channels)
        if load_pretrained:
            self.encoder.load_pretrained(weights_path, verbose=verbose)
        self.encoder.adapt_input_channels()

        channels, strides = probe_encoder(self.encoder, num_input_channels, patch_size)
        if verbose:
            print(f"BrainFM encoder features: channels {channels}, strides {strides}")
        self.decoder = FeaturePyramidUNetDecoder(
            channels,
            strides,
            num_output_channels,
            num_input_channels=num_input_channels,
            deep_supervision=enable_deep_supervision,
        )

    def set_deep_supervision(self, enabled: bool):
        self.deep_supervision = enabled
        self.decoder.deep_supervision = enabled

    def forward(self, x):
        self.decoder.deep_supervision = self.deep_supervision
        return self.decoder(self.encoder(x), x)

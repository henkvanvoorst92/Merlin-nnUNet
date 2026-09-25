"""
Shared plumbing for finetuning pretrained encoders as nnU-Net networks. models/unet_decoder.py
is hard-wired to Merlin's i3-ResNet feature sizes, so it cannot be reused for other encoders.

probe_encoder() reports channels/strides of an encoder's feature maps from one dummy forward,
FeaturePyramidUNetDecoder decodes them (deep supervision, highest resolution first, as
nnU-Net expects), load_pretrained_state_dict() is the shape-filtered load Merlin/CT-FM do
inline, adapt_first_conv() maps a 1-channel stem onto the dataset's channels.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn


def _norm_and_nonlin(channels: int):
    # nnU-Net's own choice; batch norm is a poor fit at batch size 2
    return (
        nn.InstanceNorm3d(channels, eps=1e-5, affine=True),
        nn.LeakyReLU(negative_slope=1e-2, inplace=True),
    )


def conv_block(in_channels: int, out_channels: int, n_convs: int = 2) -> nn.Sequential:
    layers = []
    for i in range(n_convs):
        layers.append(
            nn.Conv3d(in_channels if i == 0 else out_channels, out_channels, 3, 1, 1, bias=True)
        )
        layers.extend(_norm_and_nonlin(out_channels))
    return nn.Sequential(*layers)


@torch.no_grad()
def probe_encoder(
    encoder: nn.Module,
    num_input_channels: int,
    patch_size: Sequence[int],
    device: torch.device = torch.device("cpu"),
) -> Tuple[List[int], List[Tuple[int, ...]]]:
    """
    Run the encoder on one dummy patch and return (channels, strides) of the feature maps it
    produces, ordered from the highest resolution to the bottleneck. strides are relative to
    the input patch, per spatial axis.
    """
    was_training = encoder.training
    encoder.eval()
    dummy = torch.zeros((1, num_input_channels, *patch_size), device=device)
    feats = encoder(dummy)
    if was_training:
        encoder.train()

    if torch.is_tensor(feats):
        feats = [feats]
    feats = [f for f in feats if torch.is_tensor(f) and f.ndim == 5]
    if len(feats) == 0:
        raise RuntimeError(
            "the pretrained encoder did not return any 5D (b, c, x, y, z) feature map for a "
            f"patch of size {tuple(patch_size)}. Wrap it so that its forward returns one "
            "tensor per resolution level."
        )

    # highest resolution first
    feats = sorted(feats, key=lambda f: -int(np.prod(f.shape[2:])))
    channels = [int(f.shape[1]) for f in feats]
    strides = [
        tuple(int(round(p / s)) for p, s in zip(patch_size, f.shape[2:])) for f in feats
    ]
    return channels, strides


class FeaturePyramidUNetDecoder(nn.Module):
    """
    Decoder over a pretrained encoder's feature maps. encoder_channels/encoder_strides come
    from probe_encoder(), highest resolution first, bottleneck last. If the finest feature map
    is coarser than the patch, a last stage upsamples against the input image itself so the
    segmentation comes out at full resolution.
    """

    def __init__(
        self,
        encoder_channels: Sequence[int],
        encoder_strides: Sequence[Sequence[int]],
        num_classes: int,
        num_input_channels: int = 1,
        deep_supervision: bool = True,
        decoder_channels: int = None,
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.num_classes = num_classes
        channels = [int(c) for c in encoder_channels]
        strides = [tuple(int(s) for s in st) for st in encoder_strides]

        # from the bottleneck upwards: (stride we are at) -> (stride we want to reach)
        self.stages = nn.ModuleList()
        self.transpconvs = nn.ModuleList()
        self.seg_layers = nn.ModuleList()

        current = channels[-1]
        targets = list(zip(channels[:-1], strides[:-1]))[::-1]
        from_strides = list(strides)[::-1]

        for i, (skip_channels, skip_stride) in enumerate(targets):
            up = tuple(max(1, f // s) for f, s in zip(from_strides[i], skip_stride))
            out = decoder_channels or max(num_classes, skip_channels)
            self.transpconvs.append(nn.ConvTranspose3d(current, out, up, up))
            self.stages.append(conv_block(out + skip_channels, out))
            self.seg_layers.append(nn.Conv3d(out, num_classes, 1, 1, 0, bias=True))
            current = out

        # the encoder's finest feature map may still be downsampled w.r.t. the patch
        self.stem_up = None
        finest = strides[0]
        if any(s > 1 for s in finest):
            out = decoder_channels or max(num_classes, 32)
            self.stem_up = nn.ConvTranspose3d(current, out, finest, finest)
            self.stem_stage = conv_block(out + num_input_channels, out)
            self.stem_seg = nn.Conv3d(out, num_classes, 1, 1, 0, bias=True)
            current = out

    def forward(self, features: List[torch.Tensor], image: torch.Tensor = None):
        seg_outputs = []
        x = features[-1]
        for i, (transpconv, stage, seg) in enumerate(
            zip(self.transpconvs, self.stages, self.seg_layers)
        ):
            # the skip is authoritative: align the upsampled tensor to it, so the finest
            # output always comes out at the patch size even when the patch is not a clean
            # multiple of the encoder's stride
            x = transpconv(x)
            skip = features[-(i + 2)]
            x = torch.cat((_match_spatial(skip, x), skip), 1)
            x = stage(x)
            seg_outputs.append(seg(x))

        if self.stem_up is not None:
            x = self.stem_up(x)
            if image is not None:
                x = torch.cat((_match_spatial(image, x), image), 1)
                x = self.stem_stage(x)
                seg_outputs.append(self.stem_seg(x))

        seg_outputs = seg_outputs[::-1]  # nnU-Net wants the highest resolution first
        if not self.deep_supervision:
            return seg_outputs[0]
        return seg_outputs


def _match_spatial(reference: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Crop/pad `other` onto `reference`'s spatial size (patch sizes that are not a clean
    multiple of the encoder stride leave the transposed convs a voxel off)."""
    if other.shape[2:] == reference.shape[2:]:
        return other
    target = reference.shape[2:]
    slices = [slice(None), slice(None)] + [slice(0, min(t, o)) for t, o in zip(target, other.shape[2:])]
    other = other[tuple(slices)]
    pad = []
    for t, o in zip(reversed(target), reversed(other.shape[2:])):
        pad.extend([0, max(0, t - o)])
    if any(pad):
        other = nn.functional.pad(other, pad)
    return other


def load_pretrained_state_dict(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    prefixes_to_strip: Sequence[str] = ("module.", "model.", "backbone.", "network."),
    verbose: bool = True,
) -> Tuple[int, int]:
    """
    Load whatever fits (released checkpoints carry training-time prefixes and differently
    shaped heads). Raises if nothing matched: silently training from scratch is the worst
    outcome of a finetuning run.
    """
    for key in ("state_dict", "model", "model_state_dict", "network_weights", "weights"):
        if isinstance(state_dict, dict) and key in state_dict and isinstance(state_dict[key], dict):
            state_dict = state_dict[key]
            break

    own = model.state_dict()
    renamed = {}
    for k, v in state_dict.items():
        if k in own:
            renamed[k] = v
            continue
        for prefix in prefixes_to_strip:
            if k.startswith(prefix) and k[len(prefix):] in own:
                renamed[k[len(prefix):]] = v
                break

    fits = {k: v for k, v in renamed.items() if own[k].shape == v.shape}
    skipped = {k: tuple(v.shape) for k, v in renamed.items() if k not in fits}
    if len(fits) == 0:
        raise RuntimeError(
            f"none of the {len(state_dict)} tensors in the checkpoint matched this model "
            f"(first checkpoint keys: {list(state_dict)[:5]}, first model keys: "
            f"{list(own)[:5]}). Wrong checkpoint for this architecture?"
        )
    model.load_state_dict(fits, strict=False)
    if verbose:
        print(f"loaded {len(fits)}/{len(own)} pretrained tensors")
        if skipped:
            print(f"  shape mismatch, left at init: {list(skipped)[:8]}")
        missing = [k for k in own if k not in fits]
        if missing:
            print(f"  not in checkpoint, trained from scratch: {len(missing)} tensors, "
                  f"e.g. {missing[:5]}")
    return len(fits), len(own)


def adapt_first_conv(conv: nn.Conv3d, num_input_channels: int) -> nn.Conv3d:
    """Repeat a 1-channel pretrained kernel over num_input_channels, rescaled so the response
    to a constant image is unchanged."""
    if conv.in_channels == num_input_channels:
        return conv
    new = nn.Conv3d(
        num_input_channels,
        conv.out_channels,
        conv.kernel_size,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        weight = conv.weight.mean(dim=1, keepdim=True).repeat(1, num_input_channels, 1, 1, 1)
        new.weight.copy_(weight * (conv.in_channels / num_input_channels))
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new

"""
nnFoundation (https://github.com/MIC-DKFZ/nnssl) as an nnU-Net segmentation network.

Two 3D radiology foundation models pretrained with the nnssl self-supervised framework and
released by MIC-DKFZ for exactly this: finetuning downstream segmentation with nnU-Net.

    MIC-DKFZ/nnFoundationViT   Primus, 40 layers, dim 1056, 16 heads, 8^3 tokens, 674M, 192^3
    MIC-DKFZ/nnFoundationCNN   ResEnc, 6 stages, 32-64-128-256-320-320, 102M

Both are CC-BY-SA-4.0 and ungated, so hf_hub_download pulls them without a token - the same
automatic path MynnUNetTrainerVesselFM uses.

Unlike PASTA/Pillar-0/NeuroVFM this is not an encoder bolted to a fresh decoder: the released
weights are an nnU-Net/nnssl network, so the architecture comes from the plans as usual and
the checkpoint is loaded into it. Whatever the checkpoint does not cover (the segmentation
head, and the decoder for the ViT) stays randomly initialised, which
load_pretrained_state_dict reports.

Pretraining used single-channel, z-scored volumes with no resampling.
"""

import os
from typing import List, Tuple, Union

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.fm_unet_decoder import (
    adapt_first_conv,
    load_pretrained_state_dict,
)

NNFOUNDATION_WEIGHTS_ENV = "NNFOUNDATION_WEIGHTS"
NNFOUNDATION_CHECKPOINT = "checkpoint_final.pth"
NNFOUNDATION_REPOS = {
    "vit": "MIC-DKFZ/nnFoundationViT",
    "cnn": "MIC-DKFZ/nnFoundationCNN",
}
# the key nnssl writes its weights under, see the model card
STATE_DICT_KEYS = ("network_weights", "state_dict", "model_state_dict", "model")


def find_nnfoundation_weights(variant: str = "vit", weights_path: str = None) -> str:
    """
    Resolve the checkpoint: an explicit path, then $NNFOUNDATION_WEIGHTS, then the hub.

    The repos are public, so this needs no token and no licence click; a repo id can also be
    passed as weights_path to pick a different checkpoint.
    """
    for candidate in (weights_path, os.environ.get(NNFOUNDATION_WEIGHTS_ENV, None)):
        if candidate and os.path.isfile(candidate):
            return candidate

    from huggingface_hub import hf_hub_download

    repo_id = weights_path if (weights_path and "/" in weights_path) else None
    if repo_id is None:
        if variant not in NNFOUNDATION_REPOS:
            raise ValueError(
                f"unknown nnFoundation variant {variant!r}, pick one of "
                f"{sorted(NNFOUNDATION_REPOS)}"
            )
        repo_id = NNFOUNDATION_REPOS[variant]
    try:
        path = hf_hub_download(repo_id=repo_id, filename=NNFOUNDATION_CHECKPOINT)
    except Exception as e:
        raise RuntimeError(
            f"could not download {NNFOUNDATION_CHECKPOINT} from '{repo_id}' "
            f"({type(e).__name__}: {e}). The repo is public, so this is usually a network or "
            f"huggingface_hub problem. A local checkpoint can be given with --fm_weights "
            f"/path/to/{NNFOUNDATION_CHECKPOINT} or ${NNFOUNDATION_WEIGHTS_ENV}."
        )
    print(f"nnFoundation ({variant}) checkpoint: {path}")
    return path


def interpolate_pos_embed(state_dict: dict, model: nn.Module, verbose: bool = True) -> dict:
    """
    Resample any absolute position embedding whose token grid does not match the model's.

    nnFoundationViT was pretrained at 192^3 with 8^3 patches, i.e. a 24^3 = 13824 token grid,
    so eva.pos_embed is (1, 13824, 1056). Training at 128^3 gives 16^3 = 4096 tokens: without
    this the tensor is a shape mismatch, gets skipped, and the pretrained absolute positions
    are silently replaced by random ones (RoPE still works, the learned absolute signal does
    not). Trilinear interpolation of the 3D token grid is the usual ViT resolution transfer.

    Returns a new state dict; the original is not modified.
    """
    model_sd = model.state_dict()
    out = dict(state_dict)
    for key, want in model_sd.items():
        if not key.endswith("pos_embed") or key not in out:
            continue
        have = out[key]
        if have.shape == want.shape:
            continue
        if have.ndim != 3 or want.ndim != 3 or have.shape[-1] != want.shape[-1]:
            if verbose:
                print(f"  {key}: cannot interpolate {tuple(have.shape)} -> {tuple(want.shape)}, leaving it")
            continue

        n_have, n_want, dim = have.shape[1], want.shape[1], have.shape[-1]
        g_have, g_want = round(n_have ** (1 / 3)), round(n_want ** (1 / 3))
        if g_have**3 != n_have or g_want**3 != n_want:
            if verbose:
                print(
                    f"  {key}: {n_have} and {n_want} tokens are not both cubic grids, "
                    f"cannot interpolate"
                )
            continue

        grid = have.reshape(1, g_have, g_have, g_have, dim).permute(0, 4, 1, 2, 3).float()
        grid = nn.functional.interpolate(
            grid, size=(g_want, g_want, g_want), mode="trilinear", align_corners=False
        )
        out[key] = (
            grid.permute(0, 2, 3, 4, 1).reshape(1, n_want, dim).to(have.dtype)
        )
        if verbose:
            print(
                f"  {key}: interpolated {g_have}^3 -> {g_want}^3 tokens "
                f"({tuple(have.shape)} -> {tuple(out[key].shape)})"
            )
    return out


def extract_state_dict(checkpoint) -> dict:
    """The tensors out of an nnssl checkpoint, whichever key this release wrapped them in."""
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"unexpected checkpoint type {type(checkpoint).__name__}")
    for key in STATE_DICT_KEYS:
        inner = checkpoint.get(key, None)
        if isinstance(inner, dict) and inner:
            return inner
    # already a bare state dict?
    if all(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint
    raise RuntimeError(
        f"could not find the weights in the checkpoint: it has keys {sorted(checkpoint)[:12]} "
        f"and none of {STATE_DICT_KEYS} holds a state dict."
    )


class NNFoundationNet(nn.Module):
    """
    The plans' own network with the nnFoundation checkpoint loaded into it.

    The architecture is built exactly as the trainer would build it unpretrained, so the
    plans decide the shape and the checkpoint only supplies the weights. That means the plans
    have to describe the pretrained architecture - see nnUNetnnFoundationViTPlans /
    nnUNetnnFoundationCNNPlans - otherwise most tensors are skipped as shape mismatches.
    """

    def __init__(
        self,
        network: nn.Module,
        num_input_channels: int,
        variant: str = "vit",
        weights_path: str = None,
        load_pretrained: bool = True,
        interpolate_position_embedding: bool = True,
        verbose: bool = True,
    ):
        super().__init__()
        self.network = network
        self.deep_supervision = getattr(network, "deep_supervision", True)

        if load_pretrained:
            checkpoint = torch.load(
                find_nnfoundation_weights(variant, weights_path),
                map_location="cpu",
                weights_only=False,
            )
            state = extract_state_dict(checkpoint)
            if interpolate_position_embedding:
                # training at a patch size other than the pretrained 192^3 changes the token
                # grid, so the absolute position embedding has to be resampled or it is lost
                state = interpolate_pos_embed(state, self.network, verbose=verbose)
            load_pretrained_state_dict(self.network, state, verbose=verbose)

        # pretrained single channel: widen the stem instead of throwing the kernel away
        if num_input_channels != 1:
            self._adapt_first_conv(num_input_channels)

    def _adapt_first_conv(self, num_input_channels: int):
        for name, module in self.network.named_modules():
            if isinstance(module, nn.Conv3d):
                parent = self.network
                *path, leaf = name.split(".")
                for part in path:
                    parent = getattr(parent, part)
                setattr(parent, leaf, adapt_first_conv(module, num_input_channels))
                return
        print(
            "WARNING: no Conv3d found to widen for multi-channel input; if this is the ViT "
            "its patch embedding may be a Linear - check that the first layer takes "
            f"{num_input_channels} channels"
        )

    def set_deep_supervision(self, enabled: bool):
        self.deep_supervision = enabled
        if hasattr(self.network, "deep_supervision"):
            self.network.deep_supervision = enabled
        decoder = getattr(self.network, "decoder", None)
        if decoder is not None and hasattr(decoder, "deep_supervision"):
            decoder.deep_supervision = enabled

    def forward(self, x):
        return self.network(x)


# nnFoundationViT's Primus config, read off checkpoint_final.pth itself:
#   down_projection.proj.weight (1056, 1, 8, 8, 8) -> embed_dim 1056, 8^3 patches, 1 channel
#   eva.blocks.0..39, attn.q_proj (1056, 1056)     -> depth 40, 16 heads
#   eva.blocks.*.gamma_1/gamma_2 present           -> LayerScale on, so init_values must not
#                                                     be None or those 80 tensors are dropped
NNFOUNDATION_VIT_CONFIG = dict(
    embed_dim=1056,
    patch_embed_size=(8, 8, 8),
    eva_depth=40,
    eva_numheads=16,
    init_values=0.1,
)


def build_nnfoundation_vit(
    num_input_channels: int,
    num_output_channels: int,
    patch_size,
    weights_path: str = None,
    load_pretrained: bool = True,
    interpolate_position_embedding: bool = True,
    verbose: bool = True,
) -> nn.Module:
    """
    Primus built directly, the way nnunetv2/training/nnUNetTrainer/primus/primus_trainers.py
    does it, rather than through the plans' architecture block.

    The plans describe a convolutional U-Net; Primus takes a different constructor entirely
    (embed_dim/patch_embed_size/eva_depth, no strides), so the plans only supply patch size,
    batch size, spacing and normalization here - exactly as they do for PASTA and NeuroVFM.

    Primus crashes if the patch size is not divisible by 8.
    """
    from dynamic_network_architectures.architectures.primus import Primus

    patch_size = tuple(int(s) for s in patch_size)
    bad = [s for s in patch_size if s % 8]
    if bad:
        raise ValueError(
            f"nnFoundationViT uses 8^3 patch tokens, so every patch_size axis has to be "
            f"divisible by 8; got {patch_size}. Fix patch_size in the plans."
        )

    network = Primus(
        input_channels=num_input_channels,
        num_classes=num_output_channels,
        input_shape=patch_size,
        **NNFOUNDATION_VIT_CONFIG,
    )
    if verbose:
        n = sum(q.numel() for q in network.parameters())
        print(
            f"Primus for nnFoundationViT: {n / 1e6:.0f}M params, patch {patch_size}, "
            f"{tuple(s // 8 for s in patch_size)} tokens"
        )
    return NNFoundationNet(
        network,
        num_input_channels=num_input_channels,
        variant="vit",
        weights_path=weights_path,
        load_pretrained=load_pretrained,
        interpolate_position_embedding=interpolate_position_embedding,
        verbose=verbose,
    )


def build_nnfoundation_network(
    architecture_class_name: str,
    arch_init_kwargs: dict,
    arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
    num_input_channels: int,
    num_output_channels: int,
    enable_deep_supervision: bool,
    variant: str,
    weights_path: str = None,
    load_pretrained: bool = True,
    interpolate_position_embedding: bool = True,
    verbose: bool = True,
) -> nn.Module:
    """Build the plans' architecture through nnU-Net's own factory, then load the weights."""
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

    network = get_network_from_plans(
        architecture_class_name,
        arch_init_kwargs,
        arch_init_kwargs_req_import,
        num_input_channels,
        num_output_channels,
        allow_init=True,
        deep_supervision=enable_deep_supervision,
    )
    return NNFoundationNet(
        network,
        num_input_channels=num_input_channels,
        variant=variant,
        weights_path=weights_path,
        load_pretrained=load_pretrained,
        interpolate_position_embedding=interpolate_position_embedding,
        verbose=verbose,
    )

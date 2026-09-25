"""
Pillar-0 (https://yalalab.github.io/pillar-0/) as an nnU-Net segmentation network.

Pillar-0 is an "Atlas" 3D vision encoder (hierarchical conv + window attention, see
src/miniclip/msa.py and multimodal_atlas.py in github.com/YalaLab/pillar-pretrain) aligned
with a Qwen3 text encoder; only the vision tower is used here. Weights live in gated HF repos
(default YalaLab/Pillar0-HeadCT, license ecl-2.0) and ship their modeling code, hence
trust_remote_code=True - accept the license and log in first.

Caveats: HeadCT is pretrained on head CT (the chest/abdomen variants are closer for neck CTA,
hence repo_id being a parameter), and since this is a contrastive encoder with no decoder, the
decoder built here is random and carries most of the segmentation capacity.
"""

import os
from typing import List, Sequence

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.fm_unet_decoder import (
    FeaturePyramidUNetDecoder,
    adapt_first_conv,
    probe_encoder,
)

PILLAR0_REPO_ENV = "PILLAR0_REPO_ID"
PILLAR0_DEFAULT_REPO = "YalaLab/Pillar0-HeadCT"
PILLAR0_COLLECTION = "https://huggingface.co/collections/YalaLab/pillar-0"


def load_pillar0_hf_model(repo_id: str = None, verbose: bool = True):
    """Pull the checkpoint from the hub, turning the gated-repo failure into one clear error."""
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    from transformers import AutoModel

    repo_id = repo_id or os.environ.get(PILLAR0_REPO_ENV, PILLAR0_DEFAULT_REPO)
    try:
        model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
    except (GatedRepoError, RepositoryNotFoundError, OSError) as e:
        raise RuntimeError(
            f"could not load Pillar-0 from '{repo_id}' ({type(e).__name__}: {e}). These "
            f"repos are gated: accept the license on https://huggingface.co/{repo_id}, then "
            f"authenticate with `huggingface-cli login` or $HF_TOKEN. Other checkpoints of "
            f"the collection ({PILLAR0_COLLECTION}) can be selected with "
            f"--pretrained_weights <repo_id> or ${PILLAR0_REPO_ENV}."
        )
    if verbose:
        print(f"loaded Pillar-0 checkpoint {repo_id}: {type(model).__name__}")
    return model


def extract_vision_tower(model: nn.Module) -> nn.Module:
    """Find the vision tower in the CLIP-style wrapper (the attribute name moved between
    releases); fail loudly rather than finetune the whole CLIP model."""
    for name in ("visual", "vision_model", "vision_tower", "image_encoder", "atlas", "encoder"):
        tower = getattr(model, name, None)
        if isinstance(tower, nn.Module):
            return tower
    raise RuntimeError(
        f"could not find the vision tower on {type(model).__name__}; it exposes "
        f"{[n for n, m in model.named_children()]}. Pass the right attribute via "
        f"Pillar0Unet(vision_attr=...)."
    )


class Pillar0Encoder(nn.Module):
    """Runs the Atlas stem/stages explicitly so the forward yields one feature map per scale
    (the tower's own forward returns pooled contrastive embeddings)."""

    def __init__(self, tower: nn.Module, num_input_channels: int = 1):
        super().__init__()
        self.tower = tower
        self.num_input_channels = num_input_channels
        self.stem, self.stages = self._split(tower)

    @staticmethod
    def _split(tower: nn.Module):
        stem = None
        for name in ("patch_embed", "stem", "embed", "patch_embedding"):
            candidate = getattr(tower, name, None)
            if isinstance(candidate, nn.Module):
                stem = candidate
                break
        stages = None
        for name in ("levels", "stages", "layers", "blocks"):
            candidate = getattr(tower, name, None)
            if isinstance(candidate, (nn.ModuleList, nn.Sequential)):
                stages = candidate
                break
        if stem is None or stages is None:
            raise RuntimeError(
                f"could not take {type(tower).__name__} apart into a stem and stages (found "
                f"stem={stem is not None}, stages={stages is not None}; children: "
                f"{[n for n, _ in tower.named_children()]}). The Atlas releases differ here - "
                f"adjust Pillar0Encoder._split for the checkpoint you use."
            )
        return stem, stages

    def adapt_input_channels(self):
        if self.num_input_channels == 1:
            return
        for name, module in self.stem.named_modules():
            if isinstance(module, nn.Conv3d):
                parent = self.stem
                *path, leaf = name.split(".")
                for part in path:
                    parent = getattr(parent, part)
                setattr(parent, leaf, adapt_first_conv(module, self.num_input_channels))
                return
        raise RuntimeError("no Conv3d found in the Atlas stem")

    def forward(self, x) -> List[torch.Tensor]:
        x = self.stem(x)
        feats = [x] if torch.is_tensor(x) and x.ndim == 5 else []
        for stage in self.stages:
            x = stage(x)
            if isinstance(x, (tuple, list)):
                x = x[0]
            if torch.is_tensor(x) and x.ndim == 5:
                feats.append(x)
        if len(feats) == 0:
            raise RuntimeError(
                "the Atlas stages did not produce any 5D feature map - this encoder is "
                "probably token-based (b, n, c). Reshape the tokens to (b, c, x, y, z) in "
                "Pillar0Encoder.forward before using the UNet decoder."
            )
        return feats


class Pillar0Unet(nn.Module):
    """Pillar-0 Atlas vision encoder + nnU-Net style decoder with deep supervision."""

    def __init__(
        self,
        num_input_channels: int,
        num_output_channels: int,
        patch_size: Sequence[int],
        enable_deep_supervision: bool = True,
        repo_id: str = None,
        load_pretrained: bool = True,
        vision_attr: str = None,
        verbose: bool = True,
    ):
        super().__init__()
        self.num_output_channels = num_output_channels
        self.deep_supervision = enable_deep_supervision

        if not load_pretrained:
            raise ValueError(
                "Pillar0Unet has no from-scratch path: the architecture is defined by the "
                "checkpoint's remote code. Use a plain nnU-Net trainer for a scratch baseline."
            )
        hf_model = load_pillar0_hf_model(repo_id, verbose=verbose)
        tower = getattr(hf_model, vision_attr) if vision_attr else extract_vision_tower(hf_model)
        self.encoder = Pillar0Encoder(tower, num_input_channels)
        self.encoder.adapt_input_channels()

        channels, strides = probe_encoder(self.encoder, num_input_channels, patch_size)
        if verbose:
            print(f"Pillar-0 encoder features: channels {channels}, strides {strides}")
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

"""
RadFM (https://github.com/chaoyi-wu/RadFM) as an nnU-Net segmentation network.

RadFM is a generalist radiology model: a 3D ViT vision encoder feeding a LLaMA-class language
model through a perceiver, trained on MedMD (16M 2D/3D scans) and finetuned on RadMD, for
visually conditioned text generation ("Towards generalist foundation model for radiology",
Nat Commun 2025). Only the vision tower is used here; the language model and the perceiver
are dropped.

Caveats, in descending order of how much they should worry you:
- the weights are published as a *split zip* (RadFM.zip + RadFM.z01..z04, plus
  pytorch_model.zip) on chaoyi-wu/RadFM, which has no declared licence. Check that before
  anything from this ends up in a paper.
- the archive holds the whole multimodal model; the vision tower is a small part of a large
  download.
- RadFM was trained for generative captioning, not dense prediction, and brings no decoder,
  so the decoder built here is random and carries most of the segmentation capacity - the
  same weakness as Pillar-0 and NeuroVFM.
"""

import os
import shutil
import zipfile
from typing import List, Sequence

import numpy as np
import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.fm_unet_decoder import (
    FeaturePyramidUNetDecoder,
    load_pretrained_state_dict,
    probe_encoder,
)

RADFM_WEIGHTS_ENV = "RADFM_WEIGHTS"
RADFM_REPO = "chaoyi-wu/RadFM"
RADFM_REPO_URL = "https://github.com/chaoyi-wu/RadFM"
# the split archive, in the order the parts have to be concatenated: .z01 .. .z04 then .zip
RADFM_PARTS = ("RadFM.z01", "RadFM.z02", "RadFM.z03", "RadFM.z04", "RadFM.zip")
RADFM_CHECKPOINT_NAMES = ("pytorch_model.bin", "pytorch_model.pt", "RadFM.pth")
# tapped transformer blocks, shallow -> deep, as in UNETR
DEFAULT_FEATURE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def _reassemble_split_zip(part_paths: Sequence[str], out_dir: str) -> str:
    """
    Concatenate RadFM.z01..z04 + RadFM.zip into one archive and unpack it.

    A multi-part zip is a single stream cut into pieces, so the parts are joined in order
    and the result unzipped; `unzip` would do the same with `zip -s 0 -O joined.zip`.
    """
    joined = os.path.join(out_dir, "RadFM_joined.zip")
    if not os.path.isfile(joined):
        tmp = joined + ".part"
        with open(tmp, "wb") as dst:
            for p in part_paths:
                with open(p, "rb") as src:
                    shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
        os.replace(tmp, joined)
    extract_dir = os.path.join(out_dir, "RadFM_extracted")
    if not os.path.isdir(extract_dir):
        with zipfile.ZipFile(joined) as zf:
            zf.extractall(extract_dir)
    return extract_dir


def _find_checkpoint_file(root: str) -> str:
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name in RADFM_CHECKPOINT_NAMES or name.endswith((".bin", ".pth", ".pt")):
                return os.path.join(dirpath, name)
    raise FileNotFoundError(
        f"no checkpoint file found under {root}; looked for {RADFM_CHECKPOINT_NAMES} and any "
        f"*.bin/*.pth/*.pt"
    )


def find_radfm_weights(weights_path: str = None, allow_download: bool = True) -> str:
    """
    Resolve the RadFM checkpoint: explicit path, then $RADFM_WEIGHTS, then the hub - where it
    has to be reassembled from the split archive first. Everything is cached, so the
    expensive path runs once.
    """
    for candidate in (weights_path, os.environ.get(RADFM_WEIGHTS_ENV, None)):
        if candidate and os.path.isfile(candidate):
            return candidate
        if candidate and os.path.isdir(candidate):
            return _find_checkpoint_file(candidate)

    if not allow_download:
        raise FileNotFoundError("no RadFM checkpoint given and downloading is disabled")

    from huggingface_hub import hf_hub_download

    print(
        f"fetching the RadFM split archive from {RADFM_REPO} - this is a large, one-off "
        f"download of the full multimodal model"
    )
    try:
        parts = [hf_hub_download(repo_id=RADFM_REPO, filename=f) for f in RADFM_PARTS]
    except Exception as e:
        raise RuntimeError(
            f"could not download the RadFM archive from '{RADFM_REPO}' "
            f"({type(e).__name__}: {e}). The parts can also be fetched by hand (see "
            f"{RADFM_REPO_URL}) and pointed at with --fm_weights /path/to/checkpoint or "
            f"${RADFM_WEIGHTS_ENV}."
        )
    cache_dir = os.path.dirname(parts[-1])
    return _find_checkpoint_file(_reassemble_split_zip(parts, cache_dir))


def extract_vision_state_dict(checkpoint) -> dict:
    """
    Keep only the vision tower's tensors and strip its prefix, so they line up with the
    vision module's own parameter names.
    """
    state = checkpoint
    for key in ("state_dict", "model_state_dict", "module", "model"):
        if isinstance(state, dict) and isinstance(state.get(key, None), dict):
            state = state[key]
            break
    if not isinstance(state, dict):
        raise RuntimeError(f"unexpected RadFM checkpoint type {type(state).__name__}")

    for prefix in (
        "embedding_layer.vision_encoder.",
        "vision_encoder.",
        "visual_encoder.",
        "vision_tower.",
    ):
        hits = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if hits:
            print(f"RadFM: taking {len(hits)} tensors from '{prefix}'")
            return hits
    raise RuntimeError(
        f"could not find the vision tower in the RadFM checkpoint; its top-level prefixes are "
        f"{sorted({k.split('.')[0] for k in state})[:12]}. Adjust extract_vision_state_dict."
    )


class RadFMEncoder(nn.Module):
    """
    RadFM's 3D ViT, wrapped so that forward returns one 5D feature map per pyramid level.

    RadFM ships its vision encoder inside its own package, so the module is built by the
    caller (from the repo) and only the multi-scale plumbing lives here - the same split as
    NeuroVFMEncoder.
    """

    def __init__(
        self,
        vit: nn.Module,
        num_input_channels: int = 1,
        feature_fractions: Sequence[float] = DEFAULT_FEATURE_FRACTIONS,
        token_grid: Sequence[int] = None,
    ):
        super().__init__()
        self.vit = vit
        self.num_input_channels = num_input_channels
        self.feature_fractions = tuple(feature_fractions)
        self.token_grid = list(token_grid) if token_grid else None

    def _hidden_states(self, x) -> List[torch.Tensor]:
        try:
            out = self.vit(x, output_hidden_states=True)
            hidden = getattr(out, "hidden_states", None)
            if hidden:
                return list(hidden)
        except TypeError:
            pass

        blocks = embed = None
        for name in ("blocks", "layers", "transformer", "encoder_layers"):
            candidate = getattr(self.vit, name, None)
            if isinstance(candidate, (nn.ModuleList, nn.Sequential)):
                blocks = candidate
                break
        for name in ("patch_embed", "patch_embedding", "to_patch_embedding", "embeddings"):
            candidate = getattr(self.vit, name, None)
            if isinstance(candidate, nn.Module):
                embed = candidate
                break
        if blocks is None or embed is None:
            raise RuntimeError(
                f"could not take {type(self.vit).__name__} apart into a patch embedding and "
                f"blocks (children: {[n for n, _ in self.vit.named_children()]}). Adjust "
                f"RadFMEncoder._hidden_states for the release you use."
            )
        h = embed(x)
        if isinstance(h, (tuple, list)):
            h = h[0]
        if h.ndim == 5:
            h = h.flatten(2).transpose(1, 2)
        states = []
        for block in blocks:
            h = block(h)
            if isinstance(h, (tuple, list)):
                h = h[0]
            states.append(h)
        return states

    def _tokens_to_grid(self, tokens: torch.Tensor, patch_size: Sequence[int]) -> torch.Tensor:
        if tokens.ndim == 5:
            return tokens
        if tokens.ndim != 3:
            raise RuntimeError(f"expected (b, n, c) tokens, got {tuple(tokens.shape)}")
        b, n, c = tokens.shape
        grid = self.token_grid or _infer_token_grid(n, patch_size)
        self.token_grid = grid
        extra = n - int(np.prod(grid))
        if extra > 0:
            tokens = tokens[:, extra:, :]
        return tokens.transpose(1, 2).reshape(b, c, *grid)

    def forward(self, x) -> List[torch.Tensor]:
        patch_size = x.shape[2:]
        states = self._hidden_states(x)
        idx = []
        for f in self.feature_fractions:
            i = min(len(states) - 1, max(0, int(round(f * len(states))) - 1))
            if i not in idx:
                idx.append(i)
        idx.sort()
        feats = [self._tokens_to_grid(states[i], patch_size) for i in idx]
        pyramid = []
        for k, f in enumerate(feats):
            factor = 2 ** (len(feats) - 1 - k)
            if factor > 1:
                f = nn.functional.interpolate(
                    f, scale_factor=factor, mode="trilinear", align_corners=False
                )
            pyramid.append(f)
        return pyramid


def _infer_token_grid(num_tokens: int, patch_size: Sequence[int]) -> List[int]:
    """Recover (gx, gy, gz) from a flat token count, trying the usual ViT patch sizes."""
    patch_size = list(patch_size)
    for extra in (0, 1, 2, 4, 8):
        n = num_tokens - extra
        if n <= 0:
            continue
        for p in (4, 8, 14, 16, 20, 24, 32):
            grid = [max(1, int(np.ceil(s / p))) for s in patch_size]
            if int(np.prod(grid)) == n:
                return grid
    raise RuntimeError(
        f"could not work out the token grid for {num_tokens} tokens and patch "
        f"{tuple(patch_size)}; pass RadFMUnet(token_grid=(gx, gy, gz))."
    )


def build_radfm_vision_tower(num_input_channels: int = 1):
    """
    Instantiate RadFM's vision encoder from its own package. RadFM is not pip installable,
    so the checkout has to be importable ($RADFM_REPO or PYTHONPATH).
    """
    try:
        from Model.RadFM.vit_3d import ViT  # type: ignore
    except ImportError:
        try:
            from src.Model.RadFM.vit_3d import ViT  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                f"could not import RadFM's vision encoder ({e}). Clone {RADFM_REPO_URL} and "
                f"put its src/ (or Quick_demo/) on PYTHONPATH - it is not pip installable. "
                f"Do NOT pip install its requirements.txt: that pins torch==2.0.1 and "
                f"transformers==4.28.1 and would break this environment. vit_3d.py itself "
                f"only imports torch and einops, both of which are already here."
            )
    # the defaults of RadFM's own ViT3D, see multimodality_model.py
    return ViT(
        image_size=512,
        frames=512,
        image_patch_size=32,
        frame_patch_size=4,
        dim=768,
        depth=12,
        heads=12,
        mlp_dim=3072,
        channels=num_input_channels,
    )


class RadFMUnet(nn.Module):
    """RadFM 3D ViT encoder + nnU-Net style decoder with deep supervision."""

    def __init__(
        self,
        num_input_channels: int,
        num_output_channels: int,
        patch_size: Sequence[int],
        enable_deep_supervision: bool = True,
        weights_path: str = None,
        load_pretrained: bool = True,
        feature_fractions: Sequence[float] = DEFAULT_FEATURE_FRACTIONS,
        token_grid: Sequence[int] = None,
        verbose: bool = True,
    ):
        super().__init__()
        self.num_output_channels = num_output_channels
        self.deep_supervision = enable_deep_supervision

        vit = build_radfm_vision_tower(num_input_channels)
        if load_pretrained:
            checkpoint = torch.load(
                find_radfm_weights(weights_path), map_location="cpu", weights_only=False
            )
            load_pretrained_state_dict(
                vit, extract_vision_state_dict(checkpoint), verbose=verbose
            )

        self.encoder = RadFMEncoder(
            vit,
            num_input_channels=num_input_channels,
            feature_fractions=feature_fractions,
            token_grid=token_grid,
        )
        channels, strides = probe_encoder(self.encoder, num_input_channels, patch_size)
        if verbose:
            print(f"RadFM encoder features: channels {channels}, strides {strides}")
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

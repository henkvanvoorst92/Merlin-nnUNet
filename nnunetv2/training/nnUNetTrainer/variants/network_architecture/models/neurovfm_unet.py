"""
NeuroVFM (https://github.com/MLNeurosurg/neurovfm) as an nnU-Net segmentation network.

NeuroVFM is a 3D ViT pretrained with Vol-JEPA on 5.24M uncurated clinical MRI and CT
neuroimaging volumes from Michigan Medicine ("Health system learning enables generalist
neuroimaging models", Nat Med 2026, s41591-026-04497-1). Code is MIT, the weights are
CC-BY-NC-SA 4.0 on the hub (mlinslab/neurovfm-encoder) and need access approval with an
institutional email.

Only the vision encoder is used here; the diagnosis heads and the findings LLM are not.
Like Pillar-0 and BrainFM this is an encoder without a decoder, so the decoder built here is
random and carries most of the segmentation capacity.

A plain ViT has one spatial scale, so - as in UNETR - a feature pyramid is made by taking the
hidden states of several transformer blocks, reshaping the tokens back onto the patch grid and
resampling them to different strides. Which blocks to tap is --fm_feature_layers / the
defaults below.

UNVERIFIED AGAINST THE REAL PACKAGE: neurovfm is not installed here and the weights are gated,
so the two places that touch its API - load_neurovfm_encoder() and
NeuroVFMEncoder._hidden_states() - are written against the published README and are the first
things to adjust if the release spells them differently. Both fail with an explicit message
naming what they looked for.
"""

import os
from typing import List, Sequence

import numpy as np
import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.fm_unet_decoder import (
    FeaturePyramidUNetDecoder,
    probe_encoder,
)

NEUROVFM_REPO_ENV = "NEUROVFM_REPO_ID"
NEUROVFM_DEFAULT_REPO = "mlinslab/neurovfm-encoder"
NEUROVFM_REPO_URL = "https://github.com/MLNeurosurg/neurovfm"
# fractions of the transformer depth tapped for the pyramid, shallow -> deep. UNETR taps four
# evenly spaced blocks; the last entry is always the final block
DEFAULT_FEATURE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)


def download_neurovfm_weights(repo_id: str = None, local_dir: str = None) -> str:
    """
    Fetch the gated checkpoint into the HF cache (or local_dir) and return its path, so a run
    does not need a manual download first. Equivalent to PASTA's gdown path in pasta_unet.py.

    The token is taken from `huggingface-cli login` or $HF_TOKEN; access still has to be
    granted once on the model page with an institutional email.
    """
    from huggingface_hub import snapshot_download

    repo_id = repo_id or os.environ.get(NEUROVFM_REPO_ENV, NEUROVFM_DEFAULT_REPO)
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        token=os.environ.get("HF_TOKEN", None) or True,  # True = use the cached CLI login
    )
    print(f"NeuroVFM weights for {repo_id} are at {path}")
    return path


def load_neurovfm_encoder(repo_id: str = None, verbose: bool = True):
    """
    Load the pretrained NeuroVFM vision encoder, turning the three likely failures (package
    missing, not logged in, no access granted) into one clear message.

    The README documents `from neurovfm.pipelines import load_encoder` returning
    (encoder, preprocessor); the preprocessor is dropped because nnU-Net does its own
    normalization and resampling from the plans. load_encoder pulls from the hub itself; if
    it ever expects a local directory instead, download_neurovfm_weights() provides one.
    """
    repo_id = repo_id or os.environ.get(NEUROVFM_REPO_ENV, NEUROVFM_DEFAULT_REPO)
    try:
        from neurovfm.pipelines import load_encoder
    except ImportError as e:
        raise RuntimeError(
            f"could not import neurovfm ({e}). Clone {NEUROVFM_REPO_URL} and `pip install -e .` "
            f"in it; it also wants FlashAttention-2 v2.6.3 built from source."
        )
    try:
        loaded = load_encoder(repo_id)
    except Exception as first_error:
        # load_encoder may want a local directory rather than a repo id: download once and
        # retry before giving up
        try:
            loaded = load_encoder(download_neurovfm_weights(repo_id))
        except Exception:
            e = first_error
            raise RuntimeError(
                f"could not load NeuroVFM from '{repo_id}' ({type(e).__name__}: {e}). The "
                f"weights are CC-BY-NC-SA 4.0 and gated: request access on "
                f"https://huggingface.co/{repo_id} with an institutional email, then "
                f"authenticate with `huggingface-cli login` or $HF_TOKEN. Another checkpoint "
                f"can be selected with --fm_weights <repo_id> or ${NEUROVFM_REPO_ENV}."
            )
    # load_encoder returns (encoder, preprocessor); tolerate a bare module too
    encoder = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
    if not isinstance(encoder, nn.Module):
        raise RuntimeError(
            f"neurovfm.pipelines.load_encoder('{repo_id}') returned "
            f"{type(encoder).__name__}, not an nn.Module. Adjust load_neurovfm_encoder()."
        )
    if verbose:
        print(f"loaded NeuroVFM encoder {repo_id}: {type(encoder).__name__}")
    return encoder


def infer_token_grid(num_tokens: int, patch_size: Sequence[int]) -> List[int]:
    """
    Work out the (gx, gy, gz) token grid behind a flat sequence of num_tokens tokens, by
    finding the ViT patch size that reproduces it. The published description does not state
    the patch size, so it is recovered here instead of hardcoded.

    Handles a leading class/register token by trying num_tokens and a few smaller counts.
    """
    patch_size = list(patch_size)
    for extra in (0, 1, 2, 4, 8):  # class token, registers
        n = num_tokens - extra
        if n <= 0:
            continue
        for p in (4, 8, 14, 16, 20, 24, 32):
            grid = [max(1, int(np.ceil(s / p))) for s in patch_size]
            if int(np.prod(grid)) == n:
                return grid
    raise RuntimeError(
        f"could not work out the token grid: {num_tokens} tokens for an input patch of "
        f"{tuple(patch_size)} does not match any ViT patch size in (4, 8, 14, 16, 20, 24, 32) "
        f"with up to 8 extra tokens. Pass the grid explicitly via "
        f"NeuroVFMUnet(token_grid=(gx, gy, gz))."
    )


class NeuroVFMEncoder(nn.Module):
    """
    Wraps the NeuroVFM ViT so that forward returns one 5D feature map per pyramid level,
    which is what FeaturePyramidUNetDecoder expects.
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
        """
        All per-block token sequences of the ViT. Tries the HF convention first
        (output_hidden_states=True), then a manual walk over the block list.
        """
        try:
            out = self.vit(x, output_hidden_states=True)
            hidden = getattr(out, "hidden_states", None)
            if hidden is None and isinstance(out, (tuple, list)) and len(out) > 1:
                hidden = out[-1]
            if hidden:
                return list(hidden)
        except TypeError:
            pass  # forward does not take output_hidden_states, walk the blocks instead

        blocks = None
        for name in ("blocks", "layers", "encoder_layers", "transformer"):
            candidate = getattr(self.vit, name, None)
            if isinstance(candidate, (nn.ModuleList, nn.Sequential)):
                blocks = candidate
                break
        embed = None
        for name in ("patch_embed", "patch_embedding", "embeddings", "to_patch_embedding"):
            candidate = getattr(self.vit, name, None)
            if isinstance(candidate, nn.Module):
                embed = candidate
                break
        if blocks is None or embed is None:
            raise RuntimeError(
                f"could not take {type(self.vit).__name__} apart into a patch embedding and a "
                f"block list (found embed={embed is not None}, blocks={blocks is not None}; "
                f"children: {[n for n, _ in self.vit.named_children()]}), and its forward does "
                f"not accept output_hidden_states. Adjust NeuroVFMEncoder._hidden_states for "
                f"the released API."
            )
        h = embed(x)
        if isinstance(h, (tuple, list)):
            h = h[0]
        if h.ndim == 5:  # (b, c, gx, gy, gz) -> tokens
            h = h.flatten(2).transpose(1, 2)
        states = []
        for block in blocks:
            h = block(h)
            if isinstance(h, (tuple, list)):
                h = h[0]
            states.append(h)
        return states

    def _tokens_to_grid(self, tokens: torch.Tensor, patch_size: Sequence[int]) -> torch.Tensor:
        """(b, n, c) -> (b, c, gx, gy, gz), dropping any leading class/register tokens."""
        if tokens.ndim == 5:
            return tokens
        if tokens.ndim != 3:
            raise RuntimeError(
                f"expected (b, n, c) tokens or a 5D map from the ViT, got shape "
                f"{tuple(tokens.shape)}"
            )
        b, n, c = tokens.shape
        grid = self.token_grid or infer_token_grid(n, patch_size)
        self.token_grid = grid
        extra = n - int(np.prod(grid))
        if extra > 0:
            tokens = tokens[:, extra:, :]  # class/register tokens sit in front
        return tokens.transpose(1, 2).reshape(b, c, *grid)

    def forward(self, x) -> List[torch.Tensor]:
        patch_size = x.shape[2:]
        states = self._hidden_states(x)
        if len(states) == 0:
            raise RuntimeError("the NeuroVFM ViT returned no hidden states")

        # evenly spaced blocks, shallow -> deep, deduplicated
        idx = []
        for f in self.feature_fractions:
            i = min(len(states) - 1, max(0, int(round(f * len(states))) - 1))
            if i not in idx:
                idx.append(i)
        idx.sort()

        feats = [self._tokens_to_grid(states[i], patch_size) for i in idx]

        # one scale only: fan the taps out into a pyramid, finest from the shallowest block.
        # Strides relative to the input end up at grid_stride * 2**k, k = n-1 ... 0
        pyramid = []
        for k, f in enumerate(feats):
            factor = 2 ** (len(feats) - 1 - k)
            if factor > 1:
                f = nn.functional.interpolate(
                    f, scale_factor=factor, mode="trilinear", align_corners=False
                )
            pyramid.append(f)
        return pyramid


class NeuroVFMUnet(nn.Module):
    """NeuroVFM ViT encoder + nnU-Net style decoder with deep supervision."""

    def __init__(
        self,
        num_input_channels: int,
        num_output_channels: int,
        patch_size: Sequence[int],
        enable_deep_supervision: bool = True,
        repo_id: str = None,
        load_pretrained: bool = True,
        feature_fractions: Sequence[float] = DEFAULT_FEATURE_FRACTIONS,
        token_grid: Sequence[int] = None,
        verbose: bool = True,
    ):
        super().__init__()
        self.num_output_channels = num_output_channels
        self.deep_supervision = enable_deep_supervision

        if not load_pretrained:
            raise ValueError(
                "NeuroVFMUnet has no from-scratch path: the architecture comes from the "
                "released checkpoint. Use a plain nnU-Net trainer for a scratch baseline."
            )
        vit = load_neurovfm_encoder(repo_id, verbose=verbose)
        self.encoder = NeuroVFMEncoder(
            vit,
            num_input_channels=num_input_channels,
            feature_fractions=feature_fractions,
            token_grid=token_grid,
        )

        channels, strides = probe_encoder(self.encoder, num_input_channels, patch_size)
        if verbose:
            print(f"NeuroVFM encoder features: channels {channels}, strides {strides}")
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

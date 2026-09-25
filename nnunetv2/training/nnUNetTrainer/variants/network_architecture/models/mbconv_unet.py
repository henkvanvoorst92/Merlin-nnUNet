"""
An EfficientNet style (MBConv) U-Net that is driven by the nnU-Net plans.

Why this exists: MONAI's `FlexibleUNet` + `efficientnet-bX` encoder (see
`small_models.build_flexible_unet`) is a real EfficientNet, but it cannot follow the
plans. Its block table hard codes a scalar stride per block
(`efficientnet.py: stride=int(options["s"][0])`) and its static "same" padding helper
raises `unequal strides are not possible` when handed a per axis stride, so it always
downsamples 32x isotropically over 5 stages with isotropic 3^3 / 5^3 kernels. On
anisotropic data (say 3.0 x 0.7 x 0.7 mm) the planner asks for something quite
different - e.g. pooling [2, 6, 6] with `[1, 3, 3]` kernels in the first stages - and all
of that is silently dropped.

This module keeps EfficientNet's *block* and drops its *topology*: the encoder is built
from MBConv blocks (inverted bottleneck -> depthwise conv -> squeeze excite -> linear
projection, with stochastic depth on the residual) but the number of stages, the per axis
strides and the per axis kernel sizes come from the plans, exactly like DynUNet. That
makes it an anisotropy aware sibling of the `efficientnet_unet` models rather than a
drop-in EfficientNet, which is why the model is called `mbconv_unet`.

Faithful to EfficientNet:
  * MBConv internals follow `monai.networks.nets.efficientnet.MBConvBlock` step for step:
    1x1 expansion by `expand_ratio` (no expansion when it is 1), depthwise k^3 conv
    (`groups` = expanded channels), squeeze excite sized from the block's *input*
    channels (`max(1, int(in_channels * se_ratio))`), 1x1 linear projection with no
    activation, and a residual only when stride == 1 and in_channels == out_channels.
  * stochastic depth (`drop_connect`) on the residual branch, with the rate scaled
    linearly by block index over the whole encoder, as in the paper and in MONAI.
  * swish/SiLU activations, and the compound width/depth scaling of B0..B7 with the
    official rounding (`_round_filters` / `_round_repeats`, divisor 8).
  * the per stage channel and repeat table of B0, mapped onto the U-Net stages.

Deliberately different:
  * kernel sizes and strides come from the plans, per axis, and may be anisotropic.
  * instance norm by default, not batch norm: nnU-Net trains with batch sizes of ~2, at
    which batch statistics are unusable. EfficientNet's dropout/dropconnect rates from
    the official table are also not reused; only width and depth scale with the B number
    (the third axis of compound scaling is the ImageNet input resolution, which has no
    meaning for a patch based 3D segmentation network).
  * the resolution the widths are attached to is shifted one level finer, because
    nnU-Net's stage 0 is at full resolution while EfficientNet's stem already strides.
  * a U-Net decoder with deep supervision heads at every stage, so the model can be
    trained with the plans' deep supervision scales.

Note on `torch.compile`: the default activation is MONAI's memory efficient swish, which
is a custom autograd Function. Set `memory_efficient_swish=False` to get a plain
`nn.SiLU` if that causes graph breaks.
"""

import math
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from monai.networks.layers.factories import Act, Conv, Pool
from monai.networks.layers.utils import get_norm_layer
from monai.networks.nets.efficientnet import drop_connect

# (width_mult, depth_mult) per B number. The official table also carries an image size and
# dropout/dropconnect rates; only the first two entries transfer to a 3D patch based net.
EFFICIENTNET_WIDTH_DEPTH: Dict[str, Tuple[float, float]] = {
    'b0': (1.0, 1.0),
    'b1': (1.0, 1.1),
    'b2': (1.1, 1.2),
    'b3': (1.2, 1.4),
    'b4': (1.4, 1.8),
    'b5': (1.6, 2.2),
    'b6': (1.8, 2.6),
    'b7': (2.0, 3.1),
    'b8': (2.2, 3.6),
}

# EfficientNet-B0's block table as (out_channels, repeats, expand_ratio), one entry per
# U-Net stage. The official table is 7 groups over 5 resolution levels; here every group
# becomes one stage, so stage s inherits the width EfficientNet uses at resolution level
# s + 1 (our stage 0 is full resolution, EfficientNet's stem already strides by 2).
# Plans with more stages than this repeat the last entry. The kernel size is *not* part of
# the table - it comes from the plans.
BASE_STAGES: Tuple[Tuple[int, int, int], ...] = (
    (16, 1, 1),
    (24, 2, 6),
    (40, 2, 6),
    (80, 3, 6),
    (112, 3, 6),
    (192, 4, 6),
    (320, 1, 6),
)

# EfficientNet-B0's kernel size per block group, in the same stage mapping as
# BASE_STAGES. The planner only ever emits 3 (or 1 for an axis it is not convolving
# across yet), so this is what "the EfficientNet kernel schedule" adds on top of the
# plans; see efficientnet_kernel_sizes.
BASE_KERNELS: Tuple[int, ...] = (3, 3, 5, 3, 5, 5, 3)

STEM_CHANNELS = 32
SE_RATIO = 0.25
DROP_CONNECT_RATE = 0.2
DEFAULT_NORM = ('instance', {'affine': True})


def _to_3list(x: Union[int, Sequence[int]]) -> List[int]:
    if isinstance(x, (tuple, list, np.ndarray)):
        assert len(x) == 3, f"expected 3 values, got {x}"
        return [int(i) for i in x]
    return [int(x)] * 3


def topology_from_spacing(spacing: Sequence[float], n_downsamplings: int = 5,
                          anisotropy_threshold: float = 2.0
                          ) -> Tuple[List[List[int]], List[List[int]]]:
    """
    EfficientNet's fixed stride-2 stages distributed over an anisotropic voxel grid.

    Same rule as nnU-Net's planner (network_topology.get_pool_and_conv_props): an axis is
    only pooled while its *current* spacing is within `anisotropy_threshold` of the finest
    current spacing, and its conv kernel stays 1 until it is (once 3, always 3). Pooling an
    axis doubles its spacing, so a coarse axis waits for the fine ones to catch up and the
    receptive field stays isotropic in millimetres - which is what makes the voxel strides
    and kernels anisotropic.

    The one difference from the planner: the number of downsampling stages is fixed by
    EfficientNet (`n_downsamplings`, 5 = 32x on the finest axis) instead of by how far the
    patch size can be halved. The patch size therefore has to be divisible by the
    cumulative product per axis, which the trainer checks at startup.

    Returns (strides, kernel_sizes), n_downsamplings + 1 entries each, in nnU-Net's
    convention: entry 0 is the full resolution stage and always has stride 1.
    """
    assert len(spacing) == 3, f"expected a 3D spacing, got {spacing}"
    assert n_downsamplings >= 1, f"need at least one downsampling, got {n_downsamplings}"
    current = [float(s) for s in spacing]
    strides: List[List[int]] = [[1, 1, 1]]
    kernels: List[List[int]] = []
    kernel = [1, 1, 1]
    for _ in range(n_downsamplings):
        finest = min(current)
        active = [i for i in range(3) if current[i] / finest < anisotropy_threshold]
        # once an axis is convolved across it stays that way, as in the planner
        kernel = [3 if (i in active or kernel[i] == 3) else 1 for i in range(3)]
        kernels.append(list(kernel))
        strides.append([2 if i in active else 1 for i in range(3)])
        for i in active:
            current[i] *= 2
    # the bottleneck always convolves across every axis, as in the planner
    kernels.append([3, 3, 3])
    return strides, kernels


def efficientnet_kernel_sizes(plans_kernel_sizes: Sequence[Sequence[int]],
                              n_stages: int) -> List[List[int]]:
    """
    EfficientNet's per stage kernel size, projected onto an anisotropic voxel grid.

    The planner decides *which axes* may be convolved across at each stage: it emits a 1
    for an axis whose spacing is still more than a factor 2 coarser than the finest, and a
    3 once that axis has caught up (network_topology.get_pool_and_conv_props). That
    decision is spacing driven and is what keeps the receptive field isotropic in mm, so
    it is preserved exactly. What changes is the size used on the axes that *are* active:
    the planner always says 3, EfficientNet uses 3 or 5 depending on the block group
    (BASE_KERNELS), so a stage the planner wrote as [1, 3, 3] becomes [1, 5, 5] when
    EfficientNet's table calls for a 5 there.

    The result is therefore anisotropic in voxels precisely because the grid is
    anisotropic, and isotropic in physical space, which is the point.
    """
    base = list(BASE_KERNELS) + [BASE_KERNELS[-1]] * max(0, n_stages - len(BASE_KERNELS))
    return [[1 if k == 1 else base[s] for k in _to_3list(ks)]
            for s, ks in enumerate(list(plans_kernel_sizes)[:n_stages])]


def round_filters(filters: int, width_mult: float, divisor: int = 8) -> int:
    """EfficientNet's width scaling, identical to MONAI's `_round_filters`."""
    if not width_mult:
        return filters
    filters_float = filters * width_mult
    new_filters = max(divisor, int(filters_float + divisor / 2) // divisor * divisor)
    if new_filters < 0.9 * filters_float:  # prevent rounding down by more than 10%
        new_filters += divisor
    return int(new_filters)


def round_repeats(repeats: int, depth_mult: float) -> int:
    """EfficientNet's depth scaling, identical to MONAI's `_round_repeats`."""
    if not depth_mult:
        return repeats
    return int(math.ceil(depth_mult * repeats))


class MBConv3d(nn.Module):
    """
    Mobile inverted bottleneck with squeeze excite, per axis kernel size and stride.

    Same computation as `monai.networks.nets.efficientnet.MBConvBlock`, with two changes:
    the padding is derived from the kernel size (`k // 2`) instead of from a precomputed
    ImageNet image size, and `kernel_size` / `stride` may be 3-tuples. Both are what makes
    an anisotropic, plans driven schedule possible.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: Union[int, Sequence[int]] = 3,
                 stride: Union[int, Sequence[int]] = 1,
                 expand_ratio: int = 6, se_ratio: float = SE_RATIO, id_skip: bool = True,
                 norm: Union[str, Tuple] = DEFAULT_NORM, drop_connect_rate: float = 0.0,
                 memory_efficient_swish: bool = True):
        super().__init__()
        conv_type = Conv['conv', 3]
        pool_type = Pool['adaptiveavg', 3]

        kernel_size = _to_3list(kernel_size)
        self.stride = _to_3list(stride)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expand_ratio = expand_ratio
        self.drop_connect_rate = drop_connect_rate
        # the residual only exists when the block preserves shape and width
        self.id_skip = bool(id_skip) and all(s == 1 for s in self.stride) \
            and in_channels == out_channels
        self.has_se = se_ratio is not None and 0.0 < se_ratio <= 1.0

        mid_channels = in_channels * expand_ratio

        # 1. inverted bottleneck expansion (skipped when expand_ratio == 1, as in the paper)
        if expand_ratio != 1:
            self.expand_conv = conv_type(in_channels, mid_channels, kernel_size=1, bias=False)
            self.norm0 = get_norm_layer(name=norm, spatial_dims=3, channels=mid_channels)
        else:
            self.expand_conv = None
            self.norm0 = None

        # 2. depthwise conv - the only place the stride and the spatial kernel live
        self.depthwise_conv = conv_type(mid_channels, mid_channels, groups=mid_channels,
                                        kernel_size=kernel_size, stride=self.stride,
                                        padding=[k // 2 for k in kernel_size], bias=False)
        self.norm1 = get_norm_layer(name=norm, spatial_dims=3, channels=mid_channels)

        # 3. squeeze excite, sized from the block's input channels (not the expanded ones)
        if self.has_se:
            num_squeezed = max(1, int(in_channels * se_ratio))
            self.se_pool = pool_type(1)
            self.se_reduce = conv_type(mid_channels, num_squeezed, kernel_size=1)
            self.se_expand = conv_type(num_squeezed, mid_channels, kernel_size=1)

        # 4. linear projection - no activation after this norm, that is the point of the
        # linear bottleneck (MobileNetV2, arXiv:1801.04381)
        self.project_conv = conv_type(mid_channels, out_channels, kernel_size=1, bias=False)
        self.norm2 = get_norm_layer(name=norm, spatial_dims=3, channels=out_channels)

        self.act = Act['memswish'](inplace=True) if memory_efficient_swish else nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inputs = x
        if self.expand_conv is not None:
            x = self.act(self.norm0(self.expand_conv(x)))
        x = self.act(self.norm1(self.depthwise_conv(x)))

        if self.has_se:
            squeezed = self.se_pool(x)
            squeezed = self.se_expand(self.act(self.se_reduce(squeezed)))
            x = torch.sigmoid(squeezed) * x

        x = self.norm2(self.project_conv(x))

        if self.id_skip:
            # residual + drop_connect together are stochastic depth
            if self.drop_connect_rate:
                x = drop_connect(x, p=self.drop_connect_rate, training=self.training)
            x = x + inputs
        return x


class ConvBlock3d(nn.Module):
    """Two conv -> norm -> act, the plain decoder block (what FlexibleUNet's decoder uses)."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: Union[int, Sequence[int]] = 3,
                 norm: Union[str, Tuple] = DEFAULT_NORM,
                 memory_efficient_swish: bool = True):
        super().__init__()
        conv_type = Conv['conv', 3]
        kernel_size = _to_3list(kernel_size)
        padding = [k // 2 for k in kernel_size]
        act = Act['memswish'](inplace=True) if memory_efficient_swish else nn.SiLU(inplace=True)
        self.block = nn.Sequential(
            conv_type(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            get_norm_layer(name=norm, spatial_dims=3, channels=out_channels),
            act,
            conv_type(out_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            get_norm_layer(name=norm, spatial_dims=3, channels=out_channels),
            Act['memswish'](inplace=True) if memory_efficient_swish else nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MBConvUNet(nn.Module):
    """
    EfficientNet style encoder + U-Net decoder, configured from the nnU-Net plans.

    strides / kernel_sizes: one 3-tuple per stage, as the plans provide them
        (`pool_op_kernel_sizes` / `conv_kernel_sizes`). Stage s downsamples by strides[s]
        relative to stage s - 1, so the total downsampling per axis is the cumulative
        product - the same convention DynUNet and nnU-Net's PlainConvUNet use, and the
        reason the input patch size must be divisible by that product per axis.
    width_mult / depth_mult: EfficientNet's compound scaling coefficients, see
        `EFFICIENTNET_WIDTH_DEPTH` and `mbconv_stage_config`.
    decoder_kernel_sizes: kernels for the decoder blocks; defaults to kernel_sizes. Kept
        separate because a dense k5 conv is ~4.6x the weights of a k3 while a depthwise
        one is nearly free, so EfficientNet's 3/5 schedule belongs in the encoder only.
    decoder_channels: one per stage, coarsest last; defaults to the encoder widths.
    decoder_block: 'conv' (two plain convs, cheap) or 'mbconv' (inverted bottleneck at
        the decoder's resolution too, faithful but memory hungry - expanding 6x at full
        resolution OOMed a 16 GB card on 2 x 1 x (28, 256, 256), hence 'conv' by default).

    With deep_supervision the forward returns `n_stages - 1` logit maps, finest first,
    matching `nnUNetTrainer._get_deep_supervision_scales`.
    """

    def __init__(self, in_channels: int, num_classes: int,
                 strides: Sequence[Sequence[int]], kernel_sizes: Sequence[Sequence[int]],
                 decoder_kernel_sizes: Sequence[Sequence[int]] = None,
                 width_mult: float = 1.0, depth_mult: float = 1.0,
                 stem_channels: int = STEM_CHANNELS,
                 stage_channels: Sequence[int] = None, stage_repeats: Sequence[int] = None,
                 expand_ratios: Sequence[int] = None, se_ratio: float = SE_RATIO,
                 decoder_channels: Sequence[int] = None, decoder_block: str = 'conv',
                 norm: Union[str, Tuple] = DEFAULT_NORM,
                 drop_connect_rate: float = DROP_CONNECT_RATE,
                 deep_supervision: bool = True, memory_efficient_swish: bool = True):
        super().__init__()
        conv_type = Conv['conv', 3]
        self.strides = [_to_3list(s) for s in strides]
        self.kernel_sizes = [_to_3list(k) for k in kernel_sizes]
        # EfficientNet's k5 costs almost nothing in a depthwise encoder block but is ~4.6x
        # the weights of a k3 in a dense decoder conv, so the decoder keeps its own (by
        # default the planner's) kernels
        self.decoder_kernel_sizes = [_to_3list(k) for k in decoder_kernel_sizes] \
            if decoder_kernel_sizes is not None else list(self.kernel_sizes)
        n_stages = len(self.strides)
        assert len(self.kernel_sizes) == n_stages, \
            f"need one kernel size per stage, got {len(self.kernel_sizes)} for {n_stages} stages"
        assert len(self.decoder_kernel_sizes) == n_stages, \
            f"need one decoder kernel size per stage, got {len(self.decoder_kernel_sizes)}"
        assert n_stages >= 2, "an encoder/decoder needs at least 2 stages"
        assert decoder_block in ('conv', 'mbconv'), f"unknown decoder_block {decoder_block}"

        channels, repeats, expands = mbconv_stage_config(n_stages, width_mult, depth_mult,
                                                         stage_channels, stage_repeats,
                                                         expand_ratios)
        self.stage_channels = channels
        self.deep_supervision = deep_supervision
        # per axis total downsampling, needed to validate the input patch size
        self.total_downsampling = np.prod(np.array(self.strides), axis=0).astype(int).tolist()

        # ---------------- stem: a plain conv, as in EfficientNet ----------------
        stem_out = round_filters(stem_channels, width_mult)
        self.stem = nn.Sequential(
            conv_type(in_channels, stem_out, kernel_size=self.kernel_sizes[0],
                      stride=self.strides[0],
                      padding=[k // 2 for k in self.kernel_sizes[0]], bias=False),
            get_norm_layer(name=norm, spatial_dims=3, channels=stem_out),
            Act['memswish'](inplace=True) if memory_efficient_swish else nn.SiLU(inplace=True),
        )

        # ---------------- encoder: MBConv stages ----------------
        # the drop_connect rate ramps linearly over all blocks (paper + MONAI)
        total_blocks = sum(repeats)
        block_idx = 0
        self.encoder_stages = nn.ModuleList()
        prev_channels = stem_out
        for s in range(n_stages):
            blocks = []
            for r in range(repeats[s]):
                blocks.append(MBConv3d(
                    in_channels=prev_channels if r == 0 else channels[s],
                    out_channels=channels[s],
                    kernel_size=self.kernel_sizes[s],
                    # the stem already applied strides[0], so stage 0 never strides again
                    stride=self.strides[s] if (r == 0 and s > 0) else 1,
                    expand_ratio=expands[s], se_ratio=se_ratio, norm=norm,
                    drop_connect_rate=drop_connect_rate * block_idx / max(1, total_blocks),
                    memory_efficient_swish=memory_efficient_swish))
                block_idx += 1
            self.encoder_stages.append(nn.Sequential(*blocks))
            prev_channels = channels[s]

        # ---------------- decoder ----------------
        dec_channels = [int(c) for c in decoder_channels] if decoder_channels is not None \
            else list(channels)
        assert len(dec_channels) == n_stages, \
            f"need one decoder channel count per stage, got {len(dec_channels)} for {n_stages}"
        self.decoder_channels = dec_channels

        self.upsamples = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        # decoder stage d goes from stage d + 1 up to stage d, for d = n - 2 .. 0
        for d in range(n_stages - 2, -1, -1):
            below = dec_channels[d + 1] if d + 1 < n_stages - 1 else channels[n_stages - 1]
            self.upsamples.append(nn.ConvTranspose3d(below, dec_channels[d],
                                                     kernel_size=self.strides[d + 1],
                                                     stride=self.strides[d + 1], bias=False))
            fused_in = dec_channels[d] + channels[d]  # upsampled + skip
            if decoder_block == 'conv':
                self.decoder_blocks.append(ConvBlock3d(fused_in, dec_channels[d],
                                                       kernel_size=self.decoder_kernel_sizes[d],
                                                       norm=norm,
                                                       memory_efficient_swish=memory_efficient_swish))
            else:
                self.decoder_blocks.append(MBConv3d(fused_in, dec_channels[d],
                                                    kernel_size=self.decoder_kernel_sizes[d], stride=1,
                                                    expand_ratio=expands[d], se_ratio=se_ratio,
                                                    norm=norm, drop_connect_rate=0.0,
                                                    memory_efficient_swish=memory_efficient_swish))

        # one 1x1x1 head per decoder stage; they are always built so a network created for
        # inference (deep_supervision=False) can load a checkpoint trained with it
        self.heads = nn.ModuleList([conv_type(dec_channels[d], num_classes, kernel_size=1)
                                    for d in range(n_stages - 2, -1, -1)])

        self.apply(_init_weights)

    def _check_input(self, x: torch.Tensor):
        shape = list(x.shape[2:])
        bad = [(i, s, d) for i, (s, d) in enumerate(zip(shape, self.total_downsampling)) if s % d]
        if bad:
            raise RuntimeError(
                f"{type(self).__name__}: input spatial shape {shape} is not divisible by the "
                f"plans' total downsampling {self.total_downsampling} on axis/axes "
                f"{[b[0] for b in bad]}. The patch size from the plans always is; if this "
                f"fires, the patch size was overridden.")

    def forward(self, x: torch.Tensor):
        self._check_input(x)
        skips = []
        x = self.stem(x)
        for stage in self.encoder_stages:
            x = stage(x)
            skips.append(x)

        # coarsest first: skips[-1] is the bottleneck, so it is not a skip but the input
        outputs = []
        x = skips[-1]
        for i, (up, block) in enumerate(zip(self.upsamples, self.decoder_blocks)):
            d = len(skips) - 2 - i
            x = up(x)
            x = block(torch.cat((x, skips[d]), dim=1))
            outputs.append(self.heads[i](x))

        # decoder ran coarse -> fine, nnU-Net wants finest first
        outputs = outputs[::-1]
        return outputs if self.deep_supervision else outputs[0]

    def set_deep_supervision_enabled(self, enabled: bool):
        self.deep_supervision = bool(enabled)


def _init_weights(module: nn.Module):
    """He init, as in MONAI's EfficientNet `_initialize_weights`."""
    if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def mbconv_stage_config(n_stages: int, width_mult: float = 1.0, depth_mult: float = 1.0,
                        stage_channels: Sequence[int] = None, stage_repeats: Sequence[int] = None,
                        expand_ratios: Sequence[int] = None
                        ) -> Tuple[List[int], List[int], List[int]]:
    """
    EfficientNet's B0 stage table (BASE_STAGES) stretched/cut to n_stages and scaled by the
    compound width/depth coefficients. Plans deeper than the table repeat its last entry
    (320 channels), which is also where nnU-Net's own width cap sits.
    """
    base = list(BASE_STAGES) + [BASE_STAGES[-1]] * max(0, n_stages - len(BASE_STAGES))
    base = base[:n_stages]

    channels = [int(c) for c in stage_channels] if stage_channels is not None \
        else [round_filters(c, width_mult) for c, _, _ in base]
    repeats = [int(r) for r in stage_repeats] if stage_repeats is not None \
        else [round_repeats(r, depth_mult) for _, r, _ in base]
    expands = [int(e) for e in expand_ratios] if expand_ratios is not None \
        else [e for _, _, e in base]

    for name, seq in (('stage_channels', channels), ('stage_repeats', repeats),
                      ('expand_ratios', expands)):
        assert len(seq) == n_stages, f"{name} needs {n_stages} entries, got {len(seq)}"
    return channels, repeats, expands

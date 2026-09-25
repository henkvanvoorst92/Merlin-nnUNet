"""
Small / lightweight 3D segmentation backbones for nnU-Net, taken off the shelf.

With one exception (`mbconv_unet`, see below) nothing in this file defines a conv /
norm / attention block: every architecture is instantiated from MONAI's model zoo
(https://docs.monai.io/en/stable/networks.html), which ships maintained, unit tested 3D
implementations. The only local code is the thin adapter that

  1. feeds the nnU-Net plans (`n_stages`, `strides`, `kernel_sizes`) into the MONAI
     constructor, so patch sizes and anisotropy always line up, and
  2. normalises the output to nnU-Net's convention: a single logit cube (B, num_classes,
     X, Y, Z), or with deep supervision a list of logit cubes, highest resolution first,
     with exactly `n_stages - 1` entries (see `nnUNetTrainer._get_deep_supervision_scales`).

Available models (`SMALL_MODELS`):

  key                 MONAI class                          deep supervision      pretrained
  ------------------  -----------------------------------  --------------------  --------------------
  dynunet             DynUNet                              native, plans scales  -
  lite_ensam          SegResNetDS (init_filters=8)          native, isotropic     -
  segresnet           SegResNetDS                          native, isotropic     -
  attention_unet      AttentionUnet                        none                  -
  efficientnet_unet   FlexibleUNet / efficientnet-b0       none                  -
  mbconv_unet         MBConvUNet (local, plans driven)      native, plans scales  -
  resnet_unet         FlexibleUNet / resnet10..resnet200    none                  MedicalNet (HF hub)

`dynunet` is MONAI's port of nnU-Net's dynamic U-Net: it consumes the plans' per stage
kernel sizes and strides directly and has real deep supervision, so it is the closest
off-the-shelf match to nnU-Net and the recommended default. `lite_ensam` is a
SegResNetDS at the width of Lite ENSAM (arXiv:2511.01600, init_filters=8: ~1.3M params at
4 stages, ~5M at 5 - SegResNetDS doubles its width per stage with no cap); the paper's
RECIST cross-attention is not part of it, this is a plain image -> mask network.
`resnet_unet` is the only pretrained option: `pretrained=True` pulls the 3D MedicalNet
ResNet weights from https://huggingface.co/TencentMedicalNet via MONAI (requires
`huggingface_hub`, one input channel and batch norm).

Models marked "none" have no deep supervision heads. `SmallModel` reports this through
`supports_deep_supervision`, and `MynnUNetTrainerSmallModels` switches deep supervision
off for them (nnU-Net trains fine without it, see `nnUNetTrainerNoDeepSupervision`).

Models marked "isotropic" always halve every axis per stage, i.e. they ignore the plans'
anisotropic strides; the trainer caps their number of stages at the number of isotropic
halvings the patch size allows and makes the deep supervision scales isotropic to match.
The `FlexibleUNet` backbones additionally want patch sizes that are a multiple of 32 per
axis (their encoders downsample 32x); the trainer warns when the plans do not provide it.

`mbconv_unet` is the exception to the "off the shelf only" rule: MONAI's EfficientNet
cannot express an anisotropic stride (it raises `unequal strides are not possible`), so
models/mbconv_unet.py implements the MBConv block locally and builds an EfficientNet
style encoder on the plans' per axis strides and kernel sizes. It is the anisotropy aware
counterpart of `efficientnet_unet` and, like `dynunet`, has real deep supervision.

Use `SmallModel` (same signature as `MerlinUnet`) from a trainer's
`build_network_architecture`.
"""

import os
from typing import Callable, Dict, List, NamedTuple, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from monai.networks.nets import AttentionUnet, DynUNet, FlexibleUNet, SegResNetDS

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.mbconv_unet import (
    EFFICIENTNET_WIDTH_DEPTH, MBConvUNet, efficientnet_kernel_sizes, topology_from_spacing)


# ----------------------------------------------------------------------------------
# plans -> MONAI constructor arguments
# ----------------------------------------------------------------------------------
def to_3list(x: Union[int, Sequence[int]]) -> List[int]:
    if isinstance(x, (tuple, list, np.ndarray)):
        assert len(x) == 3, f"expected 3 values, got {x}"
        return [int(i) for i in x]
    return [int(x)] * 3


def per_stage(values, n_stages: int, fallback: Sequence) -> List[List[int]]:
    """One 3-tuple per stage (strides / kernel sizes), cut to n_stages."""
    values = list(fallback) if values is None else list(values)
    assert len(values) >= n_stages, f"need at least {n_stages} entries, got {values}"
    return [to_3list(v) for v in values[:n_stages]]


def channels_per_stage(n_stages: int, init_filters: int, max_filters: int) -> List[int]:
    return [min(init_filters * 2 ** s, max_filters) for s in range(n_stages)]


# ----------------------------------------------------------------------------------
# builders: plans (+ overrides) -> MONAI network
# ----------------------------------------------------------------------------------
def build_dynunet(in_channels: int, num_classes: int, n_stages: int, deep_supervision: bool,
                  strides=None, kernel_sizes=None, filters: Sequence[int] = None,
                  init_filters: int = 16, max_filters: int = 320, res_block: bool = True,
                  dropout: float = None, **ignored) -> nn.Module:
    """
    MONAI DynUNet, the nnU-Net style dynamic U-Net, configured straight from the plans.
    Deep supervision gives 1 + (n_stages - 2) = n_stages - 1 outputs.
    """
    strides = per_stage(strides, n_stages, [1] + [2] * (n_stages - 1))
    kernel_sizes = per_stage(kernel_sizes, n_stages, [3] * n_stages)
    filters = list(filters) if filters is not None else channels_per_stage(n_stages, init_filters, max_filters)
    net = DynUNet(spatial_dims=3, in_channels=in_channels, out_channels=num_classes,
                  kernel_size=kernel_sizes, strides=strides, upsample_kernel_size=strides[1:],
                  filters=filters, dropout=dropout, norm_name=("instance", {"affine": True}),
                  deep_supervision=deep_supervision, deep_supr_num=max(1, n_stages - 2),
                  res_block=res_block)
    if deep_supervision:
        # DynUNet.forward resamples every deep supervision output back to full resolution
        # and stacks them, while nnU-Net wants them at their own resolution - which is what
        # net.heads holds after a forward pass (the skip layers fill it either way). So the
        # stacking is switched off here and SmallModel.forward reads net.heads instead.
        net.deep_supervision = False
    return net


def build_segresnet_ds(in_channels: int, num_classes: int, n_stages: int, deep_supervision: bool,
                       init_filters: int = 16, blocks_down: Sequence[int] = None,
                       norm: str = 'instance', **ignored) -> nn.Module:
    """MONAI SegResNetDS: residual SegResNet encoder with native deep supervision."""
    blocks_down = tuple(blocks_down) if blocks_down is not None else tuple([1] + [2] * (n_stages - 2) + [4])
    assert len(blocks_down) == n_stages, "blocks_down must have one entry per stage"
    return SegResNetDS(spatial_dims=3, init_filters=init_filters, in_channels=in_channels,
                       out_channels=num_classes, norm=norm, blocks_down=blocks_down,
                       dsdepth=(n_stages - 1) if deep_supervision else 1)


def build_attention_unet(in_channels: int, num_classes: int, n_stages: int, deep_supervision: bool,
                         strides=None, channels: Sequence[int] = None, init_filters: int = 20,
                         max_filters: int = 160, kernel_size: int = 3, dropout: float = 0.0,
                         **ignored) -> nn.Module:
    """
    MONAI AttentionUnet (Oktay et al. 2018): plain U-Net with additive attention gates on
    the skips. It honours the plans' strides but has a single kernel size for all stages
    and no deep supervision heads.
    """
    strides = per_stage(strides, n_stages, [1] + [2] * (n_stages - 1))
    channels = list(channels) if channels is not None else channels_per_stage(n_stages, init_filters, max_filters)
    # strides[0] is the (non downsampling) input stage, AttentionUnet takes the n_stages - 1
    # downsampling strides only
    return AttentionUnet(spatial_dims=3, in_channels=in_channels, out_channels=num_classes,
                         channels=channels, strides=strides[1:], kernel_size=kernel_size,
                         up_kernel_size=kernel_size, dropout=dropout)


def build_flexible_unet(in_channels: int, num_classes: int, deep_supervision: bool,
                        backbone: str = 'efficientnet-b0', pretrained: bool = False,
                        decoder_channels: Sequence[int] = (64, 32, 16, 8, 8),
                        norm: Union[str, Tuple] = None, dropout: float = 0.0,
                        **ignored) -> nn.Module:
    """
    MONAI FlexibleUNet: a U-Net decoder on a classification backbone
    (efficientnet-b0..b8 / l2, resnet10..resnet200). The encoder fixes the downsampling
    to 32x per axis, so the plans' strides are not used.

    pretrained=True loads the MedicalNet 3D ResNet weights from the HuggingFace hub
    (resnet backbones, single input channel, batch norm) - the only pretrained option
    MONAI offers for 3D here, ImageNet efficientnet weights are 2D only.
    """
    if pretrained and (in_channels != 1 or not backbone.startswith('resnet')):
        print(f"[small_models] no 3D pretrained weights for {backbone} with {in_channels} input "
              f"channel(s), training from scratch")
        pretrained = False
    if norm is None:
        # MedicalNet was trained with batch norm; without those weights instance norm is the
        # safer choice for nnU-Net's small batch sizes
        norm = ('batch', {'eps': 1e-3, 'momentum': 0.1}) if pretrained else ('instance', {'affine': True})
    return FlexibleUNet(in_channels=in_channels, out_channels=num_classes, backbone=backbone,
                        pretrained=pretrained, decoder_channels=tuple(decoder_channels),
                        spatial_dims=3, norm=norm, dropout=dropout)


def build_mbconv_unet(in_channels: int, num_classes: int, n_stages: int, deep_supervision: bool,
                      strides=None, kernel_sizes=None, model: str = 'b0',
                      width_mult: float = None, depth_mult: float = None,
                      efficientnet_kernels: bool = False, decoder_kernel_sizes=None,
                      spacing: Sequence[float] = None, n_downsamplings: int = 5,
                      **model_kwargs) -> nn.Module:
    """
    The local EfficientNet style U-Net (models/mbconv_unet.py): MBConv encoder, but the
    number of stages and the per axis strides / kernel sizes come from the plans, so it
    handles anisotropy the way nnU-Net intends. Deep supervision gives n_stages - 1 outputs.

    `model` selects the compound scaling of B0..B8 (width and depth); `width_mult` /
    `depth_mult` override it.

    The topology normally comes straight from the plans, which is what
    experiment_planning/plan_efficientnet_unet.py writes: `strides` and `kernel_sizes`
    already spread EfficientNet's downsamplings over the configuration's voxel grid, and
    `decoder_kernel_sizes` holds the (cheaper) kernels for the dense decoder convs. Two
    conveniences for building the model outside that path:
      * `spacing`: derive strides/kernel_sizes here instead, via topology_from_spacing.
        Note nnU-Net's deep supervision scales read arch_kwargs['strides'], so a trainer
        must not use this - the plans and the network would disagree.
      * `efficientnet_kernels`: resize the active axes of `kernel_sizes` to EfficientNet's
        3/5 schedule. Off by default because the planner already applied it.

    Unlike build_flexible_unet this builder has no **ignored: every plan entry it is handed
    is either used or an error.
    """
    if spacing is not None:
        strides, kernel_sizes = topology_from_spacing(spacing, n_downsamplings)
        n_stages = len(strides)
        decoder_kernel_sizes = None
    strides = per_stage(strides, n_stages, [1] + [2] * (n_stages - 1))
    kernel_sizes = per_stage(kernel_sizes, n_stages, [3] * n_stages)
    # the decoder's convs are dense, where a k5 costs 4.6x a k3 (a depthwise k5 is nearly
    # free), so EfficientNet's 3/5 schedule belongs to the encoder only
    decoder_kernel_sizes = per_stage(decoder_kernel_sizes, n_stages, kernel_sizes) \
        if decoder_kernel_sizes is not None else kernel_sizes
    if efficientnet_kernels:
        kernel_sizes = efficientnet_kernel_sizes(kernel_sizes, n_stages)
    key = str(model).lower().replace('efficientnet-', '')
    assert key in EFFICIENTNET_WIDTH_DEPTH, \
        f"unknown model {model}, pick one of {sorted(EFFICIENTNET_WIDTH_DEPTH)}"
    default_width, default_depth = EFFICIENTNET_WIDTH_DEPTH[key]
    return MBConvUNet(in_channels=in_channels, num_classes=num_classes, strides=strides,
                      kernel_sizes=kernel_sizes,
                      decoder_kernel_sizes=decoder_kernel_sizes,
                      width_mult=default_width if width_mult is None else width_mult,
                      depth_mult=default_depth if depth_mult is None else depth_mult,
                      deep_supervision=deep_supervision, **model_kwargs)


# ----------------------------------------------------------------------------------
# the model zoo
# ----------------------------------------------------------------------------------
class ModelSpec(NamedTuple):
    build: Callable[..., nn.Module]
    deep_supervision: str  # 'dynunet' (read from net.heads) | 'list' (native list) | 'none'
    isotropic: bool        # ignores the plans' strides and halves every axis per stage
    defaults: Dict         # model kwargs on top of the plans
    doc: str


SMALL_MODELS: Dict[str, ModelSpec] = {
    'dynunet': ModelSpec(
        build_dynunet, 'dynunet', False, {'init_filters': 16, 'max_filters': 320},
        'MONAI DynUNet, nnU-Net style, plans driven strides/kernels, real deep supervision'),
    'lite_ensam': ModelSpec(
        build_segresnet_ds, 'list', True, {'init_filters': 8},
        'MONAI SegResNetDS at Lite ENSAM width (arXiv:2511.01600), promptless, ~1.3M params '
        'at 4 stages / ~5M at 5 (no width cap)'),
    'segresnet': ModelSpec(
        build_segresnet_ds, 'list', True, {'init_filters': 16},
        'MONAI SegResNetDS'),
    'attention_unet': ModelSpec(
        build_attention_unet, 'none', False, {'init_filters': 20, 'max_filters': 160},
        'MONAI AttentionUnet, attention gated skips, no deep supervision'),
    'efficientnet_unet': ModelSpec(
        build_flexible_unet, 'none', True,
        {'backbone': 'efficientnet-b0', 'decoder_channels': (64, 32, 16, 8, 8)},
        'MONAI FlexibleUNet with a 3D efficientnet-b0 encoder (inverted residual + SE, '
        'the MobileNet family), no deep supervision'),
    'mbconv_unet': ModelSpec(
        build_mbconv_unet, 'list', False, {'model': 'b0'},
        'EfficientNet style MBConv U-Net (local), plans driven per axis strides and kernel '
        'sizes, native deep supervision'),
    'resnet_unet': ModelSpec(
        build_flexible_unet, 'none', True,
        {'backbone': 'resnet10', 'pretrained': True, 'decoder_channels': (64, 32, 16, 8, 8)},
        'MONAI FlexibleUNet with a 3D ResNet encoder, MedicalNet pretrained from the '
        'HuggingFace hub, no deep supervision'),
}


def supports_deep_supervision(model_name: str) -> bool:
    return SMALL_MODELS[model_name].deep_supervision != 'none'


def is_isotropic_model(model_name: str) -> bool:
    """True if the model ignores the plans' strides and halves every axis per stage."""
    return SMALL_MODELS[model_name].isotropic


def resolve_model_name(architecture_class_name: str, default: str = 'dynunet') -> str:
    """Pick a model from a (plans) architecture string, e.g. '...small_models.DynUNet'."""
    if architecture_class_name is None:
        return default
    name = architecture_class_name.lower()
    for key in SMALL_MODELS:
        if key in name or key.replace('_', '') in name.replace('_', ''):
            return key
    return default


# ----------------------------------------------------------------------------------
# nnU-Net entry point
# ----------------------------------------------------------------------------------
class SmallModel(nn.Module):
    """
    Drop-in replacement for `MerlinUnet` in a trainer's `build_network_architecture`.

    The nnU-Net plans (`arch_init_kwargs`) provide `n_stages`, per stage `strides` and
    `kernel_sizes`, so the number of downsamplings, the anisotropy and the number of deep
    supervision outputs (`n_stages - 1`) match the configuration being trained.

    model_name:   one of SMALL_MODELS; if None it is inferred from architecture_class_name.
    model_kwargs: forwarded to the builder (init_filters, filters, backbone, pretrained,
                  decoder_channels, blocks_down, ...) and overrides the plans / defaults.
    """

    def __init__(self,
                 architecture_class_name: str,
                 arch_init_kwargs: dict,
                 arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]] = (),
                 num_input_channels: int = 1,
                 num_output_channels: int = 3,
                 enable_deep_supervision: bool = False,
                 model_name: str = None,
                 **model_kwargs):
        super().__init__()
        arch_init_kwargs = arch_init_kwargs or {}
        self.model_name = model_name or resolve_model_name(architecture_class_name)
        spec = SMALL_MODELS[self.model_name]
        self.ds_style = spec.deep_supervision
        self.supports_deep_supervision = spec.deep_supervision != 'none'
        self.num_output_channels = num_output_channels

        if enable_deep_supervision and not self.supports_deep_supervision:
            print(f"[small_models] {self.model_name} has no deep supervision heads, "
                  f"training with a single output (the trainer should set "
                  f"enable_deep_supervision=False)")
        self.deep_supervision = bool(enable_deep_supervision) and self.supports_deep_supervision

        strides = arch_init_kwargs.get('strides', None)
        kwargs = dict(in_channels=num_input_channels,
                      num_classes=num_output_channels,
                      n_stages=arch_init_kwargs.get('n_stages', len(strides) if strides is not None else 5),
                      strides=strides,
                      kernel_sizes=arch_init_kwargs.get('kernel_sizes', None))
        kwargs.update(spec.defaults)
        kwargs.update(model_kwargs)      # trainer overrides win (e.g. a capped n_stages)
        # the deep supervision heads are always built (they are a 1x1 conv each), so a
        # network built for inference (enable_deep_supervision=False) can load a checkpoint
        # trained with deep supervision. Whether they are returned is a runtime flag.
        kwargs['deep_supervision'] = self.supports_deep_supervision

        self.model = spec.build(**kwargs)

    def forward(self, x):
        out = self.model(x)

        if self.ds_style == 'dynunet' and self.deep_supervision:
            # net.heads: the deep supervision logits at their native resolution, finest first
            return [out] + list(self.model.heads)
        if isinstance(out, (list, tuple)):
            # SegResNetDS returns a list in train mode and a single tensor in eval mode
            out = list(out)
            return out if self.deep_supervision else out[0]
        return [out] if self.deep_supervision else out

    def set_deep_supervision_enabled(self, enabled: bool):
        self.deep_supervision = bool(enabled) and self.supports_deep_supervision


def build_small_model(model_name: str,
                      num_input_channels: int = 1,
                      num_output_channels: int = 3,
                      arch_init_kwargs: dict = None,
                      enable_deep_supervision: bool = False,
                      **model_kwargs) -> SmallModel:
    return SmallModel(None, arch_init_kwargs or {}, (), num_input_channels, num_output_channels,
                      enable_deep_supervision, model_name=model_name, **model_kwargs)


# ----------------------------------------------------------------------------------
# how much does this thing cost?
# ----------------------------------------------------------------------------------
def format_bytes(n_bytes: float) -> str:
    for unit in ('B', 'KB', 'MB', 'GB'):
        if abs(n_bytes) < 1024:
            return f'{n_bytes:.2f} {unit}'
        n_bytes /= 1024
    return f'{n_bytes:.2f} TB'


def process_ram_bytes() -> int:
    """Resident set size of this process (CPU RAM), 0 if it cannot be determined."""
    try:
        import psutil
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        try:
            with open('/proc/self/status') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    return 0


def print_model_size(model: nn.Module,
                     input_shape: Sequence[int] = None,
                     batch_size: int = 1,
                     in_channels: int = 1,
                     optimizer_states_per_param: int = 2,
                     device: Union[str, 'torch.device'] = None,
                     autocast: bool = True,
                     name: str = None,
                     print_fn: Callable[[str], None] = print) -> Dict[str, float]:
    """
    Print (and return) what a model costs to train:

      parameters   total / trainable / frozen count, and the bytes they occupy
      backprop     the gradient buffers (one per trainable parameter) plus the optimizer
                   state (`optimizer_states_per_param` fp32 moments per trainable
                   parameter, 2 for Adam/AdamW, 1 for SGD with momentum, 0 for plain SGD)
      activations  measured with one forward + backward pass on a dummy batch of
                   batch_size x in_channels x input_shape - only if input_shape is given
                   and a CUDA device is available (a 3D pass on CPU is far too slow)
      VRAM         torch.cuda peak allocated / reserved during that pass
      CPU RAM      resident set size of this process

    Everything but the measured pass is an analytic estimate: it ignores allocator
    fragmentation, the loss buffers, cuDNN workspaces, the dataloader workers and (for
    the parameters) the fp16 copies torch.autocast makes during the forward pass. The
    measured pass leaves the model where it found it and empties the cache afterwards,
    so it is safe to call before training starts.

    Returns the same numbers as a dict (bytes / counts) for logging.
    """
    params = list(model.parameters())
    n_total = sum(p.numel() for p in params)
    n_train = sum(p.numel() for p in params if p.requires_grad)
    b_params = sum(p.numel() * p.element_size() for p in params)
    b_buffers = sum(b.numel() * b.element_size() for b in model.buffers())
    b_grads = sum(p.numel() * p.element_size() for p in params if p.requires_grad)
    b_optim = int(optimizer_states_per_param * 4 * n_train)  # optimizer state is fp32
    b_static = b_params + b_buffers + b_grads + b_optim

    header = name or type(model).__name__
    print_fn(f'--- {header}: memory report ---')
    print_fn(f'  parameters        {n_total / 1e6:.2f}M total, {n_train / 1e6:.2f}M trainable, '
             f'{(n_total - n_train) / 1e6:.2f}M frozen')
    print_fn(f'  weights           {format_bytes(b_params)} (+ {format_bytes(b_buffers)} buffers)')
    print_fn(f'  gradients         {format_bytes(b_grads)}')
    print_fn(f'  optimizer state   {format_bytes(b_optim)} '
             f'({optimizer_states_per_param} fp32 moment(s) per trainable parameter)')
    print_fn(f'  -> model + backprop, without activations: {format_bytes(b_static)}')

    report = {'params_total': n_total, 'params_trainable': n_train, 'bytes_params': b_params,
              'bytes_buffers': b_buffers, 'bytes_grads': b_grads, 'bytes_optimizer': b_optim,
              'bytes_static': b_static}

    if device is None and torch.cuda.is_available():
        # respects the torch.cuda.set_device() the (DDP) launcher did
        device = torch.device('cuda', torch.cuda.current_device())
    device = torch.device(device) if device is not None else None

    if input_shape is not None and (device is None or device.type != 'cuda'):
        print_fn('  activations       not measured (no CUDA device)')
    elif input_shape is not None:
        orig_device = params[0].device if params else torch.device('cpu')
        was_training = model.training
        x = out = loss = None
        try:
            model.to(device)
            model.train()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            b_on_device = torch.cuda.memory_allocated(device)

            x = torch.zeros((batch_size, in_channels, *tuple(int(i) for i in input_shape)),
                            device=device)
            with torch.autocast(device.type, enabled=bool(autocast)):
                out = model(x)
                outputs = out if isinstance(out, (list, tuple)) else [out]
                loss = sum(o.float().pow(2).mean() for o in outputs)
            loss.backward()

            b_peak = torch.cuda.max_memory_allocated(device)
            b_reserved = torch.cuda.max_memory_reserved(device)
            # the backward pass allocates the gradients on top of the weights, what is left
            # over the peak are the activations it had to keep for it
            b_act = max(0, b_peak - b_on_device - b_grads)
            shape = f'{batch_size} x {in_channels} x {tuple(int(i) for i in input_shape)}'
            print_fn(f'  activations       {format_bytes(b_act)} for one fwd+bwd on {shape} '
                     f'(autocast={bool(autocast)})')
            print_fn(f'  peak VRAM         {format_bytes(b_peak)} allocated, '
                     f'{format_bytes(b_reserved)} reserved by the caching allocator')
            print_fn(f'  -> estimated training VRAM incl. optimizer state: '
                     f'{format_bytes(b_peak + b_optim)} (loss buffers and the second half of '
                     f'a gradient accumulation step not included)')
            report.update({'bytes_activations': b_act, 'bytes_peak_vram': b_peak,
                           'bytes_reserved_vram': b_reserved,
                           'bytes_train_vram_estimate': b_peak + b_optim})
        except (RuntimeError, ValueError) as e:
            # an OOM here is a result too, it should not take the training down with it
            print_fn(f'  activations       not measured, the probe pass failed: '
                     f'{type(e).__name__}: {str(e)[:200]}')
        finally:
            del x, out, loss
            model.zero_grad(set_to_none=True)
            model.to(orig_device)
            model.train(was_training)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    report['bytes_cpu_rss'] = process_ram_bytes()
    print_fn(f'  CPU RAM           {format_bytes(report["bytes_cpu_rss"])} '
             f'resident for this process (model, python, torch, CUDA context)')
    return report

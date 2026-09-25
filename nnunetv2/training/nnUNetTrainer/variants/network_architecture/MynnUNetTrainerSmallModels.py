"""
Trainers for the off-the-shelf MONAI backbones in models/small_models.py.

Usage (one trainer per architecture, so inference can rebuild the right network from
the checkpoint's trainer_name):

    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerDynUNet
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerLiteENSAM
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerSegResNet
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerAttentionUNet
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerEfficientNetUNetB0
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerEfficientNetUNetB1
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerEfficientNetUNetB2
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerEfficientNetUNetB3
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerIsotropicEfficientNetUNet \
                              -p EfficientNetUNetPlans
    python my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerResNetUNet

MynnUNetTrainerIsotropicEfficientNetUNet is the local MBConv U-Net. The MONAI backbones
have their topology fixed by MONAI; this one derives it from the `spacing` and `model` (the
EfficientNet B value) in the plans' arch_kwargs, so it is driven with -p like any other
nnU-Net architecture. Write those plans with experiment_planning/plan_efficientnet_unet.py.
The B numbered EfficientNet trainers are the published MONAI EfficientNets, fixed 32x
isotropic, and ignore all of that.

All are plain image -> mask networks and use the standard nnU-Net sliding window
validation. Only the models with native deep supervision heads (DynUNet, SegResNetDS,
MBConvUNet) train with deep supervision; for the others it is switched off automatically, see
small_models.SMALL_MODELS. MynnUNetTrainerResNetUNet starts from the MedicalNet
weights on the HuggingFace hub, the rest train from scratch.
"""

import json
import os
from typing import Union, Tuple, List
from torch import nn
import torch
import numpy as np
from torch import autocast

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.utilities.helpers import dummy_context
from batchgenerators.utilities.file_and_folder_operations import join
from nnunetv2.paths import nnUNet_results
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader

from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import (
    NonDetMultiThreadedAugmenter,
)
from batchgenerators.dataloading.single_threaded_augmenter import (
    SingleThreadedAugmenter,
)
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

from nnunetv2.training.dataloading.data_loader_3d_random_raters import (
    nnUNetDataLoader3D_channel_sampler,
)

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.mbconv_unet import (
    topology_from_spacing,
)
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.small_models import (
    SmallModel,
    is_isotropic_model,
    print_model_size,
    supports_deep_supervision,
)

try:
    from torch._dynamo import OptimizedModule
except ImportError:  # older torch
    OptimizedModule = ()


class MynnUNetTrainerSmallModels(nnUNetTrainer):
    """
    Base trainer for the off-the-shelf models. Do not use directly unless the plans'
    architecture class name points at one of them - use one of the subclasses below,
    which pin the architecture.

    small_model_name:   key in small_models.SMALL_MODELS. If None it is resolved from the
                        plans' architecture class name (default dynunet).
    small_model_kwargs: extra kwargs for the model (init_filters, filters, blocks_down,
                        backbone, pretrained, decoder_channels, ...).
    arch_kwargs_from_plans:
                        extra keys to read from the plans' arch_kwargs (the plans file is
                        selected with -p). They win over small_model_kwargs, so the
                        architecture is editable without touching the code.

    Deep supervision is switched off automatically for the architectures that have no
    deep supervision heads (small_models.supports_deep_supervision).

    build_network_architecture prints a parameter / memory report (small_models.
    print_model_size), including a measured forward+backward VRAM number for the plans'
    patch and batch size. Set `memory_probe = False` on the trainer class to skip that
    measurement (the analytic part is always printed).
    """

    small_model_name = "dynunet"
    small_model_kwargs = {}
    # model kwargs that may be read out of the plans' arch_kwargs, on top of the topology
    # SmallModel already forwards. Empty for the MONAI backbones, whose topology is fixed.
    arch_kwargs_from_plans = ()
    # the FlexibleUNet encoders downsample 32x per axis, they need patch sizes to match. The
    # efficientnet ones pad their way out of a mismatch, the resnet ones crash on it (strict)
    patch_size_divisor = None
    patch_size_divisor_strict = False
    # measure the forward+backward VRAM in the memory report; the patch/batch size it probes
    # with are filled in by __init__ from the plans
    memory_probe = True
    memory_probe_patch_size = None
    memory_probe_batch_size = 1
    # print_model_size runs inside build_network_architecture, which is a classmethod and has
    # no self to log with. The report is stashed here so on_train_start can put it in the
    # training log alongside everything else about the run.
    last_model_report_lines = []

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        unpack_dataset: bool = True,
        model_addname: str = None,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(
            plans, configuration, fold, dataset_json, model_addname, device
        )

        self.my_init_kwargs["unpack_dataset"] = unpack_dataset
        # new self arguments for training
        self.patch_size = (
            None  # --> parse an args where default patch size can be defined
        )
        self.save_checkpoint_list = []  # --> store these checkpoints for analyses
        self.weight_ctline_dice_loss = 0.0  # -->
        self.adjusted_sampling = False
        self.freeze_encoder = (
            False  # only does something for the pretrained models (resnet_unet)
        )

        # these models are (mostly) trained from scratch with AdamW. Do not overrule an
        # initial_lr / weight_decay that the 'optimizer' block of the plans file asked for
        if self.optimizer_settings.get("initial_lr", None) is None:
            self.initial_lr = 1e-3
        if self.optimizer_settings.get("weight_decay", None) is None:
            self.weight_decay = 0.01

        # not all off-the-shelf architectures have deep supervision heads
        if not supports_deep_supervision(self.small_model_name):
            self.enable_deep_supervision = False

        # build_network_architecture is a classmethod and cannot see the plans, so hand it the
        # shape the memory report should probe with (see print_model_size). self.batch_size only
        # exists after initialize(), so the per GPU batch size is derived from the plans here.
        cls = type(self)
        if cls.memory_probe:
            probe_batch_size = self.configuration_manager.batch_size
            if self.is_ddp:
                probe_batch_size = max(
                    1, probe_batch_size // torch.distributed.get_world_size()
                )
            cls.memory_probe_patch_size = [
                int(p) for p in self.configuration_manager.patch_size
            ]
            cls.memory_probe_batch_size = int(probe_batch_size)

        if self.patch_size_divisor is not None:
            patch = [int(p) for p in self.configuration_manager.patch_size]
            if any(p % self.patch_size_divisor for p in patch):
                msg = (
                    f"{self.__class__.__name__}: {self.small_model_name} needs a patch size that "
                    f"is a multiple of {self.patch_size_divisor} per axis, the plans say {patch}. "
                    f"Use a configuration whose patch size fits (or edit it in the plans)."
                )
                if self.patch_size_divisor_strict:
                    raise RuntimeError(msg)
                print(
                    f"[WARNING] {msg} The encoder pads to make it work, but the receptive "
                    f"field/skip shapes are off."
                )

        if model_addname is None:
            self.output_folder_base = (
                join(
                    nnUNet_results,
                    self.plans_manager.dataset_name,
                    self.__class__.__name__
                    + "__"
                    + self.plans_manager.plans_name
                    + "__"
                    + configuration,
                )
                if nnUNet_results is not None
                else None
            )
        else:
            self.output_folder_base = (
                join(
                    nnUNet_results,
                    self.plans_manager.dataset_name,
                    self.__class__.__name__
                    + model_addname
                    + "__"
                    + self.plans_manager.plans_name
                    + "__"
                    + configuration,
                )
                if nnUNet_results is not None
                else None
            )

        self.output_folder = join(self.output_folder_base, f"fold_{fold}")

    @staticmethod
    def _n_isotropic_stages(strides) -> int:
        """
        Number of stages an architecture that always halves every axis can use: the total
        downsampling per axis of the plans, minimum over the axes (all values are powers of
        2, so the patch size stays divisible).
        """
        total = np.prod(np.vstack(strides), axis=0)
        return int(np.log2(max(1, int(min(total))))) + 1

    # classmethod (not staticmethod) so the pinned architecture of the subclass is used,
    # both from initialize() and from the inference code (predict_from_raw_data.py)
    @classmethod
    def build_network_architecture(
        cls,
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = False,
    ) -> nn.Module:

        kwargs = dict(cls.small_model_kwargs)
        # whatever the plans say wins over small_model_kwargs
        plans_kwargs = {
            k: v
            for k, v in (arch_init_kwargs or {}).items()
            if k in cls.arch_kwargs_from_plans and v is not None
        }
        if isinstance(plans_kwargs.get("norm"), list):
            # ["instance", {"affine": true}] -> ('instance', {'affine': True})
            plans_kwargs["norm"] = tuple(plans_kwargs["norm"])
        if plans_kwargs:
            print(
                f"[{cls.__name__}] architecture from the plans: {sorted(plans_kwargs)}"
            )
            kwargs.update(plans_kwargs)
        if is_isotropic_model(cls.small_model_name):
            # these ignore the plans' (anisotropic) strides, so cap the depth at what the
            # patch size allows when every axis is halved per stage
            kwargs.setdefault(
                "n_stages", cls._n_isotropic_stages(arch_init_kwargs["strides"])
            )

        model = SmallModel(
            architecture_class_name,
            arch_init_kwargs,
            arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision and supports_deep_supervision(cls.small_model_name),
            model_name=cls.small_model_name,
            **kwargs,
        )

        # what does it cost? memory_probe_patch_size / _batch_size are set from the plans by
        # __init__, so training gets a measured forward+backward VRAM number and the inference
        # path (classmethod, no instance) only gets the analytic parameter/backprop part
        # tee the report: stdout now (inference has no log file), and keep the lines so
        # on_train_start can write them to the training log
        cls.last_model_report_lines = []

        def _report(line: str = ""):
            cls.last_model_report_lines.append(str(line))
            print(line)

        print_model_size(
            model,
            input_shape=cls.memory_probe_patch_size,
            batch_size=cls.memory_probe_batch_size,
            in_channels=num_input_channels,
            name=f"{cls.__name__} ({cls.small_model_name})",
            print_fn=_report,
        )
        return model

    def _get_deep_supervision_scales(self):
        if not self.enable_deep_supervision:
            return None
        if not is_isotropic_model(self.small_model_name):
            # DynUNet follows the plans, its deep supervision outputs sit at nnU-Net's scales
            return super()._get_deep_supervision_scales()
        # SegResNetDS returns n_stages - 1 outputs, each one 2x coarser on every axis
        n_stages = self._n_isotropic_stages(
            self.configuration_manager.pool_op_kernel_sizes
        )
        return [[0.5**s] * 3 for s in range(n_stages - 1)]

    def on_train_start(self):
        super().on_train_start()
        # the parameter / VRAM report from build_network_architecture. It is written here
        # rather than where it is produced because the log file only exists once training
        # starts, and it belongs next to the plans and configuration nnU-Net already logs.
        for line in type(self).last_model_report_lines:
            self.print_to_log_file(
                line, also_print_to_console=False, add_timestamp=False
            )
        if type(self).last_model_report_lines:
            self.print_to_log_file("")

    def _unwrapped_network(self) -> nn.Module:
        mod = self.network.module if self.is_ddp else self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod
        return mod

    def set_deep_supervision_enabled(self, enabled: bool):
        # a no-op for the architectures without deep supervision heads (SmallModel checks)
        self._unwrapped_network().set_deep_supervision_enabled(enabled)

    def _maybe_freeze_encoder(self):
        # only meaningful for the pretrained models (FlexibleUNet calls its backbone 'encoder')
        if not self.freeze_encoder:
            return
        encoder = getattr(self._unwrapped_network().model, "encoder", None)
        if encoder is None:
            self.print_to_log_file(
                f"--freeze_encoder ignored: {self.small_model_name} has no "
                f"separate encoder module"
            )
            return
        n_frozen = 0
        for p in encoder.parameters():
            p.requires_grad = False
            n_frozen += p.numel()
        self.print_to_log_file(f"froze {n_frozen / 1e6:.2f}M encoder parameters")

    ###THESE are added arguments for this specific class
    def add_args(self, args):
        # arguments were added by hvv@stanford.edu

        # new self arguments for training
        if args.save_multiple_checkpoints:  # pm change this to parse a list itself
            self.save_checkpoint_list = [
                5,
                10,
                50,
                100,
                250,
                500,
            ]  # --> store these checkpoints for analyses
        self.weight_ctline_dice_loss = args.w_cldc
        random_gt_sampling = (
            args.random_gt_sampling if hasattr(args, "random_gt_sampling") else False
        )
        random_img_sampling = (
            args.random_img_sampling if hasattr(args, "random_img_sampling") else False
        )
        random_gt_img_pair = (
            args.random_gt_img_pair if hasattr(args, "random_gt_img_pair") else False
        )
        ix_seg = args.ix_seg if hasattr(args, "ix_seg") else None
        ix_img = args.ix_img if hasattr(args, "ix_img") else None
        possible_channels = (
            args.possible_channels if hasattr(args, "possible_channels") else None
        )

        self.img_gt_sampling_strategy = (
            random_gt_sampling,
            random_img_sampling,
            random_gt_img_pair,
            ix_seg,
            ix_img,
            possible_channels,
        )
        self.adjusted_sampling = (
            any(self.img_gt_sampling_strategy[:3])
            or ix_seg is not None
            or ix_img is not None
        )
        self.num_epochs = int(args.num_epochs)

        # add learning rate
        if hasattr(args, "init_lr"):
            if args.init_lr is not None:
                self.initial_lr = float(args.init_lr)

        # no pretrained weights in these models, only here so the same args can be parsed
        self.freeze_encoder = (
            args.freeze_encoder if hasattr(args, "freeze_encoder") else False
        )

        # only for each n_grad_accum the optimizer is optimized (virtually increasing batch size without VRAM overload)
        self.n_grad_accum = torch.tensor(
            args.n_grad_accum if hasattr(args, "n_grad_accum") else 1
        )

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        # we use the patch size to determine whether we need 2D or 3D dataloaders. We also use it to determine whether
        # we need to use dummy 2D augmentation (in case of 3D training) and what our initial patch size should be
        patch_size = self.configuration_manager.patch_size

        # needed for deep supervision: how much do we need to downscale the segmentation targets for the different
        # outputs?
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # training pipeline
        tr_transforms = self.get_training_transforms(
            patch_size,
            rotation_for_DA,
            deep_supervision_scales,
            mirror_axes,
            do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions
            if self.label_manager.has_regions
            else None,
            ignore_label=self.label_manager.ignore_label,
        )

        # validation pipeline
        val_transforms = self.get_validation_transforms(
            deep_supervision_scales,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions
            if self.label_manager.has_regions
            else None,
            ignore_label=self.label_manager.ignore_label,
        )

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        if not self.adjusted_sampling:
            # original for this dataset
            dl_tr = nnUNetDataLoader(
                dataset_tr,
                self.batch_size,
                initial_patch_size,
                self.configuration_manager.patch_size,
                self.label_manager,
                oversample_foreground_percent=self.oversample_foreground_percent,
                sampling_probabilities=None,
                pad_sides=None,
                transforms=tr_transforms,
                probabilistic_oversampling=self.probabilistic_oversampling,
            )
            dl_val = nnUNetDataLoader(
                dataset_val,
                self.batch_size,
                self.configuration_manager.patch_size,
                self.configuration_manager.patch_size,
                self.label_manager,
                oversample_foreground_percent=self.oversample_foreground_percent,
                sampling_probabilities=None,
                pad_sides=None,
                transforms=val_transforms,
                probabilistic_oversampling=self.probabilistic_oversampling,
            )

        else:
            dl_tr = nnUNetDataLoader3D_channel_sampler(
                dataset_tr,
                self.batch_size,
                initial_patch_size,
                self.configuration_manager.patch_size,
                self.label_manager,
                oversample_foreground_percent=self.oversample_foreground_percent,
                sampling_probabilities=None,
                pad_sides=None,
                transforms=tr_transforms,
                img_gt_sampling_strategy=self.img_gt_sampling_strategy,
                probabilistic_oversampling=self.probabilistic_oversampling,
            )

            dl_val = nnUNetDataLoader3D_channel_sampler(
                dataset_val,
                1,
                self.configuration_manager.patch_size,
                self.configuration_manager.patch_size,
                self.label_manager,
                oversample_foreground_percent=self.oversample_foreground_percent,
                sampling_probabilities=None,
                pad_sides=None,
                transforms=val_transforms,
                img_gt_sampling_strategy=self.img_gt_sampling_strategy,
                multichannel_val_loader=True,  # will load all cases per ID for validation
                probabilistic_oversampling=self.probabilistic_oversampling,
            )

        if self.adjusted_sampling:
            # the channel sampler decides how many image channels reach the network: all of them
            # for --random_gt_sampling (one gt channel is sampled instead), a single sampled one
            # for --random_img_sampling / --random_gt_img_pair. If that disagrees with what the
            # network was built for, say so here instead of failing in the first conv
            expected = getattr(self, "num_input_channels", None)
            if expected is not None and dl_tr.data_shape[1] != expected:
                raise RuntimeError(
                    f"{self.__class__.__name__}: the sampling strategy "
                    f"{self.img_gt_sampling_strategy[:3]} feeds {dl_tr.data_shape[1]} input "
                    f"channel(s) to a network built for {expected} (dataset.json declares "
                    f"{expected}). --random_gt_sampling keeps every image channel, so it needs a "
                    f"dataset whose channel_names match the preprocessed data; use "
                    f"--random_gt_img_pair / --random_img_sampling (optionally with "
                    f"--possible_channels) when the extra channels are alternatives, not inputs."
                )

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr,
                transform=None,
                num_processes=allowed_num_processes,
                num_cached=max(6, allowed_num_processes // 2),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
            mt_gen_val = NonDetMultiThreadedAugmenter(
                data_loader=dl_val,
                transform=None,
                num_processes=max(1, allowed_num_processes // 2),
                num_cached=max(3, allowed_num_processes // 4),
                seeds=None,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )

        # # # let's get this party started
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)

        return mt_gen_train, mt_gen_val

    def train_step(self, batch: dict) -> dict:
        # same as MynnUNetTrainerMerlin: supports gradient accumulation (--n_grad_accum)
        data = batch["data"]
        target = batch["target"]

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        if self.n_accumulated_grads == 0:
            self.optimizer.zero_grad(set_to_none=True)

        with (
            autocast(self.device.type, enabled=True)
            if self.device.type == "cuda"
            else dummy_context()
        ):
            output = self.network(data)
            del data
            cur_loss = self.loss(output, target)
            if self.n_grad_accum > 1:
                l = cur_loss / self.n_grad_accum
            else:
                l = cur_loss

            self.n_accumulated_grads += 1

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            if self.n_accumulated_grads % self.n_grad_accum == 0:
                self.grad_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.grad_scaler.step(self.optimizer)
                self.grad_scaler.update()
                self.n_accumulated_grads = 0
        else:
            l.backward()
            if self.n_accumulated_grads % self.n_grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.optimizer.step()
                self.n_accumulated_grads = 0

        return {"loss": l.detach().cpu().numpy()}


class MynnUNetTrainerDynUNet(MynnUNetTrainerSmallModels):
    """
    MONAI DynUNet, the nnU-Net style dynamic U-Net: it takes the plans' per stage kernel
    sizes and strides and has real (plans aligned) deep supervision. Width is set by
    init_filters: ~16M params for a 6 stage plan, ~5.6M with init_filters=8.
    """

    small_model_name = "dynunet"
    small_model_kwargs = {"init_filters": 16, "max_filters": 320, "res_block": True}

    def _do_i_compile(self):
        # the deep supervision logits are read from DynUNet.heads, a plain list that its skip
        # layers write to during the forward pass; torch.compile cannot be trusted with that
        return False


class MynnUNetTrainerLiteENSAM(MynnUNetTrainerSmallModels):
    """
    MONAI SegResNetDS at the Lite ENSAM width (arXiv:2511.01600), promptless.
    Like every SegResNetDS it halves every axis per stage, so the number of stages is capped
    at the isotropic halvings the patch size allows and the deep supervision scales are made
    isotropic to match the network outputs.

    SegResNetDS doubles its width every stage with no cap, so the parameter count depends on
    the depth the plans imply: init_filters=8 is ~1.3M at 4 stages, ~5M at 5 (what
    LiteENSAMPlans asks for, the paper's number is the 4 stage one) and ~20M at 6.
    """

    small_model_name = "lite_ensam"
    small_model_kwargs = {"init_filters": 8}


class MynnUNetTrainerSegResNet(MynnUNetTrainerSmallModels):
    """MONAI SegResNetDS at 2x the Lite ENSAM width (init_filters=16: ~5M at 4 stages, ~20M
    at 5, which is what SegResNetPlans asks for), isotropic like MynnUNetTrainerLiteENSAM."""

    small_model_name = "segresnet"
    small_model_kwargs = {"init_filters": 16}


class MynnUNetTrainerAttentionUNet(MynnUNetTrainerSmallModels):
    """
    MONAI AttentionUnet: U-Net with additive attention gates on the skips. ~9M params for a
    6 stage config. No deep supervision heads, so deep supervision is off.
    """

    small_model_name = "attention_unet"
    small_model_kwargs = {"init_filters": 20, "max_filters": 160}


class MynnUNetTrainerEfficientNetUNetB0(MynnUNetTrainerSmallModels):
    """
    MONAI FlexibleUNet with a 3D efficientnet-b0 encoder (inverted residual + squeeze
    excite, the MobileNet family) and a lightweight decoder, ~6.7M params. From scratch:
    the ImageNet efficientnet weights MONAI ships are 2D only. No deep supervision.

    Fixed 32x isotropic downsampling: this is a real EfficientNet, so it cannot follow the
    plans' strides (see MynnUNetTrainerIsotropicEfficientNetUNet for the plans driven
    variant). The
    B1/B2/B3 subclasses below scale the encoder up; see their docstrings.
    """

    small_model_name = "efficientnet_unet"
    small_model_kwargs = {
        "backbone": "efficientnet-b0",
        "decoder_channels": (64, 32, 16, 8, 8),
    }
    patch_size_divisor = 32


# EfficientNet's compound scaling (Tan & Le, ICML 2019): B1..B7 are the same topology as B0
# with depth, width and input resolution all multiplied by a^phi / b^phi / c^phi. Only the
# depth and width part applies here - the resolution part of the recipe is the encoder's
# ImageNet input size, which a 3D patch based segmentation trainer does not use, and every
# variant still downsamples 32x in 5 stages (so patch_size_divisor stays 32).
# The decoder is deliberately left at the B0 width so these are a pure encoder capacity
# sweep; from B4 up the (64, 32, 16, 8, 8) decoder is too thin to be the sensible default.
class MynnUNetTrainerEfficientNetUNetB1(MynnUNetTrainerEfficientNetUNetB0):
    """efficientnet-b1 encoder (width x1.0, depth x1.1), ~9.5M params."""

    small_model_kwargs = {
        "backbone": "efficientnet-b1",
        "decoder_channels": (64, 32, 16, 8, 8),
    }


class MynnUNetTrainerEfficientNetUNetB2(MynnUNetTrainerEfficientNetUNetB0):
    """efficientnet-b2 encoder (width x1.1, depth x1.2), ~10.9M params."""

    small_model_kwargs = {
        "backbone": "efficientnet-b2",
        "decoder_channels": (64, 32, 16, 8, 8),
    }


class MynnUNetTrainerEfficientNetUNetB3(MynnUNetTrainerEfficientNetUNetB0):
    """efficientnet-b3 encoder (width x1.2, depth x1.4), ~14.5M params."""

    small_model_kwargs = {
        "backbone": "efficientnet-b3",
        "decoder_channels": (64, 32, 16, 8, 8),
    }


class MynnUNetTrainerIsotropicEfficientNetUNet(MynnUNetTrainerSmallModels):
    """
    EfficientNet style MBConv U-Net (models/mbconv_unet.py) built from three numbers in the
    plans: the configuration's `patch_size`, and `spacing` + `model` in its arch_kwargs.

        my_run_training.py DATASET 3d_fullres 0 -tr MynnUNetTrainerIsotropicEfficientNetUNet
                           -p IsotropicEfficientNetUNetB0Plans

    Nothing about the topology is spelled out in the plans. EfficientNet's downsamplings
    (`n_downsamplings`, 5 = 32x on the finest axis) are spread over the voxel grid here, by
    mbconv_unet.topology_from_spacing: an axis is only pooled once its spacing is within a
    factor 2 of the finest, and its kernel stays 1 until then, so strides and kernels come
    out anisotropic in voxels and the receptive field is isotropic in mm - the "Isotropic"
    in the name. `model` (b0..b8) then scales width, depth and the 3/5 kernel table.

    Because the strides are derived rather than read, _get_deep_supervision_scales is
    overridden to use them: nnU-Net's default reads ConfigurationManager.
    pool_op_kernel_sizes, which no longer exists in these plans. The derivation is a pure
    function of arch_kwargs, so inference rebuilds the identical network from the same file.

    Watch the VRAM: the 6x inverted bottleneck puts 95-98% of the footprint in activations.
    On 2 x 1 x (32, 128, 128) b0 needs 3.3 GB and b6 12.7 GB; at (32, 256, 256) b0 already
    needs ~14.3 GB at batch 2. Taper `expand_ratios` or drop the batch size.
    """

    small_model_name = "mbconv_unet"
    # fallback when the plans say nothing; the plans win
    small_model_kwargs = {"model": "b0", "efficientnet_kernels": True}
    # what may be set in the plans' arch_kwargs. `spacing` and `model` are the point of this
    # trainer; the rest are optional MBConv overrides. The topology is never listed here -
    # it is derived, so it cannot drift from the spacing it was derived for.
    arch_kwargs_from_plans = (
        "spacing",
        "n_downsamplings",
        "model",
        "width_mult",
        "depth_mult",
        "stage_channels",
        "stage_repeats",
        "expand_ratios",
        "stem_channels",
        "se_ratio",
        "drop_connect_rate",
        "decoder_channels",
        "decoder_block",
        "norm",
        "memory_efficient_swish",
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._assert_patch_size_matches_strides()

    def _derived_strides(self) -> List[List[int]]:
        """The stride schedule the network will be built with, from the plans' spacing."""
        arch = self.configuration_manager.network_arch_init_kwargs
        spacing = arch.get("spacing", self.configuration_manager.spacing)
        strides, _ = topology_from_spacing(spacing, arch.get("n_downsamplings", 5))
        return strides

    def _get_deep_supervision_scales(self):
        # the plans carry no strides, so the scales come from the derived schedule instead of
        # ConfigurationManager.pool_op_kernel_sizes. Same convention: finest first,
        # n_stages - 1 entries, one per decoder output.
        if not self.enable_deep_supervision:
            return None
        strides = np.vstack(self._derived_strides())
        return [list(i) for i in 1 / np.cumprod(strides, axis=0)][:-1]

    def _assert_patch_size_matches_strides(self):
        """
        The network downsamples by the cumulative product of the derived strides and its
        transposed convs invert exactly that, so the patch size has to be divisible by it;
        instance norm additionally needs more than one voxel per axis at the bottleneck.
        EfficientNet's depth is fixed, so unlike nnU-Net the patch has to fit the network -
        plan_efficientnet_unet.py rounds it for you, this catches a hand edited plans file.
        """
        strides = self._derived_strides()
        total = np.prod(np.vstack(strides), axis=0).astype(int)
        patch = np.array([int(p) for p in self.configuration_manager.patch_size])
        bad = np.nonzero(patch % total)[0]
        if len(bad):
            raise RuntimeError(
                f"{self.__class__.__name__}: the patch size {patch.tolist()} is not divisible "
                f"by the total downsampling {total.tolist()} of the schedule "
                f"{[list(s) for s in strides]} derived from the plans' spacing, on axis/axes "
                f"{bad.tolist()}. Nearest usable: "
                f"{[int(max(2 * t, t * max(1, round(p / t)))) for p, t in zip(patch, total)]}."
            )
        thin = np.nonzero(patch // np.maximum(total, 1) < 2)[0]
        if len(thin):
            raise RuntimeError(
                f"{self.__class__.__name__}: the patch size {patch.tolist()} leaves "
                f"{(patch // np.maximum(total, 1)).tolist()} voxel(s) at the bottleneck; "
                f"axis/axes {thin.tolist()} collapse below 2, which instance norm cannot "
                f"normalise. Use a larger patch size or lower n_downsamplings."
            )


class MynnUNetTrainerResNetUNet(MynnUNetTrainerSmallModels):
    """
    MONAI FlexibleUNet with a 3D ResNet encoder, initialised from the MedicalNet weights on
    the HuggingFace hub (https://huggingface.co/TencentMedicalNet, needs huggingface_hub and
    a single input channel; batch norm is used so the pretrained stats stay valid).
    ~15M params for resnet10. No deep supervision.
    """

    small_model_name = "resnet_unet"
    small_model_kwargs = {
        "backbone": "resnet10",
        "pretrained": True,
        "decoder_channels": (64, 32, 16, 8, 8),
    }
    # the resnet encoder's skip shapes do not survive a patch size that is not a multiple of 32
    patch_size_divisor = 32
    patch_size_divisor_strict = True

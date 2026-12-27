"""
nnFoundation (https://github.com/MIC-DKFZ/nnssl) finetuned for artery/vein segmentation.

MIC-DKFZ's two 3D radiology foundation models, pretrained with nnssl and released for
finetuning with nnU-Net. Both checkpoints are public (CC-BY-SA-4.0) and download themselves
on the first run, no token and no licence click:

    MynnUNetTrainerNNFoundationViT   Primus, 674M, pretrained at 192^3  -> nnUNetnnFoundationViTPlans
    MynnUNetTrainerNNFoundationCNN   ResEnc, 102M                       -> nnUNetnnFoundationCNNPlans

These differ from the other foundation models here in an important way: the released weights
*are* an nnU-Net network, so the architecture comes from the plans and the checkpoint is
loaded into it, rather than an encoder being bolted to a randomly initialised decoder. The
plans therefore have to describe the pretrained architecture - use the plans named above, not
nnUNetPlans, or nearly every tensor is skipped as a shape mismatch.

Deep supervision stays on: this is a normal nnU-Net decoder at the plans' own scales.

    nnUNetv2_train 519 3d_fullres 0 -tr MynnUNetTrainerNNFoundationCNN -p nnUNetnnFoundationCNNPlans
    nnUNetv2_train 519 3d_fullres 0 -tr MynnUNetTrainerNNFoundationViT -p nnUNetnnFoundationViTPlans
"""

from typing import List, Tuple, Union

from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.MynnUNetTrainerPretrainedFM import (
    MynnUNetTrainerPretrainedFM,
)
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.nnfoundation_net import (
    build_nnfoundation_network,
    build_nnfoundation_vit,
)


class MynnUNetTrainerNNFoundation(MynnUNetTrainerPretrainedFM):
    """Shared behaviour; the subclasses only pick which checkpoint to pull."""

    # the plans' architecture is a real nnU-Net decoder, so nnU-Net's deep supervision scales
    # do apply here - unlike PASTA/Pillar-0/NeuroVFM
    supports_deep_supervision = True
    variant = None

    def build_network_architecture(
        self,
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        if self.variant is None:
            raise NotImplementedError(
                "use MynnUNetTrainerNNFoundationViT or MynnUNetTrainerNNFoundationCNN"
            )
        return build_nnfoundation_network(
            architecture_class_name,
            arch_init_kwargs,
            arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            enable_deep_supervision,
            variant=self.variant,
            weights_path=self.fm_weights,
        )


class MynnUNetTrainerNNFoundationViT(MynnUNetTrainerNNFoundation):
    """
    Primus ViT, 553M for segmentation, pretrained at 192^3.

    Primus is built directly (as primus_trainers.py does) instead of from the plans'
    architecture block: it takes embed_dim/patch_embed_size/eva_depth, not the conv U-Net's
    strides/features_per_stage, so the plans only supply patch size, batch size, spacing and
    normalization. Training below 192^3 is fine - the loader interpolates eva.pos_embed onto
    the smaller token grid - and 128^3 costs 17.5 GiB against 41.8 GiB at 192^3.

    Deep supervision is off: Primus has a single output, like the other ViT wrappers here.
    """

    variant = "vit"
    supports_deep_supervision = False

    def build_network_architecture(
        self,
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        return build_nnfoundation_vit(
            num_input_channels,
            num_output_channels,
            patch_size=self.configuration_manager.patch_size,
            weights_path=self.fm_weights,
        )


class MynnUNetTrainerNNFoundationCNN(MynnUNetTrainerNNFoundation):
    """ResEnc UNet, 102M - the cheaper of the two and the closer match to nnU-Net's own plans."""

    variant = "cnn"


class MynnUNetTrainerNNFoundationCNNScratch(MynnUNetTrainerNNFoundationCNN):
    """Same architecture, random init: the control that says what the weights are worth."""

    def build_network_architecture(self, *args, **kwargs) -> nn.Module:
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

        return get_network_from_plans(
            *args[:5],
            allow_init=True,
            deep_supervision=kwargs.get("enable_deep_supervision", True),
        )

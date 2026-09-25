"""
BrainFM (https://github.com/jhuldr/BrainFM) finetuned for artery/vein segmentation.

Needs the BrainFM checkout importable ($BRAINFM_REPO or PYTHONPATH) and its
ckp/brainfm_pretrained.pth (OneDrive). Pretrained on brain MRI at 1 mm, so CTA is a domain
shift - see models/brainfm_unet.py.

    BRAINFM_REPO=~/repos/BrainFM nnUNetv2_train 521 3d_fullres 0 -tr MynnUNetTrainerBrainFM
"""

from typing import List, Tuple, Union

from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.MynnUNetTrainerPretrainedFM import (
    MynnUNetTrainerPretrainedFM,
)
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.brainfm_unet import (
    BrainFMUnet,
)


class MynnUNetTrainerBrainFM(MynnUNetTrainerPretrainedFM):
    # the decoder is new, so deep supervision at nnU-Net's scales would only supervise random
    # weights at resolutions the encoder never sees; kept off like MynnUNetTrainerCTFM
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
        return BrainFMUnet(
            num_input_channels,
            num_output_channels,
            patch_size=self.configuration_manager.patch_size,
            enable_deep_supervision=enable_deep_supervision,
            weights_path=self.fm_weights,
        )

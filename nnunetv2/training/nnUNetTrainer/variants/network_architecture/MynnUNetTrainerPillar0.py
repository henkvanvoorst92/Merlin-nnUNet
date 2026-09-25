"""
Pillar-0 (https://yalalab.github.io/pillar-0/) finetuned for artery/vein segmentation.

The Atlas vision encoder of a gated HF checkpoint (default YalaLab/Pillar0-HeadCT) plus a new
UNet decoder - accept the license and log in to HF first, see models/pillar0_unet.py. Pick
another checkpoint of the collection with --fm_weights <repo_id> or $PILLAR0_REPO_ID; for
neck/chest CTA the chest or abdomen variant is closer than HeadCT.

    nnUNetv2_train 519 3d_fullres 0 -tr MynnUNetTrainerPillar0 --freeze_encoder True
"""

from typing import List, Tuple, Union

from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.MynnUNetTrainerPretrainedFM import (
    MynnUNetTrainerPretrainedFM,
)
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.pillar0_unet import (
    Pillar0Unet,
)


class MynnUNetTrainerPillar0(MynnUNetTrainerPretrainedFM):
    # contrastively pretrained encoder, brand new decoder: freezing the encoder for the first
    # runs (--freeze_encoder True) is usually the sane starting point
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
        return Pillar0Unet(
            num_input_channels,
            num_output_channels,
            patch_size=self.configuration_manager.patch_size,
            enable_deep_supervision=enable_deep_supervision,
            repo_id=self.fm_weights,
        )

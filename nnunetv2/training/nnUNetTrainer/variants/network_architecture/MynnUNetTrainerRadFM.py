"""
RadFM (https://github.com/chaoyi-wu/RadFM) finetuned for artery/vein segmentation.

The 3D ViT vision tower of RadFM, pretrained on MedMD/RadMD (16M 2D+3D scans) for visually
conditioned report generation; the language model is dropped. Needs the RadFM checkout on
PYTHONPATH (it is not pip installable) and pulls its weights from the split archive on
chaoyi-wu/RadFM, see models/radfm_unet.py.

Generative pretraining and no pretrained decoder, so the decoder here is random:
--freeze_encoder True is the sane first run. The hub repo declares no licence - check that
before publishing anything based on it.

    RADFM_REPO=~/repos/RadFM nnUNetv2_train 519 3d_fullres 0 -tr MynnUNetTrainerRadFM \\
        -p nnUNetRadFMPlans --freeze_encoder True
"""

from typing import List, Tuple, Union

from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.MynnUNetTrainerPretrainedFM import (
    MynnUNetTrainerPretrainedFM,
)
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.radfm_unet import (
    RadFMUnet,
)


class MynnUNetTrainerRadFM(MynnUNetTrainerPretrainedFM):
    # plain ViT, one spatial scale, brand new decoder - same as NeuroVFM/Pillar-0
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
        return RadFMUnet(
            num_input_channels,
            num_output_channels,
            patch_size=self.configuration_manager.patch_size,
            enable_deep_supervision=enable_deep_supervision,
            weights_path=self.fm_weights,
        )

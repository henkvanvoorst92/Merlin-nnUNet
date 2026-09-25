"""
PASTA (https://github.com/LWHYC/PASTA) finetuned for artery/vein segmentation.

Architecture and weights are nnU-Net v1's Generic_UNet + PASTA_final.pth (Google Drive, see
models/pasta_unet.py). Pretrained on 1x1x1 mm RAS CT, single channel.

    nnUNetv2_train 519 3d_fullres 0 -tr MynnUNetTrainerPASTA --init_lr 1e-4
"""

from typing import List, Tuple, Union

import numpy as np
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.MynnUNetTrainerPretrainedFM import (
    MynnUNetTrainerPretrainedFM,
)
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.pasta_unet import (
    PastaUnet,
)


class MynnUNetTrainerPASTA(MynnUNetTrainerPretrainedFM):
    # Generic_UNet has pretrained deep supervision heads at strides 1, 2, 4, 8, 16, so deep
    # supervision is usable - but only if the plans downsample the targets the same way
    supports_deep_supervision = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pools = np.array(self.configuration_manager.pool_op_kernel_sizes)
        self.enable_deep_supervision = len(pools) == 5 and (pools == 2).all()
        if not self.enable_deep_supervision:
            print(
                f"deep supervision off: PASTA outputs 5 isotropically halved maps, the plans "
                f"ask for {len(pools)} stage(s) with strides {pools.tolist()}"
            )

    def build_network_architecture(
        self,
        architecture_class_name: str,
        arch_init_kwargs: dict,
        arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        return PastaUnet(
            num_input_channels,
            num_output_channels,
            enable_deep_supervision=enable_deep_supervision,
            weights_path=self.fm_weights,
        )


class MynnUNetTrainerPASTAScratch(MynnUNetTrainerPASTA):
    """Same architecture, random init - the baseline that says what the weights are worth."""

    def build_network_architecture(self, *args, **kwargs) -> nn.Module:
        num_input_channels, num_output_channels = args[3], args[4]
        return PastaUnet(
            num_input_channels,
            num_output_channels,
            enable_deep_supervision=args[5] if len(args) > 5 else True,
            load_pretrained=False,
        )

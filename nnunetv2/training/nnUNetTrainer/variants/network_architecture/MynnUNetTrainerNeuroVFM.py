"""
NeuroVFM (https://github.com/MLNeurosurg/neurovfm) finetuned for artery/vein segmentation.

3D ViT pretrained with Vol-JEPA on 5.24M clinical MRI/CT neuroimaging volumes (Nat Med 2026,
s41591-026-04497-1). The weights are gated on the hub (mlinslab/neurovfm-encoder, CC-BY-NC-SA
4.0): request access with an institutional email and `huggingface-cli login` once, after which
they are fetched and cached automatically - see models/neurovfm_unet.py.

Head CT/MRI pretraining, so head CTA is in domain and neck/chest CTA is a stretch. The encoder
brings no decoder, so the decoder is random: --freeze_encoder True is the sane first run.

    nnUNetv2_train 519 3d_fullres 0 -tr MynnUNetTrainerNeuroVFM --freeze_encoder True
"""

from typing import List, Tuple, Union

from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.MynnUNetTrainerPretrainedFM import (
    MynnUNetTrainerPretrainedFM,
)
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.neurovfm_unet import (
    NeuroVFMUnet,
)


class MynnUNetTrainerNeuroVFM(MynnUNetTrainerPretrainedFM):
    # a plain ViT has one spatial scale and the decoder is new, so nnU-Net's deep supervision
    # scales do not correspond to anything the encoder produces - off, like Pillar-0/BrainFM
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
        return NeuroVFMUnet(
            num_input_channels,
            num_output_channels,
            patch_size=self.configuration_manager.patch_size,
            enable_deep_supervision=enable_deep_supervision,
            repo_id=self.fm_weights,
        )

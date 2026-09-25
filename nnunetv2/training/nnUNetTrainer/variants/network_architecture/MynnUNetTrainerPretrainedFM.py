"""
Shared finetuning behaviour for pretrained 3D foundation models (PASTA, BrainFM, Pillar-0).

MynnUNetTrainerMerlin and MynnUNetTrainerCTFM each carry their own copy of add_args,
get_dataloaders, the gradient-accumulating train_step and configure_optimizers. Rather than
triplicating ~250 lines three more times, the parts that are genuinely shared live here and
the three model trainers only say how to build their network.

What is inherited from MynnUNetTrainer: add_args (including --init_lr), the channel-sampling
dataloaders (--random_gt_sampling and friends), the plans-driven 'optimizer' block and the
plans-driven 'class_weights'.

What this class adds:
- finetuning defaults: AdamW, initial_lr 1e-4, weight_decay 0.01 (all overridable from the
  plans 'optimizer' block or --init_lr)
- --freeze_encoder support via _maybe_freeze_encoder
- the gradient-accumulating train_step of the Merlin/CTFM trainers (--n_grad_accum)
- deep supervision off by default, like MynnUNetTrainerCTFM: these networks do not produce
  outputs at the scales the plans' pool_op_kernel_sizes imply, and nnU-Net would compare
  mismatched shapes in the loss
- one place to say where the pretrained weights are (--fm_weights, else a per-model env var)
"""

import torch
from torch import autocast, nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.MynnUNetTrainer import (
    MynnUNetTrainer,
)
from nnunetv2.utilities.helpers import dummy_context


class MynnUNetTrainerPretrainedFM(MynnUNetTrainer):
    # finetuning defaults, only applied when the plans 'optimizer' block does not say otherwise
    default_initial_lr = 1e-4
    default_weight_decay = 0.01
    # these networks bring their own decoder, so nnU-Net's deep supervision scales do not apply
    supports_deep_supervision = False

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
            plans,
            configuration,
            fold,
            dataset_json,
            unpack_dataset=unpack_dataset,
            model_addname=model_addname,
            device=device,
        )
        self.my_init_kwargs["unpack_dataset"] = unpack_dataset

        # do not overrule what the plans 'optimizer' block asked for (see nnUNetTrainer)
        if self.optimizer_settings.get("initial_lr", None) is None:
            self.initial_lr = self.default_initial_lr
        if self.optimizer_settings.get("weight_decay", None) is None:
            self.weight_decay = self.default_weight_decay

        self.enable_deep_supervision = self.supports_deep_supervision
        self.freeze_encoder = False
        # where the pretrained weights are; None means "ask the model wrapper to find them"
        self.fm_weights = None

    ###THESE are added arguments for this specific class
    def add_args(self, args):
        super().add_args(args)

        # for pretrained option to freeze encoder weights (Merlin)
        self.freeze_encoder = (
            args.freeze_encoder if hasattr(args, "freeze_encoder") else False
        )
        # only for each n_grad_accum the optimizer is optimized (virtually increasing batch
        # size without VRAM overload)
        self.n_grad_accum = torch.tensor(
            args.n_grad_accum if hasattr(args, "n_grad_accum") else 1
        )
        # the checkpoints of these models are not nnU-Net checkpoints, so they cannot go
        # through nnU-Net's --pretrained_weights. --fm_weights is optional: every wrapper also
        # looks at its own env var (PASTA_WEIGHTS, BRAINFM_WEIGHTS, PILLAR0_REPO_ID)
        self.fm_weights = args.fm_weights if hasattr(args, "fm_weights") else None

    def set_deep_supervision_enabled(self, enabled: bool):
        """
        The wrappers expose set_deep_supervision; nnU-Net's own implementation reaches into
        network.decoder.deep_supervision, which does not exist for all of them.
        """
        if not self.supports_deep_supervision:
            return
        network = self.network.module if self.is_ddp else self.network
        network = getattr(network, "_orig_mod", network)  # torch.compile
        if hasattr(network, "set_deep_supervision"):
            network.set_deep_supervision(enabled)
        elif hasattr(network, "decoder"):
            network.decoder.deep_supervision = enabled

    def _maybe_freeze_encoder(self):
        """
        --freeze_encoder: train the decoder only. Called by configure_optimizers before the
        optimizer is built, so the frozen parameters never enter it.
        """
        if not getattr(self, "freeze_encoder", False):
            return
        network = self.network.module if self.is_ddp else self.network
        network = getattr(network, "_orig_mod", network)
        encoder = None
        for name in ("encoder", "conv_blocks_context"):
            candidate = getattr(network, name, None)
            if candidate is None and hasattr(network, "model"):
                candidate = getattr(network.model, name, None)
            if isinstance(candidate, nn.Module):
                encoder = candidate
                break
        if encoder is None:
            self.print_to_log_file(
                f"--freeze_encoder ignored: no encoder found on {type(network).__name__}"
            )
            return
        frozen = 0
        for param in encoder.parameters():
            param.requires_grad = False
            frozen += param.numel()
        self.print_to_log_file(
            f"--freeze_encoder: froze {frozen / 1e6:.1f}M encoder parameters, training the "
            f"decoder only"
        )

    def train_step(self, batch: dict) -> dict:
        """
        Same as nnUNetTrainer.train_step, plus the gradient accumulation of the Merlin/CTFM
        trainers: the optimizer steps once every n_grad_accum batches, which buys a larger
        effective batch size for these memory-hungry encoders.
        """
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
            l = cur_loss / self.n_grad_accum if self.n_grad_accum > 1 else cur_loss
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

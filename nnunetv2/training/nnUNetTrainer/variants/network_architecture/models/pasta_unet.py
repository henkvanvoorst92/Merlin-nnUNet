#    Copyright 2020 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
"""
The network PASTA was pretrained with, vendored verbatim (apart from this header and the
PastaUnet wrapper at the bottom) from

    https://github.com/LWHYC/PASTA -> segmentation/nnunetv2/training/nnUNetTrainer/PASTATrainer.py

which is itself nnU-Net v1's Generic_UNet. It is kept here rather than rebuilt with
dynamic_network_architectures because the released checkpoint (PASTA_final.pth) is a plain
state_dict of *these* modules: the parameter names and shapes have to line up exactly, so a
lookalike architecture would silently load nothing.

PASTA in one line: base_num_features 64, 5 poolings, 3x3x3 convs, InstanceNorm + LeakyReLU,
strided-conv pooling and transposed-conv upsampling, deep supervision, 1 input channel,
trained on 1x1x1 mm RAS CT.
"""

from copy import deepcopy
from torch import nn
import torch
import numpy as np
import torch.nn.functional as F



class InitWeights_He(object):
    def __init__(self, neg_slope=1e-2):
        self.neg_slope = neg_slope

    def __call__(self, module):
        if isinstance(module, nn.Conv3d) or isinstance(module, nn.Conv2d) or isinstance(module, nn.ConvTranspose2d) or isinstance(module, nn.ConvTranspose3d):
            module.weight = nn.init.kaiming_normal_(module.weight, a=self.neg_slope)
            if module.bias is not None:
                module.bias = nn.init.constant_(module.bias, 0)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.deep_supervision = True


class ConvDropoutNormNonlin(nn.Module):
    """
    fixes a bug in ConvDropoutNormNonlin where lrelu was used regardless of nonlin. Bad.
    """

    def __init__(self, input_channels, output_channels,
                 conv_op=nn.Conv2d, conv_kwargs=None,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None):
        super(ConvDropoutNormNonlin, self).__init__()
        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}
        if conv_kwargs is None:
            conv_kwargs = {'kernel_size': 3, 'stride': 1, 'padding': 1, 'dilation': 1, 'bias': True}

        self.nonlin_kwargs = nonlin_kwargs
        self.nonlin = nonlin
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.conv_kwargs = conv_kwargs
        self.conv_op = conv_op
        self.norm_op = norm_op

        self.conv = self.conv_op(input_channels, output_channels, **self.conv_kwargs)
        if self.dropout_op is not None and self.dropout_op_kwargs['p'] is not None and self.dropout_op_kwargs[
            'p'] > 0:
            self.dropout = self.dropout_op(**self.dropout_op_kwargs)
        else:
            self.dropout = None
        self.instnorm = self.norm_op(output_channels, **self.norm_op_kwargs)
        self.lrelu = self.nonlin(**self.nonlin_kwargs)

    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.lrelu(self.instnorm(x))


class ConvDropoutNonlinNorm(ConvDropoutNormNonlin):
    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.instnorm(self.lrelu(x))


class StackedConvLayers(nn.Module):
    def __init__(self, input_feature_channels, output_feature_channels, num_convs,
                 conv_op=nn.Conv2d, conv_kwargs=None,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None, first_stride=None, basic_block=ConvDropoutNormNonlin):
        '''
        stacks ConvDropoutNormLReLU layers. initial_stride will only be applied to first layer in the stack. The other parameters affect all layers
        :param input_feature_channels:
        :param output_feature_channels:
        :param num_convs:
        :param dilation:
        :param kernel_size:
        :param padding:
        :param dropout:
        :param initial_stride:
        :param conv_op:
        :param norm_op:
        :param dropout_op:
        :param inplace:
        :param neg_slope:
        :param norm_affine:
        :param conv_bias:
        '''
        self.input_channels = input_feature_channels
        self.output_channels = output_feature_channels

        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}
        if conv_kwargs is None:
            conv_kwargs = {'kernel_size': 3, 'stride': 1, 'padding': 1, 'dilation': 1, 'bias': True}

        self.nonlin_kwargs = nonlin_kwargs
        self.nonlin = nonlin
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.conv_kwargs = conv_kwargs
        self.conv_op = conv_op
        self.norm_op = norm_op

        if first_stride is not None:
            self.conv_kwargs_first_conv = deepcopy(conv_kwargs)
            self.conv_kwargs_first_conv['stride'] = first_stride
        else:
            self.conv_kwargs_first_conv = conv_kwargs

        super(StackedConvLayers, self).__init__()
        self.blocks = nn.Sequential(
            *([basic_block(input_feature_channels, output_feature_channels, self.conv_op,
                           self.conv_kwargs_first_conv,
                           self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                           self.nonlin, self.nonlin_kwargs)] +
              [basic_block(output_feature_channels, output_feature_channels, self.conv_op,
                           self.conv_kwargs,
                           self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                           self.nonlin, self.nonlin_kwargs) for _ in range(num_convs - 1)]))

    def forward(self, x):
        return self.blocks(x)


def print_module_training_status(module):
    if isinstance(module, nn.Conv2d) or isinstance(module, nn.Conv3d) or isinstance(module, nn.Dropout3d) or \
            isinstance(module, nn.Dropout2d) or isinstance(module, nn.Dropout) or isinstance(module, nn.InstanceNorm3d) \
            or isinstance(module, nn.InstanceNorm2d) or isinstance(module, nn.InstanceNorm1d) \
            or isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm3d) or isinstance(module,
                                                                                                      nn.BatchNorm1d):
        print(str(module), module.training)


class Upsample(nn.Module):
    def __init__(self, size=None, scale_factor=None, mode='nearest', align_corners=False):
        super(Upsample, self).__init__()
        self.align_corners = align_corners
        self.mode = mode
        self.scale_factor = scale_factor
        self.size = size

    def forward(self, x):
        return nn.functional.interpolate(x, size=self.size, scale_factor=self.scale_factor, mode=self.mode,
                                         align_corners=self.align_corners)


class Generic_UNet(nn.Module):
    def __init__(self, input_channels, num_classes, enable_deep_supervision=True):
        """
        basically more flexible than v1, architecture is the same

        Does this look complicated? Nah bro. Functionality > usability

        This does everything you need, including world peace.

        Questions? -> f.isensee@dkfz.de
        """
        super(Generic_UNet, self).__init__()
        base_num_features = 64
        num_pool = 5
        num_conv_per_stage=2
        feat_map_mul_on_downscale=2
        conv_op=nn.Conv3d
        norm_op=nn.InstanceNorm3d
        norm_op_kwargs={'eps': 1e-5, 'affine': True}
        dropout_op=nn.Dropout3d
        dropout_op_kwargs={'p': 0, 'inplace': True}
        nonlin = nn.LeakyReLU
        nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        dropout_in_localization=False
        self.convolutional_upsampling = True
        self.convolutional_pooling = True
        self.upscale_logits = False
        weightInitializer=InitWeights_He(1e-2)
        pool_op_kernel_sizes=None
        conv_kernel_sizes=None
        seg_output_use_bias=False
        max_num_features=1024
        basic_block=ConvDropoutNormNonlin
        
        self.conv_kwargs = {'stride': 1, 'dilation': 1, 'bias': True}

        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.weightInitializer = weightInitializer
        self.conv_op = conv_op
        self.norm_op = norm_op
        self.dropout_op = dropout_op
        self.num_classes = num_classes
        self._enable_deep_supervision = enable_deep_supervision
        self.do_ds = enable_deep_supervision
        
        self.decoder = Decoder()
        self.decoder.deep_supervision = enable_deep_supervision
        
        self.input_channels = input_channels

        if conv_op == nn.Conv2d:
            upsample_mode = 'bilinear'
            pool_op = nn.MaxPool2d
            transpconv = nn.ConvTranspose2d
            if pool_op_kernel_sizes is None:
                pool_op_kernel_sizes = [(2, 2)] * num_pool
            if conv_kernel_sizes is None:
                conv_kernel_sizes = [(3, 3)] * (num_pool + 1)
        elif conv_op == nn.Conv3d:
            upsample_mode = 'trilinear'
            pool_op = nn.MaxPool3d
            transpconv = nn.ConvTranspose3d
            if pool_op_kernel_sizes is None:
                pool_op_kernel_sizes = [(2, 2, 2)] * num_pool
            if conv_kernel_sizes is None:
                conv_kernel_sizes = [(3, 3, 3)] * (num_pool + 1)
        else:
            raise ValueError("unknown convolution dimensionality, conv op: %s" % str(conv_op))

        self.input_shape_must_be_divisible_by = np.prod(pool_op_kernel_sizes, 0, dtype=np.int64)
        self.pool_op_kernel_sizes = pool_op_kernel_sizes
        self.conv_kernel_sizes = conv_kernel_sizes

        self.conv_pad_sizes = []
        for krnl in self.conv_kernel_sizes:
            self.conv_pad_sizes.append([1 if i == 3 else 0 for i in krnl])

        if max_num_features is None:
            if self.conv_op == nn.Conv3d:
                self.max_num_features = self.MAX_NUM_FILTERS_3D
            else:
                self.max_num_features = self.MAX_FILTERS_2D
        else:
            self.max_num_features = max_num_features

        self.conv_blocks_context = []
        self.conv_blocks_localization = []
        self.td = []
        self.tu = []
        self.seg_outputs = []

        output_features = base_num_features
        input_features = input_channels

        for d in range(num_pool):
            # determine the first stride
            if d != 0 and self.convolutional_pooling:
                first_stride = pool_op_kernel_sizes[d - 1]
            else:
                first_stride = None

            self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[d]
            self.conv_kwargs['padding'] = self.conv_pad_sizes[d]
            # add convolutions
            self.conv_blocks_context.append(StackedConvLayers(input_features, output_features, num_conv_per_stage,
                                                              self.conv_op, self.conv_kwargs, self.norm_op,
                                                              self.norm_op_kwargs, self.dropout_op,
                                                              self.dropout_op_kwargs, self.nonlin, self.nonlin_kwargs,
                                                              first_stride, basic_block=basic_block))
            if not self.convolutional_pooling:
                self.td.append(pool_op(pool_op_kernel_sizes[d]))
            input_features = output_features
            output_features = int(np.round(output_features * feat_map_mul_on_downscale))

            output_features = min(output_features, self.max_num_features)

        # now the bottleneck.
        # determine the first stride
        if self.convolutional_pooling:
            first_stride = pool_op_kernel_sizes[-1]
        else:
            first_stride = None

        # the output of the last conv must match the number of features from the skip connection if we are not using
        # convolutional upsampling. If we use convolutional upsampling then the reduction in feature maps will be
        # done by the transposed conv
        if self.convolutional_upsampling:
            final_num_features = output_features
        else:
            final_num_features = self.conv_blocks_context[-1].output_channels

        self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[num_pool]
        self.conv_kwargs['padding'] = self.conv_pad_sizes[num_pool]
        self.conv_blocks_context.append(nn.Sequential(
            StackedConvLayers(input_features, output_features, num_conv_per_stage - 1, self.conv_op, self.conv_kwargs,
                              self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs, self.nonlin,
                              self.nonlin_kwargs, first_stride, basic_block=basic_block),
            StackedConvLayers(output_features, final_num_features, 1, self.conv_op, self.conv_kwargs,
                              self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs, self.nonlin,
                              self.nonlin_kwargs, basic_block=basic_block)))

        # if we don't want to do dropout in the localization pathway then we set the dropout prob to zero here
        if not dropout_in_localization:
            old_dropout_p = self.dropout_op_kwargs['p']
            self.dropout_op_kwargs['p'] = 0.0

        # now lets build the localization pathway
        for u in range(num_pool):
            nfeatures_from_down = final_num_features
            nfeatures_from_skip = self.conv_blocks_context[
                -(2 + u)].output_channels  # self.conv_blocks_context[-1] is bottleneck, so start with -2
            n_features_after_tu_and_concat = nfeatures_from_skip * 2

            # the first conv reduces the number of features to match those of skip
            # the following convs work on that number of features
            # if not convolutional upsampling then the final conv reduces the num of features again
            if u != num_pool - 1 and not self.convolutional_upsampling:
                final_num_features = self.conv_blocks_context[-(3 + u)].output_channels
            else:
                final_num_features = nfeatures_from_skip

            if not self.convolutional_upsampling:
                self.tu.append(Upsample(scale_factor=pool_op_kernel_sizes[-(u + 1)], mode=upsample_mode))
            else:
                self.tu.append(transpconv(nfeatures_from_down, nfeatures_from_skip, pool_op_kernel_sizes[-(u + 1)],
                                          pool_op_kernel_sizes[-(u + 1)], bias=False))

            self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[- (u + 1)]
            self.conv_kwargs['padding'] = self.conv_pad_sizes[- (u + 1)]
            self.conv_blocks_localization.append(nn.Sequential(
                StackedConvLayers(n_features_after_tu_and_concat, nfeatures_from_skip, num_conv_per_stage - 1,
                                  self.conv_op, self.conv_kwargs, self.norm_op, self.norm_op_kwargs, self.dropout_op,
                                  self.dropout_op_kwargs, self.nonlin, self.nonlin_kwargs, basic_block=basic_block),
                StackedConvLayers(nfeatures_from_skip, final_num_features, 1, self.conv_op, self.conv_kwargs,
                                  self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                                  self.nonlin, self.nonlin_kwargs, basic_block=basic_block)
            ))

        for ds in range(len(self.conv_blocks_localization)):
            self.seg_outputs.append(conv_op(self.conv_blocks_localization[ds][-1].output_channels, num_classes,
                                            1, 1, 0, 1, 1, seg_output_use_bias))

        self.upscale_logits_ops = []
        cum_upsample = np.cumprod(np.vstack(pool_op_kernel_sizes), axis=0)[::-1]
        for usl in range(num_pool - 1):
            if self.upscale_logits:
                self.upscale_logits_ops.append(Upsample(scale_factor=tuple([int(i) for i in cum_upsample[usl + 1]]),
                                                        mode=upsample_mode))
            else:
                self.upscale_logits_ops.append(lambda x: x)

        if not dropout_in_localization:
            self.dropout_op_kwargs['p'] = old_dropout_p

        # register all modules properly
        self.conv_blocks_localization = nn.ModuleList(self.conv_blocks_localization)
        self.conv_blocks_context = nn.ModuleList(self.conv_blocks_context)
        self.td = nn.ModuleList(self.td)
        self.tu = nn.ModuleList(self.tu)
        self.seg_outputs = nn.ModuleList(self.seg_outputs)

        if self.upscale_logits:
            self.upscale_logits_ops = nn.ModuleList(
                self.upscale_logits_ops)  # lambda x:x is not a Module so we need to distinguish here

        if self.weightInitializer is not None:
            self.apply(self.weightInitializer)
            # self.apply(print_module_training_status)
    
    
    def forward(self, x):
        '''
        x: b*chn*d*w*h
        prompt: b*2*base_chn
        '''
        skips = []
        seg_outputs = []
        
        for d in range(len(self.conv_blocks_context) - 1):
            x = self.conv_blocks_context[d](x)
            skips.append(x)
            if not self.convolutional_pooling:
                x = self.td[d](x)

        x = self.conv_blocks_context[-1](x)

        for u in range(len(self.tu)):
            x = self.tu[u](x)
            x = torch.cat((x, skips[-(u + 1)]), dim=1)
            x = self.conv_blocks_localization[u](x)

            if self.do_ds:
                seg_outputs.append(self.seg_outputs[u](x))
            elif u == (len(self.tu) - 1):
                seg_outputs.append(self.seg_outputs[-1](x))
        
        # invert seg outputs so that the largest segmentation prediction is returned first
        seg_outputs = seg_outputs[::-1]

        if not self.do_ds:
            r = seg_outputs[0]
        else:
            r = seg_outputs
        return r


    @staticmethod
    def compute_approx_vram_consumption(patch_size, num_pool_per_axis, base_num_features, max_num_features,
                                        num_modalities, num_classes, pool_op_kernel_sizes, enable_deep_supervision=False,
                                        conv_per_stage=2):
        """
        This only applies for num_conv_per_stage and convolutional_upsampling=True
        not real vram consumption. just a constant term to which the vram consumption will be approx proportional
        (+ offset for parameter storage)
        :param enable_deep_supervision:
        :param patch_size:
        :param num_pool_per_axis:
        :param base_num_features:
        :param max_num_features:
        :param num_modalities:
        :param num_classes:
        :param pool_op_kernel_sizes:
        :return:
        """
        if not isinstance(num_pool_per_axis, np.ndarray):
            num_pool_per_axis = np.array(num_pool_per_axis)

        npool = len(pool_op_kernel_sizes)

        map_size = np.array(patch_size)
        tmp = np.int64((conv_per_stage * 2 + 1) * np.prod(map_size, dtype=np.int64) * base_num_features +
                       num_modalities * np.prod(map_size, dtype=np.int64) +
                       num_classes * np.prod(map_size, dtype=np.int64))

        num_feat = base_num_features

        for p in range(npool):
            for pi in range(len(num_pool_per_axis)):
                map_size[pi] /= pool_op_kernel_sizes[p][pi]
            num_feat = min(num_feat * 2, max_num_features)
            num_blocks = (conv_per_stage * 2 + 1) if p < (npool - 1) else conv_per_stage  # conv_per_stage + conv_per_stage for the convs of encode/decode and 1 for transposed conv
            tmp += num_blocks * np.prod(map_size, dtype=np.int64) * num_feat
            if enable_deep_supervision and p < (npool - 2):
                tmp += np.prod(map_size, dtype=np.int64) * num_classes
            # print(p, map_size, num_feat, tmp)
        return tmp



# ---------------------------------------------------------------------------------------
# nnU-Net v2 adapter (hvv@stanford.edu). Everything above this line is vendored PASTA code.
# ---------------------------------------------------------------------------------------

import os

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.fm_unet_decoder import (
    adapt_first_conv,
    load_pretrained_state_dict,
)

# PASTA releases one checkpoint, a plain state_dict of Generic_UNet
PASTA_WEIGHTS_ENV = "PASTA_WEIGHTS"
PASTA_WEIGHTS_FILENAME = "PASTA_final.pth"
PASTA_DRIVE_ID = "1A_PjIAqKg0y_Z986HSfTsYKLhc99EMkD"
PASTA_DOWNLOAD_URL = f"https://drive.google.com/file/d/{PASTA_DRIVE_ID}/view?usp=sharing"


def download_pasta_weights(local_dir: str = None) -> str:
    """
    Fetch PASTA_final.pth from Google Drive, the way merlin_unet.download_file pulls Merlin
    from the HF hub. gdown is an optional dependency (`pip install gdown`) because Drive needs
    the confirm-token dance for large files.
    """
    import gdown  # ImportError is handled by the caller

    target = os.path.join(local_dir or os.path.dirname(__file__), PASTA_WEIGHTS_FILENAME)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    gdown.download(id=PASTA_DRIVE_ID, output=target, quiet=False)
    print(f"{PASTA_WEIGHTS_FILENAME} downloaded to {target}")
    return target


def find_pasta_weights(weights_path: str = None, allow_download: bool = True) -> str:
    """
    Looked for in this order: the explicit path, $PASTA_WEIGHTS, next to this file - then
    downloaded from Google Drive if gdown is installed.
    """
    candidates = [
        weights_path,
        os.environ.get(PASTA_WEIGHTS_ENV, None),
        os.path.join(os.path.dirname(__file__), PASTA_WEIGHTS_FILENAME),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    if allow_download:
        try:
            return download_pasta_weights()
        except ImportError:
            pass  # fall through to the manual instructions
    raise FileNotFoundError(
        f"could not find PASTA's {PASTA_WEIGHTS_FILENAME} (looked at "
        f"{[c for c in candidates if c]}). Either `pip install gdown` to let it download "
        f"itself, or fetch {PASTA_DOWNLOAD_URL} by hand and pass --fm_weights, set "
        f"{PASTA_WEIGHTS_ENV}=/path/to/{PASTA_WEIGHTS_FILENAME}, or drop it in "
        f"{os.path.dirname(__file__)}."
    )


def _crop(x, shape):
    return x[(slice(None), slice(None)) + tuple(slice(0, s) for s in shape)]


class PastaUnet(nn.Module):
    """
    PASTA's Generic_UNet with its pretrained weights, ready to be finetuned for artery/vein
    segmentation.

    The architecture is fixed by the checkpoint (64 base features, 5 poolings, deep
    supervision), so only the input stem and the segmentation heads are rebuilt for the
    dataset at hand. PASTA was pretrained on single-channel 1x1x1 mm CT: if your plans use a
    different spacing the weights still load, they were just never shown that geometry.
    """

    def __init__(
        self,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
        weights_path: str = None,
        load_pretrained: bool = True,
        verbose: bool = True,
    ):
        super().__init__()
        self.num_output_channels = num_output_channels
        self.deep_supervision = enable_deep_supervision

        # deep supervision is always built (the heads carry pretrained weights); the forward
        # decides what to hand back, exactly like MerlinUnet does
        self.model = Generic_UNet(num_input_channels, num_output_channels, True)

        if load_pretrained:
            checkpoint = torch.load(find_pasta_weights(weights_path), map_location="cpu")
            load_pretrained_state_dict(self.model, checkpoint, verbose=verbose)

        # PASTA is single channel; make the stem match the dataset without losing the kernel
        first = self.model.conv_blocks_context[0].blocks[0]
        first.conv = adapt_first_conv(first.conv, num_input_channels)
        self.model.input_channels = num_input_channels

    @property
    def do_ds(self) -> bool:
        return self.model.do_ds

    def set_deep_supervision(self, enabled: bool):
        self.deep_supervision = enabled
        self.model.do_ds = enabled
        self.model.decoder.deep_supervision = enabled

    def forward(self, x):
        self.model.do_ds = self.deep_supervision
        self.model.decoder.deep_supervision = self.deep_supervision

        # 5 poolings means the input has to be a multiple of 32; nnU-Net plans rarely are
        # (519 asks for [112, 160, 128]), so pad and crop back, like PASTA's own
        # feature_extraction.pad_to_divible_by_32 does
        shape = x.shape[2:]
        pad = [(32 - s % 32) % 32 for s in shape]
        if any(pad):
            x = F.pad(x, [v for s in reversed(pad) for v in (0, s)])

        out = self.model(x)
        if not any(pad):
            return out
        if torch.is_tensor(out):
            return _crop(out, shape)
        # deep supervision: output i is downsampled by 2**i
        return [_crop(o, [max(1, round(s / 2 ** i)) for s in shape]) for i, o in enumerate(out)]

"""
Write an EfficientNetUNetPlans.json for MynnUNetTrainerIsotropicEfficientNetUNet.

    python -m nnunetv2.experiment_planning.plan_efficientnet_unet 513 -b b3
    python -m nnunetv2.experiment_planning.plan_efficientnet_unet 513 -b b3 -c 3d_fullres \
           -o EfficientNetUNetB3Plans

Takes an existing plans file (nnUNetPlans by default - it owns the preprocessing, which
this does not touch) and rewrites the `architecture` block of every 3D configuration for
the MBConv U-Net:

The architecture is NOT spelled out. arch_kwargs gets exactly three entries -

    {"spacing": [...], "n_downsamplings": 5, "model": "b3"}

- and MynnUNetTrainerIsotropicEfficientNetUNet derives the rest from them, so the plans
cannot drift out of sync with the network. What it derives: EfficientNet's
n_downsamplings stride-2 stages spread over that voxel grid by
mbconv_unet.topology_from_spacing (an axis is pooled only once its spacing is within a
factor 2 of the finest, and its kernel stays 1 until then, which is what keeps the
receptive field isotropic in mm); EfficientNet's 3/5 kernel table on the active axes, with
plain 3s in the decoder because a dense k5 conv costs 4.6x a k3 there while a depthwise
one is nearly free; and width/depth from the B value.

The old format keys (UNet_class_name, pool_op_kernel_sizes, conv_kernel_sizes, ...) are
deleted from the converted configurations: they describe a PlainConvUNet, and
ConfigurationManager would silently rebuild one from them if `architecture` ever went
missing.

EfficientNet's depth is fixed, so the patch size has to fit the network rather than the
other way round: a multiple of the cumulative stride per axis, and more than one voxel per
axis at the bottleneck (instance norm cannot normalise a single voxel). The source plans'
patch size is rounded to the nearest such value and the change is reported;
--no_adjust_patch_size turns that into an error instead. Configurations that cannot be
converted are dropped from the output, so a half converted plans file cannot be trained.
"""

import argparse
import json
import os
from typing import List

import numpy as np
from batchgenerators.utilities.file_and_folder_operations import join, load_json, save_json

from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.mbconv_unet import (
    EFFICIENTNET_WIDTH_DEPTH, efficientnet_kernel_sizes, topology_from_spacing)
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name

NETWORK_CLASS = ('nnunetv2.training.nnUNetTrainer.variants.network_architecture.models.'
                 'mbconv_unet.MBConvUNet')


def architecture_for_configuration(spacing: List[float], patch_size: List[int],
                                   model: str = 'b0', n_downsamplings: int = 5,
                                   extra_arch_kwargs: dict = None,
                                   adjust_patch_size: bool = True):
    """
    The `architecture` block for one configuration plus the patch size it needs.

    EfficientNet's depth is fixed, so unlike nnU-Net's planner - which picks the depth to
    fit the patch - the patch has to fit the depth: a multiple of the cumulative stride per
    axis, and more than one voxel per axis at the bottleneck (instance norm cannot
    normalise a single voxel). With adjust_patch_size the nearest such size is used and
    reported; without it a mismatch raises.

    Returns (architecture, patch_size).
    """
    strides, kernels = topology_from_spacing(spacing, n_downsamplings)
    total = np.prod(np.vstack(strides), axis=0).astype(int)
    patch = np.array([int(p) for p in patch_size])

    # nearest multiple of the stride product, never below two voxels at the bottleneck
    fitted = np.array([int(max(2 * t, t * max(1, round(p / t))))
                       for p, t in zip(patch, total)])
    if not np.array_equal(fitted, patch):
        if not adjust_patch_size:
            raise RuntimeError(
                f"patch size {patch.tolist()} does not fit the total downsampling "
                f"{total.tolist()} (needs a multiple of it, and >1 voxel per axis at the "
                f"bottleneck). Nearest usable: {fitted.tolist()}. Pass "
                f"--no_adjust_patch_size off, edit the source plans, or lower -n.")
        patch = fitted

    # only the three numbers the trainer needs: it derives the whole topology from the
    # spacing itself (MynnUNetTrainerIsotropicEfficientNetUNet._derived_strides), so nothing
    # here can drift out of sync with it
    arch_kwargs = {
        'spacing': [float(sp) for sp in spacing],
        'n_downsamplings': int(n_downsamplings),
        'model': model,
    }
    arch_kwargs.update(extra_arch_kwargs or {})
    architecture = {'network_class_name': NETWORK_CLASS,
                    'arch_kwargs': arch_kwargs,
                    '_kw_requires_import': []}
    return architecture, patch.tolist()


def plan_efficientnet_unet(dataset_name_or_id, model: str = 'b0',
                           source_plans: str = 'nnUNetPlans',
                           output_plans: str = 'EfficientNetUNetPlans',
                           configurations: List[str] = None, n_downsamplings: int = 5,
                           extra_arch_kwargs: dict = None, overwrite: bool = True,
                           adjust_patch_size: bool = True) -> str:
    assert model in EFFICIENTNET_WIDTH_DEPTH, \
        f"model must be one of {sorted(EFFICIENTNET_WIDTH_DEPTH)}, got {model}"
    assert nnUNet_preprocessed is not None, \
        "nnUNet_preprocessed is not set, see documentation/setting_up_paths.md"

    dataset_name = maybe_convert_to_dataset_name(dataset_name_or_id)
    folder = join(nnUNet_preprocessed, dataset_name)
    plans = load_json(join(folder, source_plans + '.json'))
    plans['plans_name'] = output_plans

    todo = configurations or [c for c in plans['configurations'] if c.startswith('3d')]
    width, depth = EFFICIENTNET_WIDTH_DEPTH[model]
    print(f"{dataset_name}: {source_plans} -> {output_plans}, model {model} "
          f"(width x{width}, depth x{depth})")

    done = []
    for name in todo:
        config = plans['configurations'].get(name)
        if config is None:
            print(f"  {name}: not in {source_plans}, skipped")
            continue
        if 'spacing' not in config or 'patch_size' not in config:
            # the cascade configurations inherit theirs
            print(f"  {name}: no spacing/patch_size of its own, skipped")
            continue
        try:
            architecture, patch_size = architecture_for_configuration(
                config['spacing'], config['patch_size'], model, n_downsamplings,
                extra_arch_kwargs, adjust_patch_size)
        except RuntimeError as e:
            print(f"  {name}: SKIPPED - {e}")
            continue
        if patch_size != list(config['patch_size']):
            print(f"  {name}: patch size {list(config['patch_size'])} -> {patch_size} to fit "
                  f"EfficientNet's fixed depth")
        config['architecture'] = architecture
        config['patch_size'] = patch_size
        # the old format keys describe a PlainConvUNet and are dead once `architecture`
        # exists (ConfigurationManager only reads them when it is missing) - but if anyone
        # ever strips `architecture`, that branch would silently rebuild a 7 stage
        # PlainConvUNet from them. Drop them, as nnU-Net's own conversion does.
        for stale in ('UNet_class_name', 'UNet_base_num_features', 'n_conv_per_stage_encoder',
                      'n_conv_per_stage_decoder', 'num_pool_per_axis', 'pool_op_kernel_sizes',
                      'conv_kernel_sizes', 'unet_max_num_features'):
            config.pop(stale, None)

        a = architecture['arch_kwargs']
        st, kn = topology_from_spacing(a['spacing'], a['n_downsamplings'])
        total = np.prod(np.vstack(st), axis=0).astype(int)
        print(f"  {name}: spacing {[round(s, 4) for s in config['spacing']]} patch "
              f"{config['patch_size']}  arch_kwargs {a}")
        print(f"      the trainer will derive:")
        print(f"        strides         {[list(x) for x in st]}")
        print(f"        kernel_sizes    {[list(x) for x in efficientnet_kernel_sizes(kn, len(st))]}")
        print(f"        decoder kernels {[list(x) for x in kn]}")
        print(f"        downsampling    {total.tolist()} -> bottleneck "
              f"{(np.array(config['patch_size']) // total).tolist()} voxels, "
              f"{[round(s * t, 1) for s, t in zip(config['spacing'], total)]} mm")
        done.append(name)

    if not done:
        raise RuntimeError("no configuration could be planned, nothing written")

    out = join(folder, output_plans + '.json')
    if os.path.isfile(out) and not overwrite:
        raise RuntimeError(f"{out} exists and overwrite is off")
    # only keep what was planned, so a half converted plans file cannot be trained with
    plans['configurations'] = {k: v for k, v in plans['configurations'].items() if k in done}
    save_json(plans, out, sort_keys=False)
    print(f"wrote {out} with configuration(s) {done}")
    print(f"train it with: -tr MynnUNetTrainerIsotropicEfficientNetUNet -p {output_plans}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('dataset_name_or_id', type=str)
    p.add_argument('-b', '--model', type=str, default='b0',
                   help=f"EfficientNet compound scale, one of "
                        f"{sorted(EFFICIENTNET_WIDTH_DEPTH)} (default b0)")
    p.add_argument('-s', '--source_plans', type=str, default='nnUNetPlans',
                   help='plans to take the preprocessing/patch size from (default nnUNetPlans)')
    p.add_argument('-o', '--output_plans', type=str, default='EfficientNetUNetPlans',
                   help='plans identifier to write, i.e. what to pass to -p')
    p.add_argument('-c', '--configurations', type=str, nargs='+', default=None,
                   help='configurations to convert (default: every 3d one)')
    p.add_argument('-n', '--n_downsamplings', type=int, default=5,
                   help="EfficientNet's depth, 5 = 32x on the finest axis (default 5)")
    p.add_argument('--no_adjust_patch_size', action='store_true',
                   help='fail instead of rounding the patch size to fit the fixed depth')
    p.add_argument('--arch_kwargs', type=str, default=None,
                   help='extra arch_kwargs as json, e.g. \'{"expand_ratios": [1,2,4,6,6,6]}\'')
    args = p.parse_args()
    plan_efficientnet_unet(args.dataset_name_or_id, args.model, args.source_plans,
                           args.output_plans, args.configurations, args.n_downsamplings,
                           json.loads(args.arch_kwargs) if args.arch_kwargs else None,
                           adjust_patch_size=not args.no_adjust_patch_size)


if __name__ == '__main__':
    main()

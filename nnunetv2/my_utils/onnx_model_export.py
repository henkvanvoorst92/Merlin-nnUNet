"""
Export a trained nnU-Net to ONNX.

Only the patch network is exported (deep supervision off). Resampling, normalisation,
sliding window and mirroring TTA stay in python; the numbers they need are written to a
<name>.json next to the .onnx.

precision: fp32 | fp16 (fp16 weights and I/O) | mixed (fp16 weights, fp32 I/O)

The batch axis is symbolic; the spatial axes are fixed to the traced patch size unless
--dynamic_spatial is given (then they accept any multiple of the total downsampling).

    python -m nnunetv2.my_utils.onxx_model_export MODEL_DIR -f 0 -p fp32 mixed fp16 -o OUT

Needs: pip install onnx onnxruntime onnxconverter-common
"""

import argparse
import json
import os
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn

PRECISIONS = ("fp32", "fp16", "mixed")


def load_nnunet_model(
    model_dir: str,
    fold: Union[int, str] = 0,
    checkpoint_name: str = "checkpoint_final.pth",
) -> Tuple[nn.Module, dict]:
    """
    Load one fold of a trained nnU-Net results folder (plans.json, dataset.json, fold_X/).

    nnUNetPredictor rebuilds the architecture the checkpoint names, with deep supervision
    off, and loads the weights. Returns (network in eval mode on the CPU, metadata).
    """
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.label_handling.label_handling import (
        determine_num_input_channels,
    )

    if not os.path.isfile(os.path.join(model_dir, f"fold_{fold}", checkpoint_name)):
        raise FileNotFoundError(
            os.path.join(model_dir, f"fold_{fold}", checkpoint_name)
        )

    predictor = nnUNetPredictor(
        device=torch.device("cpu"), verbose=False, allow_tqdm=False
    )
    # torch.compile would wrap the network in an OptimizedModule, which cannot be traced
    compile_flag = os.environ.pop("nnUNet_compile", None)
    try:
        predictor.initialize_from_trained_model_folder(
            model_dir, use_folds=(fold,), checkpoint_name=checkpoint_name
        )
    finally:
        if compile_flag is not None:
            os.environ["nnUNet_compile"] = compile_flag

    network = predictor.network
    if hasattr(network, "set_deep_supervision_enabled"):
        network.set_deep_supervision_enabled(False)
    elif hasattr(getattr(network, "decoder", None), "deep_supervision"):
        network.decoder.deep_supervision = False
    network = network.cpu().eval().requires_grad_(False)

    pm, cm = predictor.plans_manager, predictor.configuration_manager
    configuration = next(
        (
            n
            for n in pm.available_configurations
            if pm.get_configuration(n).configuration == cm.configuration
        ),
        "unknown",
    )
    meta = {
        "dataset": pm.dataset_name,
        "trainer": predictor.trainer_name,
        "plans": pm.plans_name,
        "configuration": configuration,
        "fold": fold,
        "checkpoint": checkpoint_name,
        "model_dir": os.path.abspath(model_dir),
        "patch_size": [int(p) for p in cm.patch_size],
        "num_input_channels": int(
            determine_num_input_channels(pm, cm, predictor.dataset_json)
        ),
        "num_output_channels": int(predictor.label_manager.num_segmentation_heads),
        "target_spacing": [float(s) for s in cm.spacing],
        "normalization_schemes": list(cm.normalization_schemes),
        "use_mask_for_norm": [bool(m) for m in cm.use_mask_for_norm],
        "foreground_intensity_properties": pm.foreground_intensity_properties_per_channel,
        "labels": predictor.dataset_json.get("labels", {}),
        "allowed_mirroring_axes": list(predictor.allowed_mirroring_axes or []),
    }
    return network, meta


def export_to_onnx(
    network: nn.Module,
    output_path: str,
    meta: Optional[dict] = None,
    precision: str = "fp32",
    patch_size: Optional[Sequence[int]] = None,
    batch_size: int = 1,
    dynamic_batch: bool = True,
    dynamic_spatial: bool = False,
    opset: int = 17,
    verify: bool = True,
) -> str:
    """
    Trace `network` on one patch and write the .onnx (plus a .json with `meta`).
    Returns the path written.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    meta = meta or {}
    patch_size = patch_size or meta["patch_size"]
    channels = meta.get("num_input_channels", 1)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # symbolic axes: the graph only accepts the traced size on every axis left out here.
    # Spatial sizes still have to be a multiple of the network's total downsampling
    ax = {0: "batch"} if dynamic_batch else {}
    if dynamic_spatial:
        ax.update({2 + i: f"dim_{i}" for i in range(len(patch_size))})
    axes = {"input": dict(ax), "output": dict(ax)} if ax else None
    network = network.cpu().eval()
    print(
        f"exporting {(batch_size, channels, *patch_size)} -> {output_path} ({precision})"
    )
    with torch.no_grad():
        torch.onnx.export(
            network,
            torch.zeros((batch_size, channels, *patch_size)),
            output_path,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=axes,
            dynamo=False,
        )

    if precision != "fp32":
        import onnx
        from onnxconverter_common import float16

        # keep_io_types keeps float32 in and out and casts around the fp16 body
        onnx.save(
            float16.convert_float_to_float16(
                onnx.load(output_path), keep_io_types=(precision == "mixed")
            ),
            output_path,
        )

    if meta:
        with open(os.path.splitext(output_path)[0] + ".json", "w") as f:
            json.dump(
                {
                    **meta,
                    "precision": precision,
                    "opset": opset,
                    "input_dtype": "float16" if precision == "fp16" else "float32",
                    "input_shape": [
                        "batch" if dynamic_batch else batch_size,
                        channels,
                        *(["dim"] * len(patch_size) if dynamic_spatial else patch_size),
                    ],
                    "note": "patch logits only, deep supervision off",
                },
                f,
                indent=2,
            )
    print(f"  {os.path.getsize(output_path) / 1e6:.1f} MB")

    if verify:
        tol = 1e-4 if precision == "fp32" else 5e-2
        diff = verify_onnx(output_path, network, (batch_size, channels, *patch_size))
        print(
            f"  max abs diff vs torch: {diff:.3e} (tolerance {tol:.0e})"
            + ("  WARNING: above tolerance" if diff > tol else "")
        )
    return output_path


def verify_onnx(
    onnx_path: str,
    network: Optional[nn.Module] = None,
    input_shape: Optional[Sequence[int]] = None,
    seed: int = 0,
    providers: Sequence[str] = ("CPUExecutionProvider",),
) -> float:
    """Check the graph and return the max abs difference between onnxruntime and torch."""
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(onnx_path))
    session = ort.InferenceSession(onnx_path, providers=list(providers))
    inp = session.get_inputs()[0]
    shape = input_shape or [d if isinstance(d, int) else 1 for d in inp.shape]

    x = (
        np.random.default_rng(seed)
        .standard_normal(tuple(int(s) for s in shape))
        .astype(np.float32)
    )
    onnx_out = session.run(
        None, {inp.name: x.astype(np.float16 if "float16" in inp.type else np.float32)}
    )[0]
    if network is None:
        return float("nan")

    with torch.no_grad():
        torch_out = network.cpu().eval()(torch.from_numpy(x))
    torch_out = torch_out[0] if isinstance(torch_out, (list, tuple)) else torch_out
    return float(
        np.max(
            np.abs(torch_out.numpy().astype(np.float32) - onnx_out.astype(np.float32))
        )
    )


def export_model_folder(
    model_dir: str,
    fold: Union[int, str] = 0,
    checkpoint_name: str = "checkpoint_final.pth",
    output_dir: Optional[str] = None,
    precisions: Sequence[str] = ("fp32",),
    **kwargs,
) -> List[str]:
    """Load once, write one .onnx per precision to output_dir (default <model_dir>/onnx)."""
    network, meta = load_nnunet_model(model_dir, fold, checkpoint_name)
    print(
        f"{meta['trainer']} / {meta['plans']} / {meta['configuration']} fold {fold}: "
        f"{sum(p.numel() for p in network.parameters()) / 1e6:.2f}M parameters, "
        f"patch {meta['patch_size']}, {meta['num_input_channels']} in -> "
        f"{meta['num_output_channels']} out"
    )
    output_dir = output_dir or os.path.join(model_dir, "onnx")
    stem = f"{meta['dataset']}__{meta['trainer']}__{meta['plans']}__{meta['configuration']}__fold{fold}"
    return [
        export_to_onnx(
            network, os.path.join(output_dir, f"{stem}__{p}.onnx"), meta, p, **kwargs
        )
        for p in precisions
    ]

def get_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Export a trained nnU-Net model to ONNX."
    )
    parser.add_argument("-mdl", "--model_dir",
        help="results folder with plans.json, dataset.json, fold_X/"
    )
    parser.add_argument("-f", "--fold", default="0")
    parser.add_argument("-c", "--checkpoint", default="checkpoint_best.pth")
    parser.add_argument(
        "-o", "--output_dir", default=None, help="default: <model_dir>/onnx"
    )
    parser.add_argument(
        "-p", "--precision", nargs="+", default=["fp32"], choices=list(PRECISIONS)
    )
    parser.add_argument("--patch_size", nargs="+", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--static_batch", action="store_true", help="fix the batch axis"
    )
    parser.add_argument(
        "--dynamic_spatial", action="store_true",
        help="leave the spatial axes symbolic (only multiples of the total stride work)"
    )
    parser.add_argument("--no_verify", action="store_true")
    args = parser.parse_args(argv)
    return args

def main(args):
    paths = export_model_folder(
        args.model_dir,
        fold=args.fold if args.fold == "all" else int(args.fold),
        checkpoint_name=args.checkpoint,
        output_dir=args.output_dir,
        precisions=args.precision,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        dynamic_batch=not args.static_batch,
        dynamic_spatial=args.dynamic_spatial,
        opset=args.opset,
        verify=not args.no_verify,
    )
    print("\nwrote:\n " + "\n ".join(paths))
    return paths


if __name__ == "__main__":
    args = get_args()
    main(args)

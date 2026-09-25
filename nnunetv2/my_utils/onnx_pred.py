"""
Run a nnU-Net exported with onnx_model_export.py on a nifti, without torch or nnU-Net.

Standalone on purpose: everything the pipeline needs (normalisation, crop to nonzero,
nnU-Net's anisotropic resampling, sliding window, reverting to the input geometry) is
implemented here from plans.json, so the module can be deployed next to a .onnx with only
numpy / SimpleITK / scipy / scikit-image / onnxruntime installed.

    from nnunetv2.my_utils.onnx_pred import OnnxSegmenter
    seg = OnnxSegmenter(MODEL_DIR).predict("case_0000.nii.gz", "case_seg.nii.gz")

    python -m nnunetv2.my_utils.onnx_pred MODEL_DIR case_0000.nii.gz -o case_seg.nii.gz
    python -m nnunetv2.my_utils.onnx_pred MODEL_DIR case_0000.nii.gz -o seg.nii.gz --full_image

Two ways through the network:
  sliding window (default) patch grid + gaussian weighting, like nnU-Net. Works with any
                           export
  full image               one forward pass over the whole volume, padded up to a multiple
                           of the network's total stride. Needs an export with
                           --dynamic_spatial and enough memory for the whole volume
"""

import argparse
import glob
import json
import os
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_fill_holes, gaussian_filter, map_coordinates
from skimage.transform import resize

ANISO_THRESHOLD = 3  # nnU-Net resamples the low resolution axis separately above this


# ----------------------------------------------------------------- 1) plans


def load_plans(
    model_dir: str, configuration: str = "3d_fullres"
) -> Tuple[dict, dict, dict]:
    """Read plans.json + dataset.json from a model folder -> (plans, configuration, dataset_json)."""
    with open(os.path.join(model_dir, "plans.json")) as f:
        plans = json.load(f)
    with open(os.path.join(model_dir, "dataset.json")) as f:
        dataset_json = json.load(f)
    if configuration not in plans["configurations"]:
        raise KeyError(
            f"configuration {configuration!r} not in the plans "
            f"({list(plans['configurations'])})"
        )
    return plans, plans["configurations"][configuration], dataset_json


# ----------------------------------------------------------------- 2) normalisation


class Normalizer:
    """
    One nnU-Net normalization scheme, driven by the plans.

    `scheme` is the class name the plans use (CTNormalization, ZScoreNormalization,
    NoNormalization, RescaleTo01Normalization); `intensity_properties` is the matching entry
    of foreground_intensity_properties_per_channel.
    """

    def __init__(
        self,
        scheme: str,
        intensity_properties: Optional[dict] = None,
        use_mask_for_norm: bool = False,
    ):
        self.scheme = scheme
        self.props = intensity_properties or {}
        self.use_mask_for_norm = use_mask_for_norm

    def __call__(self, image: np.ndarray, nonzero_mask: Optional[np.ndarray] = None):
        image = image.astype(np.float32, copy=False)
        if self.scheme == "CTNormalization":
            # global statistics of the foreground voxels, from the plans
            np.clip(image, self.props["percentile_00_5"], self.props["percentile_99_5"], out=image)
            image -= self.props["mean"]
            image /= max(self.props["std"], 1e-8)
        elif self.scheme == "ZScoreNormalization":
            if self.use_mask_for_norm and nonzero_mask is not None:
                image[~nonzero_mask] = 0
                inside = image[nonzero_mask]
                image[nonzero_mask] = (inside - inside.mean()) / max(inside.std(), 1e-8)
            else:
                image = (image - image.mean()) / max(image.std(), 1e-8)
        elif self.scheme == "RescaleTo01Normalization":
            image -= image.min()
            image /= max(image.max(), 1e-8)
        elif self.scheme != "NoNormalization":
            raise RuntimeError(f"unsupported normalization scheme {self.scheme!r}")
        return image


def normalization_from_plans(plans: dict, configuration: str = "3d_fullres") -> List[Normalizer]:
    """One Normalizer per input channel, from normalization_schemes + the foreground stats."""
    config = plans["configurations"][configuration]
    fg = plans.get("foreground_intensity_properties_per_channel", {})
    return [
        Normalizer(scheme, fg.get(str(c)), config["use_mask_for_norm"][c])
        for c, scheme in enumerate(config["normalization_schemes"])
    ]


# ----------------------------------------------------------------- nnU-Net helpers, ported


def _bbox_from_mask(mask: np.ndarray) -> List[List[int]]:
    """Half open [start, end) bounding box of the True voxels, one pair per axis."""
    bbox = []
    for axis in range(mask.ndim):
        other = tuple(a for a in range(mask.ndim) if a != axis)
        idx = np.where(np.any(mask, axis=other))[0]
        bbox.append([int(idx[0]), int(idx[-1]) + 1] if len(idx) else [0, mask.shape[axis]])
    return bbox


def _crop_to_nonzero(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """Crop (C, X, Y, Z) to the filled nonzero region; also returns that region as a mask."""
    nonzero = data[0] != 0
    for c in range(1, data.shape[0]):
        nonzero |= data[c] != 0
    nonzero = binary_fill_holes(nonzero)
    bbox = _bbox_from_mask(nonzero)
    slicer = tuple(slice(*b) for b in bbox)
    return data[(slice(None), *slicer)], nonzero[slicer], bbox


def _compute_new_shape(old_shape, old_spacing, new_spacing) -> np.ndarray:
    return np.array([int(round(i / j * k)) for i, j, k in zip(old_spacing, new_spacing, old_shape)])


def _separate_z_axis(current_spacing, new_spacing) -> Optional[int]:
    """The axis nnU-Net resamples on its own, or None. Anisotropic data is done 2d + 1d."""
    for spacing in (current_spacing, new_spacing):
        if (np.max(spacing) / np.min(spacing)) > ANISO_THRESHOLD:
            axis = np.where(max(spacing) / np.array(spacing) == 1)[0]
            return int(axis[0]) if len(axis) == 1 else None
    return None


def _resample(
    data: np.ndarray,
    new_shape: Sequence[int],
    current_spacing: Sequence[float],
    new_spacing: Sequence[float],
    order: int = 3,
    order_z: int = 0,
) -> np.ndarray:
    """
    nnU-Net's resample_data_or_seg_to_shape for float data (spline `order` in plane,
    `order_z` along the anisotropic axis). Ported so this module needs no nnU-Net.
    """
    shape, new_shape = np.array(data.shape[1:]), np.array(new_shape)
    if np.all(shape == new_shape):
        return data
    axis = _separate_z_axis(current_spacing, new_spacing)
    out = np.zeros((data.shape[0], *new_shape), dtype=np.float32)
    data = data.astype(float, copy=False)
    kwargs = {"mode": "edge", "anti_aliasing": False}

    if axis is None:
        for c in range(data.shape[0]):
            out[c] = resize(data[c], new_shape, order, **kwargs)
        return out

    # in plane first, keeping the anisotropic axis, then along that axis with order_z
    new_shape_2d = np.delete(new_shape, axis)
    for c in range(data.shape[0]):
        intermediate_shape = new_shape.copy()
        intermediate_shape[axis] = shape[axis]
        intermediate = np.zeros(intermediate_shape)
        for i in range(shape[axis]):
            sl = tuple(i if a == axis else slice(None) for a in range(3))
            intermediate[sl] = resize(data[c][sl], new_shape_2d, order, **kwargs)
        if shape[axis] == new_shape[axis]:
            out[c] = intermediate
            continue
        scales = [o / n for o, n in zip(intermediate.shape, new_shape)]
        grid = np.mgrid[: new_shape[0], : new_shape[1], : new_shape[2]].astype(float)
        coords = np.array([s * (g + 0.5) - 0.5 for s, g in zip(scales, grid)])
        out[c] = map_coordinates(intermediate, coords, order=order_z, mode="nearest")
    return out


def _compute_gaussian(patch_size: Sequence[int], sigma_scale: float = 1.0 / 8) -> np.ndarray:
    """nnU-Net's gaussian patch weighting: centre counts most, edges barely."""
    tmp = np.zeros(patch_size)
    tmp[tuple(p // 2 for p in patch_size)] = 1
    g = gaussian_filter(tmp, [p * sigma_scale for p in patch_size], 0, mode="constant", cval=0)
    g = (g / g.max()).astype(np.float32)
    g[g == 0] = g[g != 0].min()
    return g


def _sliding_window_steps(image_size, patch_size, step_size: float) -> List[List[int]]:
    steps = []
    for dim in range(len(patch_size)):
        n = int(np.ceil((image_size[dim] - patch_size[dim]) / (patch_size[dim] * step_size))) + 1
        max_step = image_size[dim] - patch_size[dim]
        actual = max_step / (n - 1) if n > 1 else np.inf
        steps.append([int(np.round(actual * i)) if n > 1 else 0 for i in range(n)])
    return steps


# ----------------------------------------------------------------- 3) image -> ONNX input


class NnunetOnnxPreprocessor:
    """
    nifti in, ONNX input out - and back again.

    Loads the image with SimpleITK, keeps the metadata needed to restore the geometry, and
    applies nnU-Net's preprocessing: transpose -> crop to nonzero -> normalise -> resample to
    the plans' spacing. `restore` inverts it for a prediction.

        pre = NnunetOnnxPreprocessor(*load_plans(model_dir)[:2])
        data, properties = pre.load("case_0000.nii.gz")   # (C, X, Y, Z) float32
    """

    def __init__(self, plans: dict, config: dict, configuration: str = "3d_fullres"):
        self.plans, self.config = plans, config
        self.normalizers = normalization_from_plans(plans, configuration)
        self.transpose_forward = plans.get("transpose_forward", [0, 1, 2])
        self.transpose_backward = plans.get("transpose_backward", [0, 1, 2])
        self.target_spacing = list(config["spacing"])
        self.resampling_data = config.get("resampling_fn_data_kwargs", {"order": 3, "order_z": 0})
        self.resampling_probabilities = config.get(
            "resampling_fn_probabilities_kwargs", {"order": 1, "order_z": 0}
        )

    @staticmethod
    def read_image(image_files: Union[str, Sequence[str]]) -> Tuple[np.ndarray, dict]:
        """(C, X, Y, Z) float32 plus the sitk metadata, in nnU-Net's axis order (z, y, x)."""
        if isinstance(image_files, str):
            image_files = [image_files]
        images, properties = [], None
        for f in image_files:
            img = sitk.ReadImage(f)
            images.append(sitk.GetArrayFromImage(img)[None].astype(np.float32))
            if properties is None:
                properties = {
                    "sitk_stuff": {
                        "spacing": img.GetSpacing(),
                        "origin": img.GetOrigin(),
                        "direction": img.GetDirection(),
                    },
                    # nnU-Net stores spacing in numpy axis order
                    "spacing": list(img.GetSpacing())[::-1],
                }
        return np.vstack(images), properties

    def load(self, image_files: Union[str, Sequence[str]]) -> Tuple[np.ndarray, dict]:
        data, properties = self.read_image(image_files)
        return self.preprocess(data, properties)

    def preprocess(self, data: np.ndarray, properties: dict) -> Tuple[np.ndarray, dict]:
        data = data.transpose([0, *[i + 1 for i in self.transpose_forward]])
        original_spacing = [properties["spacing"][i] for i in self.transpose_forward]

        properties["shape_before_cropping"] = data.shape[1:]
        data, nonzero_mask, bbox = _crop_to_nonzero(data)
        properties["bbox_used_for_cropping"] = bbox
        properties["shape_after_cropping_and_before_resampling"] = data.shape[1:]

        target_spacing = list(self.target_spacing)
        if len(target_spacing) < len(data.shape[1:]):  # 2d configuration on 3d data
            target_spacing = [original_spacing[0]] + target_spacing
        new_shape = _compute_new_shape(data.shape[1:], original_spacing, target_spacing)

        # normalise before resampling, so the nonzero mask still fits the image
        for c, normalizer in enumerate(self.normalizers):
            data[c] = normalizer(data[c], nonzero_mask)
        data = _resample(data, new_shape, original_spacing, target_spacing,
                         self.resampling_data.get("order", 3),
                         self.resampling_data.get("order_z", 0))
        properties["spacing_after_resampling"] = target_spacing
        return data.astype(np.float32), properties

    def restore(self, logits: np.ndarray, properties: dict) -> np.ndarray:
        """Predicted logits -> label map in the input image's shape and axis order."""
        original_spacing = [properties["spacing"][i] for i in self.transpose_forward]
        logits = _resample(
            logits,
            properties["shape_after_cropping_and_before_resampling"],
            properties["spacing_after_resampling"],
            original_spacing,
            self.resampling_probabilities.get("order", 1),
            self.resampling_probabilities.get("order_z", 0),
        )
        segmentation = logits.argmax(0).astype(np.uint8)
        full = np.zeros(properties["shape_before_cropping"], dtype=np.uint8)
        full[tuple(slice(*b) for b in properties["bbox_used_for_cropping"])] = segmentation
        return full.transpose(self.transpose_backward)

    @staticmethod
    def write(segmentation: np.ndarray, output_file: str, properties: dict) -> None:
        """(6) Write a label map as a nifti with the input image's geometry."""
        img = sitk.GetImageFromArray(segmentation.astype(np.uint8))
        img.SetSpacing(properties["sitk_stuff"]["spacing"])
        img.SetOrigin(properties["sitk_stuff"]["origin"])
        img.SetDirection(properties["sitk_stuff"]["direction"])
        sitk.WriteImage(img, output_file)


# ----------------------------------------------------------------- 4) find the .onnx


def find_onnx_model(
    model_dir: str, precision: Optional[str] = None, fold: Optional[int] = None
) -> str:
    """
    Find the .onnx in a model folder (also looks in <model_dir>/onnx).

    `precision` ('fp32'/'fp16'/'mixed') and `fold` narrow it down; otherwise the newest wins.
    """
    files = sorted(
        glob.glob(os.path.join(model_dir, "*.onnx"))
        + glob.glob(os.path.join(model_dir, "onnx", "*.onnx"))
    )
    for tag in (f"__{precision}" if precision else None, f"fold{fold}" if fold is not None else None):
        if tag:
            files = [f for f in files if tag in os.path.basename(f)] or files
    if not files:
        raise FileNotFoundError(f"no .onnx found in {model_dir} or {model_dir}/onnx")
    return max(files, key=os.path.getmtime)


# ----------------------------------------------------------------- 5) + 6) predict


class OnnxSegmenter:
    """
    nifti -> segmentation with an ONNX session.

        seg = OnnxSegmenter(model_dir).predict("case_0000.nii.gz", "case_seg.nii.gz")
        seg = OnnxSegmenter(model_dir, full_image=True).predict(...)   # one forward pass
    """

    def __init__(
        self,
        model_dir: str,
        onnx_path: Optional[str] = None,
        configuration: str = "3d_fullres",
        precision: Optional[str] = None,
        tile_step_size: float = 0.5,
        use_gaussian: bool = True,
        full_image: bool = False,
        pad_to_multiple: Optional[Sequence[int]] = None,
        providers: Optional[Sequence[str]] = None,
    ):
        import onnxruntime as ort

        self.plans, self.config, self.dataset_json = load_plans(model_dir, configuration)
        self.preprocessor = NnunetOnnxPreprocessor(self.plans, self.config, configuration)
        self.patch_size = tuple(int(p) for p in self.config["patch_size"])
        self.num_classes = len(self.dataset_json["labels"])
        self.tile_step_size = tile_step_size
        self.use_gaussian = use_gaussian
        self.full_image = full_image
        self.pad_to_multiple = tuple(pad_to_multiple) if pad_to_multiple else self._total_stride()

        self.onnx_path = onnx_path or find_onnx_model(model_dir, precision)
        if providers is None:
            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(self.onnx_path, providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.input_dtype = np.float16 if "float16" in self.session.get_inputs()[0].type else np.float32
        print(f"{os.path.basename(self.onnx_path)} on {self.session.get_providers()[0]}, "
              f"patch {self.patch_size}, {self.input_dtype.__name__} input, "
              f"{'full image' if full_image else 'sliding window'}")

    def _total_stride(self) -> Tuple[int, ...]:
        """Per axis downsampling of the network, from the plans - what a full image must be a multiple of."""
        strides = self.config.get("architecture", {}).get("arch_kwargs", {}).get("strides")
        strides = strides or self.config.get("pool_op_kernel_sizes")
        if not strides:
            return (32,) * len(self.patch_size)
        return tuple(int(s) for s in np.prod(np.array(strides), axis=0))

    def _run(self, patch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: patch.astype(self.input_dtype)})[0]

    def predict_logits_sliding_window(self, data: np.ndarray) -> np.ndarray:
        """Patch grid with gaussian weighting, like nnU-Net. (C, X, Y, Z) -> (n_classes, X, Y, Z)."""
        original_shape = data.shape[1:]
        pad = [max(0, p - s) for p, s in zip(self.patch_size, original_shape)]
        data = self._pad(data, pad)
        shape = data.shape[1:]

        weight = _compute_gaussian(self.patch_size) if self.use_gaussian else np.ones(self.patch_size, np.float32)
        logits = np.zeros((self.num_classes, *shape), np.float32)
        n_predictions = np.zeros(shape, np.float32)

        steps = _sliding_window_steps(shape, self.patch_size, self.tile_step_size)
        for x in steps[0]:
            for y in steps[1]:
                for z in steps[2]:
                    sl = tuple(slice(o, o + p) for o, p in zip((x, y, z), self.patch_size))
                    out = self._run(data[(slice(None), *sl)][None])[0]
                    logits[(slice(None), *sl)] += out.astype(np.float32) * weight
                    n_predictions[sl] += weight
        logits /= np.maximum(n_predictions, 1e-8)
        return self._unpad(logits, pad, original_shape)

    def predict_logits_full_image(self, data: np.ndarray) -> np.ndarray:
        """
        One forward pass over the whole volume, zero padded up to a multiple of the
        network's total stride. Needs an export with --dynamic_spatial (and the memory).
        """
        original_shape = data.shape[1:]
        pad = [(-s) % m for s, m in zip(original_shape, self.pad_to_multiple)]
        data = self._pad(data, pad)
        logits = self._run(data[None])[0].astype(np.float32)
        return self._unpad(logits, pad, original_shape)

    @staticmethod
    def _pad(data: np.ndarray, pad: Sequence[int]) -> np.ndarray:
        if not any(pad):
            return data
        return np.pad(data, [(0, 0)] + [(p // 2, p - p // 2) for p in pad], mode="constant")

    @staticmethod
    def _unpad(logits: np.ndarray, pad: Sequence[int], shape: Sequence[int]) -> np.ndarray:
        if not any(pad):
            return logits
        return logits[(slice(None), *[slice(p // 2, p // 2 + s) for p, s in zip(pad, shape)])]

    def predict_logits(self, data: np.ndarray, full_image: Optional[bool] = None) -> np.ndarray:
        full_image = self.full_image if full_image is None else full_image
        return (self.predict_logits_full_image if full_image else self.predict_logits_sliding_window)(data)

    def predict(
        self,
        image_files: Union[str, Sequence[str]],
        output_file: Optional[str] = None,
        full_image: Optional[bool] = None,
    ) -> np.ndarray:
        """nifti -> segmentation in the input's geometry, written to `output_file` if given."""
        data, properties = self.preprocessor.load(image_files)
        logits = self.predict_logits(data, full_image)
        segmentation = self.preprocessor.restore(logits, properties)
        if output_file is not None:
            self.preprocessor.write(segmentation, output_file, properties)
            print(f"wrote {output_file}")
        return segmentation


def get_args(argv=None):
    parser = argparse.ArgumentParser(description="Run an exported nnU-Net ONNX on a nifti.")
    parser.add_argument("model_dir", help="folder with plans.json, dataset.json and the .onnx")
    parser.add_argument("images", nargs="+", help="one .nii.gz per input channel")
    parser.add_argument("-o", "--output", default=None, help="output .nii.gz")
    parser.add_argument("--onnx", default=None, help="explicit .onnx (default: auto)")
    parser.add_argument("-p", "--precision", default=None, choices=["fp32", "fp16", "mixed"])
    parser.add_argument("--configuration", default="3d_fullres")
    parser.add_argument("--full_image", action="store_true",
                        help="one forward pass over the whole volume (needs a --dynamic_spatial export)")
    parser.add_argument("--pad_to_multiple", nargs="+", type=int, default=None,
                        help="full image padding, per axis (default: the plans' total stride)")
    parser.add_argument("--tile_step_size", type=float, default=0.5)
    parser.add_argument("--no_gaussian", action="store_true")
    return parser.parse_args(argv)


def main(args):
    segmenter = OnnxSegmenter(
        args.model_dir,
        onnx_path=args.onnx,
        configuration=args.configuration,
        precision=args.precision,
        tile_step_size=args.tile_step_size,
        use_gaussian=not args.no_gaussian,
        full_image=args.full_image,
        pad_to_multiple=args.pad_to_multiple,
    )
    seg = segmenter.predict(args.images, args.output)
    print(f"segmentation {seg.shape}, labels {np.unique(seg).tolist()}")
    return seg


if __name__ == "__main__":
    main(get_args())

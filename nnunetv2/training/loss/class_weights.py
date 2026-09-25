import json
import os
from typing import Dict, List, Sequence, Tuple, Union

import torch

# key of the (optional) class weights in the plans file, plans-wide and/or per configuration
CLASS_WEIGHTS_KEY = "class_weights"
# named weight sets live here, in the preprocessed dataset folder next to dataset.json; the
# weights a run actually used are written to the same filename in its fold folder
CLASS_WEIGHTS_FILENAME = "class_weights.json"


def load_named_class_weights(name: str, preprocessed_folder: str):
    """
    Look a plain name up in <preprocessed_folder>/class_weights.json, which holds named weight
    sets, e.g. {"ischemic_heavy": {"ischemic": 5}, "balanced": [1, 3, 1, 1, 2]}.
    """
    path = os.path.join(preprocessed_folder or "", CLASS_WEIGHTS_FILENAME)
    if not os.path.isfile(path):
        raise ValueError(
            f"--class_weights '{name}' is read as the name of a weight set, which requires "
            f"{path} to exist. Create it as a dict of named weight sets, or pass a json "
            f"dict/list, a json file path, or name=weight pairs instead."
        )
    with open(path) as f:
        sets = json.load(f)
    if not isinstance(sets, dict):
        raise ValueError(f"{path} must hold a dict of named weight sets, got {type(sets).__name__}")
    if name not in sets:
        raise ValueError(
            f"--class_weights '{name}' is not in {path}. Available: {sorted(sets)}"
        )
    chosen = sets[name]
    if not isinstance(chosen, (dict, list)):
        raise ValueError(
            f"entry '{name}' of {path} must be a dict of class weights or a list with one "
            f"weight per class, got {type(chosen).__name__}"
        )
    print(f"using class weight set '{name}' from {path}: {chosen}")
    return chosen


def parse_class_weights_arg(
    value: Union[str, None], preprocessed_folder: str = None
) -> Union[Dict[str, float], List[float], None]:
    """
    Turn --class_weights into the same dict/list resolve_class_weights() takes from the plans.
    Accepted, in this order:
      - path to a .json file holding a dict or a list
      - a json string:  '{"ischemic": 3, "csf": 1.5}'  or  '[1, 3, 1.5, 1, 1]'
      - a shell-friendly list:  'ischemic=3,csf=1.5'
      - a plain name, looked up in <preprocessed_folder>/class_weights.json
    """
    if value is None or str(value).strip() == "":
        return None
    value = str(value).strip()

    if os.path.isfile(value):
        with open(value) as f:
            parsed = json.load(f)
        if not isinstance(parsed, (dict, list)):
            raise ValueError(
                f"--class_weights file {value} must hold a dict or a list, got "
                f"{type(parsed).__name__}"
            )
        return parsed

    if value[0] in "{[":
        try:
            return json.loads(value)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"--class_weights looks like json but does not parse ({e}). Mind the shell: "
                f"wrap it in single quotes, e.g. --class_weights \'{{\"ischemic\": 3}}\'"
            )

    if "=" in value:
        weights = {}
        for item in value.split(","):
            if item.strip() == "":
                continue
            if item.count("=") != 1:
                raise ValueError(f"--class_weights: cannot read '{item}', expected name=weight")
            name, weight = item.split("=")
            weights[name.strip()] = float(weight)
        return weights

    return load_named_class_weights(value, preprocessed_folder)


def _normalize_region(value) -> Tuple[int, ...]:
    """A region is a list in json and a tuple in the LabelManager - compare them as tuples."""
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    return (int(value),)


def output_channel_names(label_manager, dataset_json: dict) -> List[str]:
    """
    The name of every channel the network predicts, in order: the labels of dataset.json for
    regular training, its regions for region-based training. Used to report and to look up
    the weights given in the plans file.
    """
    labels = dataset_json.get("labels", {})
    names = []
    if label_manager.has_regions:
        for region in label_manager.foreground_regions:
            match = [
                k
                for k, v in labels.items()
                if _normalize_region(v) == _normalize_region(region)
            ]
            names.append(match[0] if match else str(tuple(region)))
    else:
        for label in label_manager.all_labels:
            match = [
                k
                for k, v in labels.items()
                if not isinstance(v, (list, tuple)) and int(v) == int(label)
            ]
            names.append(match[0] if match else str(label))
    return names


def merge_class_weights(plans_manager, configuration_manager):
    """
    The class weights of the plans file: the configuration-specific entry overrides the
    plans-wide one (per class if both are dicts). None if neither defines any.
    """
    plans_wide = plans_manager.class_weights
    per_config = configuration_manager.class_weights
    if isinstance(plans_wide, dict) and isinstance(per_config, dict):
        return {**plans_wide, **per_config}
    return per_config if per_config is not None else plans_wide


def resolve_class_weights(
    weights: Union[Dict[str, float], Sequence[float], None],
    label_manager,
    dataset_json: dict,
    device: torch.device = None,
    source: str = "'class_weights' in the plans file",
) -> Union[torch.Tensor, None]:
    """
    Turn a class_weights entry into one weight per output channel of the network. Returns None
    when nothing asked for weighting, in which case the loss is built exactly as stock nnU-Net
    does. `source` only names the origin (plans or --class_weights) in error messages.

    The entry is either
      - a dict keyed by the label names of dataset.json, e.g. {"artery": 3, "vein": 1.5};
        classes that are not mentioned get weight 1.0. For regular (non-region) training the
        label *values* work as keys too, e.g. {"1": 3, "2": 1.5}
      - or a list with one weight per output channel, in the order of dataset.json's labels
        (background first) / regions
    """
    if weights is None:
        return None

    names = output_channel_names(label_manager, dataset_json)
    num_channels = len(names)

    if isinstance(weights, dict):
        if len(weights) == 0:
            return None
        # a label value is a valid key for regular training: build the lookup for both
        aliases = {str(n).lower(): i for i, n in enumerate(names)}
        if not label_manager.has_regions:
            for i, label in enumerate(label_manager.all_labels):
                aliases.setdefault(str(int(label)), i)
        resolved = [1.0] * num_channels
        for key, value in weights.items():
            index = aliases.get(str(key).lower())
            if index is None:
                raise ValueError(
                    f"{source} has an entry for {key!r}, which is not a class of this "
                    f"dataset. Use the label names of dataset.json "
                    f"({names})"
                    + (
                        ""
                        if label_manager.has_regions
                        else f" or their values ({[int(i) for i in label_manager.all_labels]})"
                    )
                )
            resolved[index] = float(value)
    elif isinstance(weights, (list, tuple)):
        if len(weights) != num_channels:
            raise ValueError(
                f"{source} has {len(weights)} weights, but the "
                f"network predicts {num_channels} class(es): {names}. Give one weight per "
                f"class (background first) or use a dict keyed by label name"
            )
        resolved = [float(w) for w in weights]
    else:
        raise ValueError(
            f"{source} must be a dict keyed by label name or a list with one weight per "
            f"class, got {type(weights).__name__}"
        )

    for name, weight in zip(names, resolved):
        if weight < 0 or weight != weight or weight == float("inf"):
            raise ValueError(
                f"{source} gives class {name!r} a weight of {weight}; weights must be finite "
                f"and >= 0 (0 drops the class)"
            )
    if sum(resolved) <= 0:
        raise ValueError(
            f"{source} sets every class weight to 0, which leaves nothing to train on"
        )

    return torch.tensor(resolved, dtype=torch.float32, device=device)

from typing import Dict, Union
from warnings import warn

Number = Union[int, float, None]

# the phases of the lr schedule, in the order they are run. 'poly' is nnU-Net's original
# (near-)linearly decreasing lr; it and 'cosine_annealing' are alternative decay phases
PHASES = ("warmup", "poly", "cosine_annealing", "plateau")
DECAY_PHASES = ("poly", "cosine_annealing")
# keys recognized in the plans 'optimizer' block
PHASE_KEYS = {p: f"{p}_epochs" for p in PHASES}
OPTIMIZER_KEYS = (
    "name",
    "initial_lr",
    "weight_decay",
    "momentum",
    "nesterov",
    "poly_exponent",
) + tuple(PHASE_KEYS.values())
# alternative key names, for plans that spell things out differently
KEY_ALIASES = {
    "linear_decay_epochs": "poly_epochs",
    "linear_epochs": "poly_epochs",
    "poly_lr_epochs": "poly_epochs",
    "linear_decay_exponent": "poly_exponent",
    "optimizer": "name",
    "optimizer_name": "name",
    "type": "name",
}
# which optimizers the 'name' key can ask for, lowercased -> as spelled in torch.optim
SUPPORTED_OPTIMIZERS = {"adamw": "AdamW", "sgd": "SGD"}
DEFAULT_OPTIMIZER = "AdamW"
# nnU-Net's SGD settings, used when 'name' is SGD and the plans say nothing else
DEFAULT_MOMENTUM = 0.99
DEFAULT_NESTEROV = True
# nnU-Net's PolyLRScheduler default: (1 - epoch / max_epochs) ** 0.9. 1.0 is a straight line
DEFAULT_POLY_EXPONENT = 0.9
# how the epochs are split when the plans file says nothing
DEFAULT_FRACTIONS = {"warmup": 0.05, "poly": 0.75, "cosine_annealing": 0.75, "plateau": 0.20}
# phases that absorb epochs first when the requested lengths do not add up to num_epochs
ABSORB_PRIORITY = ("cosine_annealing", "poly", "plateau", "warmup")


def optimizer_settings_from_plans(plans_manager, configuration_manager) -> dict:
    """
    The 'optimizer' block of the plans file, with the configuration-specific keys overriding
    the plans-wide ones. Unknown keys are warned about and kept (a subclass may use them).
    """
    settings = {**plans_manager.optimizer, **configuration_manager.optimizer}
    settings = {KEY_ALIASES.get(k, k): v for k, v in settings.items()}
    if "name" in settings:
        name = str(settings["name"]).lower()
        if name not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"the 'optimizer' block of the plans file asks for optimizer "
                f"{settings['name']!r}, which is not supported. Pick one of "
                f"{sorted(SUPPORTED_OPTIMIZERS.values())}"
            )
        settings["name"] = SUPPORTED_OPTIMIZERS[name]
    unknown = [k for k in settings if k not in OPTIMIZER_KEYS]
    if unknown:
        warn(
            f"unknown key(s) {unknown} in the 'optimizer' block of the plans file. "
            f"Recognized keys are {list(OPTIMIZER_KEYS)}"
        )
    return settings


def _as_epochs(name: str, value: Number, num_epochs: int) -> Union[int, None]:
    """
    A phase length may be given as a number of epochs (an int, e.g. 100), as a fraction of
    the total number of epochs (a float <= 1.0, e.g. 0.1 for 10% and 1.0 for the whole run)
    or as 0 to switch the phase off. None means 'not specified', i.e. let the remaining
    epochs decide.
    """
    if value is None:
        return None
    is_fraction = isinstance(value, float) and value <= 1.0
    value = float(value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    if value == 0:
        return 0
    if value < 1 or is_fraction:
        # fraction of the total. An explicitly requested phase never rounds away to nothing
        return max(1, int(round(value * num_epochs)))
    return int(round(value))


def resolve_lr_schedule_epochs(
    num_epochs: int,
    warmup_epochs: Number = None,
    poly_epochs: Number = None,
    cosine_annealing_epochs: Number = None,
    plateau_epochs: Number = None,
) -> Dict[str, int]:
    """
    Turn the plans 'optimizer' settings into the length of each phase of the lr schedule
    (warmup, poly decay, cosine annealing, plateau), always summing to num_epochs. A phase of
    length 0 is not run and its epochs go to the other phases; phases that are not specified
    take whatever is left over, split in the default 5% / 75% / 20% proportion.

    poly is the opt-in phase: it stays 0 unless asked for, and asking for it switches the
    default cosine annealing off (specify both to run both). All phases 0 means training at a
    constant initial_lr.
    """
    num_epochs = max(1, int(num_epochs))
    given = {
        "warmup": warmup_epochs,
        "poly": poly_epochs,
        "cosine_annealing": cosine_annealing_epochs,
        "plateau": plateau_epochs,
    }
    if all(v is None for v in given.values()):
        return _default_split(num_epochs)

    resolved: Dict[str, Union[int, None]] = {
        p: _as_epochs(PHASE_KEYS[p], given[p], num_epochs) for p in PHASES
    }

    if resolved["poly"] is None:
        # nnU-Net's linearly decreasing lr is only run when the plans ask for it
        resolved["poly"] = 0
    elif resolved["poly"] > 0 and resolved["cosine_annealing"] is None:
        # a requested poly decay replaces the cosine annealing rather than being appended to
        # it (a plans file that wants both says so explicitly)
        resolved["cosine_annealing"] = 0

    # phases without a requested length share what the requested ones leave over
    unspecified = [p for p in PHASES if resolved[p] is None]
    if unspecified:
        leftover = max(0, num_epochs - sum(resolved[p] for p in PHASES if resolved[p] is not None))
        weight_sum = sum(DEFAULT_FRACTIONS[p] for p in unspecified)
        for p in unspecified:
            resolved[p] = int(round(leftover * DEFAULT_FRACTIONS[p] / weight_sum))

    return _balance(resolved, num_epochs, unspecified)


def _default_split(num_epochs: int) -> Dict[str, int]:
    """5% linear warmup, 75% cosine annealing, 20% constant low-lr plateau, no poly decay."""
    warmup = max(1, round(DEFAULT_FRACTIONS["warmup"] * num_epochs))
    plateau = max(1, round(DEFAULT_FRACTIONS["plateau"] * num_epochs))
    cosine = num_epochs - warmup - plateau
    if cosine < 1:
        # very short runs (smoke tests, debugging) cannot fit three phases. Give up the
        # plateau first and the warmup second, rather than building a phase of length
        # <= 0 (CosineAnnealingLR divides by T_max, SequentialLR needs increasing milestones)
        plateau = max(0, num_epochs - warmup - 1)
        cosine = num_epochs - warmup - plateau
        if cosine < 1:
            warmup, plateau, cosine = 0, 0, num_epochs
    return {"warmup": warmup, "poly": 0, "cosine_annealing": cosine, "plateau": plateau}


def _balance(
    resolved: Dict[str, int], num_epochs: int, unspecified: list
) -> Dict[str, int]:
    """
    Make the phase lengths add up to exactly num_epochs: spare epochs go to the first phase
    that was not explicitly requested (the decay phases first, warmup last), and if the
    requested phases are longer than the run, the longest of them is shrunk one epoch at a
    time - so a short, explicitly requested warmup keeps its length.
    """
    absorb = [p for p in ABSORB_PRIORITY if p in unspecified and resolved[p] > 0]
    absorb += [p for p in ABSORB_PRIORITY if p not in absorb and resolved[p] > 0]

    diff = num_epochs - sum(resolved.values())
    if diff > 0 and absorb:
        resolved[absorb[0]] += diff
    while sum(resolved.values()) > num_epochs:
        # shrink the longest phase that still has an epoch to give, never below 1
        shrinkable = [p for p in absorb if resolved[p] > 1]
        if not shrinkable:
            break
        resolved[max(shrinkable, key=lambda p: resolved[p])] -= 1
    while sum(resolved.values()) > num_epochs:
        # more phases requested than there are epochs: drop them, plateau first
        for p in ("plateau", "warmup", "cosine_annealing", "poly"):
            if resolved[p] > 0:
                resolved[p] = 0
                break

    return {p: int(resolved[p]) for p in PHASES}

import importlib
import pkgutil

from batchgenerators.utilities.file_and_folder_operations import *


def recursive_find_python_class(folder: str, class_name: str, current_module: str,
                                _import_errors: list = None):
    """
    Walk `folder` and import every module in it (recursing into packages) until a module that
    defines `class_name` is found.

    Modules that cannot be imported are skipped instead of taking the whole search down with
    them: this tree holds optional model wrappers (SAM-Med3D, MedSAM2, MedNeXt, Merlin, ...)
    whose vendored code or extra dependencies are not always installed, and a missing one used
    to make *every* trainer unfindable - including trainers that import perfectly fine. What
    was skipped is reported, so a typo in the trainer you actually asked for is still visible.
    """
    top_level = _import_errors is None
    import_errors = [] if top_level else _import_errors
    tr = None

    for importer, modname, ispkg in pkgutil.iter_modules([folder]):
        if not ispkg:
            full_name = current_module + "." + modname
            try:
                m = importlib.import_module(full_name)
            except Exception as e:
                #broken/optional module: remember it and keep looking
                import_errors.append((full_name, f'{type(e).__name__}: {e}'))
                continue
            if hasattr(m, class_name):
                tr = getattr(m, class_name)
                break

    if tr is None:
        for importer, modname, ispkg in pkgutil.iter_modules([folder]):
            if ispkg:
                next_current_module = current_module + "." + modname
                tr = recursive_find_python_class(join(folder, modname), class_name,
                                                 current_module=next_current_module,
                                                 _import_errors=import_errors)
            if tr is not None:
                break

    if top_level and import_errors:
        print(f'recursive_find_python_class: skipped {len(import_errors)} module(s) that failed '
              f'to import while looking for {class_name}:')
        for full_name, err in import_errors:
            print(f'   {full_name}: {err}')
        if tr is None:
            print(f'{class_name} was not found. If it should live in one of the modules above, '
                  f'fix that import (missing vendored code or an uninstalled dependency).')

    return tr

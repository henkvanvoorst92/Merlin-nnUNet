
import os
import re
import itertools
import multiprocessing as mp
import pandas as pd
import ast
import numpy as np
import torch
from nnunetv2.my_utils.utils import init_args, update_args_with_yaml, load_yaml_config
from nnunetv2.my_utils.utils import image_or_path_load, load_segmentation_model, chunk_ids, assign_job_numbers, \
    create_input_file, fetch_IDs, nnunet_input_output_files_list

#torch.serialization.add_safe_globals([np._core.multiarray.scalar])
DEFAULT_CHECKPOINT = 'checkpoint_best.pth'


def checkpoint_tag(checkpoint_name):
    """'checkpoint_best_ischemic.pth' -> 'best_ischemic', what the output folder is named after."""
    tag = os.path.basename(checkpoint_name)
    if tag.endswith('.pth'):
        tag = tag[:-len('.pth')]
    if tag.startswith('checkpoint_'):
        tag = tag[len('checkpoint_'):]
    return tag


def normalize_checkpoint_name(name):
    """Accept 'best', 'best.pth' or 'checkpoint_best.pth', always return the filename."""
    name = str(name).strip()
    if not name.endswith('.pth'):
        name = name + '.pth'
    if not name.startswith('checkpoint_'):
        name = 'checkpoint_' + name
    return name


def fold_dirs(model_dir, fold):
    """The fold_X folders an inference run with `fold` reads from."""
    if isinstance(fold, int):
        folds = [fold]
    elif isinstance(fold, (tuple, list)):
        folds = list(fold)
    else:  # 'all'
        folds = [fold]
    return [os.path.join(model_dir, 'fold_{}'.format(f)) for f in folds]


def training_finished(model_dir, fold):
    """
    A training counts as finished once nnU-Net has written the validation folder of every
    fold we want to run inference with. Unfinished trainings are skipped so that a half
    trained checkpoint does not quietly end up in the comparison.
    """
    return all(os.path.isdir(os.path.join(d, 'validation')) for d in fold_dirs(model_dir, fold))


def checkpoints_present(model_dir, fold):
    """The checkpoint_*.pth files that all requested folds of this model have in common."""
    shared = None
    for d in fold_dirs(model_dir, fold):
        here = set()
        if os.path.isdir(d):
            here = {f for f in os.listdir(d)
                    if f.startswith('checkpoint_') and f.endswith('.pth')}
        shared = here if shared is None else (shared & here)
    return shared or set()


def resolve_checkpoints(args, model_dir, fold):
    """
    The checkpoints to run this model with, as (checkpoint_name, output_folder_suffix) pairs.

      checkpoints: all                      -> every checkpoint the model actually has
      checkpoints: ['best', 'lowest_loss']  -> those, silently skipping ones it does not have
      no 'checkpoints' key                  -> the single checkpoint_name (default
                                               checkpoint_best.pth) and the output folder is
                                               named exactly as it was before, so existing
                                               yml files keep writing where they always did
    """
    requested = getattr(args, 'checkpoints', None)
    if requested is None or requested == '' or requested == []:
        return [(getattr(args, 'checkpoint_name', DEFAULT_CHECKPOINT), '')]

    present = checkpoints_present(model_dir, fold)
    if isinstance(requested, str) and requested.lower() in ('all', 'auto'):
        names = sorted(present)
    else:
        if isinstance(requested, str):
            requested = [r for r in requested.split(',') if r.strip() != '']
        names = []
        for name in requested:
            name = normalize_checkpoint_name(name)
            if name not in present:
                print('  {} does not have {}, skipping it'.format(os.path.basename(model_dir), name))
                continue
            if name not in names:
                names.append(name)
    return [(n, '_' + checkpoint_tag(n)) for n in names]


def segmentation_worker(inputs):

    for inpt in inputs:
        yml_file, input_files_or_dir, output_files_or_dir, model_dir, gpu_id, save_probabilities, fold, use_monai_inferers, checkpoint_name = inpt

        print('Model running:', model_dir, 'checkpoint:', checkpoint_name)

        args = update_args_with_yaml(None, load_yaml_config(yml_file))

        if isinstance(gpu_id, int):
            gpu_id = torch.device('cuda', gpu_id)

        if fold is None:
            fold = ast.literal_eval((args.fold))

        # the checkpoint comes with the job, not from the yml: one yml can ask for several
        # checkpoints of the same model, each writing to its own output folder
        nnunet_predictor = load_segmentation_model(model_dir, fold,
                                                    tile_step_size=args.tile_step_size,
                                                    checkpoint_name=checkpoint_name,
                                                    gpu_id=gpu_id)

        nnunet_predictor.use_monai_inferers = use_monai_inferers

        #try:
        nnunet_predictor.predict_from_files(input_files_or_dir,
                                                output_files_or_dir,
                                                save_probabilities=save_probabilities,
                                                overwrite=args.overwrite,
                                                num_processes_preprocessing=1,
                                                num_processes_segmentation_export=1,
                                                folder_with_segs_from_prev_stage=None,
                                                num_parts=1,
                                                part_id=0)
        # except:
        #     print(f"Error during segmentation with model {model_dir} on files {input_files_or_dir}. Skipping.")
        #     continue


def main_segmentation_processor(job_inputs, n_procs=1):

    if n_procs>1:
        mp.set_start_method("spawn", force=True)
        procs = []
        for inputs in job_inputs:
            p = mp.Process(target=segmentation_worker, args=(inputs,))
            p.daemon = False   # <— make sure it can spawn its own children
            p.start()
            procs.append(p)

        for p in procs:
            p.join()
    else:
        # If only one job, run it directly
        segmentation_worker(job_inputs)


if __name__ == "__main__":
    args = init_args()
    args = update_args_with_yaml(args, load_yaml_config(args.yml_args))
    addname = '_'+args.addname if hasattr(args, 'addname') else ''

    """
    args should contain:
    model_dir: root dir where models are
    models: paths to separate models
    fold: fold to use for inference (0,1,2) or all or (0,1,2,3,4)
    tile_step_size: overlap (default 0.5)
    resolution: 'full_res' etc

    dir_out: output directory --> also dir in
    gpus: list of gpu ids that are available
    n_jobs: number of jobs to run in parallel (across gpus)

    """
    if hasattr(args, 'input_file'):
        input_file = os.path.join(args.p_out, args.input_file) if os.sep not in args.input_file else args.input_file
    else:
        input_file = ''

    if hasattr(args, 'image_folders'):
        image_dirs = args.image_folders
    elif hasattr(args, 'image_dir'):
        image_dirs = [args.image_dir]
    elif hasattr(args, 'image_type'):
        image_dirs = [args.image_type]
        args.image_dir = args.image_type

    ID_incl = args.ID_incl if hasattr(args, 'ID_incl') else None
    if os.path.exists(input_file):
        df = pd.read_excel(input_file, index_col=0)
    else:
        df = create_input_file(args,
                               image_dirs=image_dirs,
                               input_file=input_file,
                               ID_splitter=args.ID_splitter if hasattr(args, 'ID_splitter') else '_',
                               ID_incl=ID_incl
                               )

    if args.job is not None:
        #slice the part of the IDs out that represent the job
        job = ast.literal_eval(args.job)
        df = df[np.isin(df['job'], job)]
    IDs = df.index.astype(str).tolist()
    if ID_incl is not None:
        IDs = [ID for ID in IDs if ID in ID_incl]

    fold_cfg = ast.literal_eval(args.fold)
    require_finished = getattr(args, 'require_finished_training', True)

    # one run per (model, checkpoint): with 'checkpoints: all' in the yml every checkpoint of
    # every finished model gets its own output folder
    runs = []
    for model, channels in args.models.items():
        model_dir = os.path.join(args.model_dir, model)
        if not os.path.isdir(model_dir):
            print('SKIP {}: no such model folder'.format(model))
            continue
        if require_finished and not training_finished(model_dir, fold_cfg):
            print('SKIP {}: training not finished (no validation folder for fold {})'.format(
                model, fold_cfg))
            continue
        checkpoints = resolve_checkpoints(args, model_dir, fold_cfg)
        if len(checkpoints) == 0:
            print('SKIP {}: none of the requested checkpoints are there'.format(model))
            continue
        for checkpoint_name, ckpt_suffix in checkpoints:
            runs.append((model, channels, model_dir, checkpoint_name, ckpt_suffix))

    if len(runs) == 0:
        print('Nothing to do: no model/checkpoint combination left after the checks above')
        raise SystemExit(0)

    #if to many models are used reduce the size of the total jobs (otherwise processing goes x len models)
    #this distributes multiple jobs within a gpu
    if args.n_jobs < len(runs):
        n_jobs = 1
    else:
        n_jobs = args.n_jobs // len(runs)
    ID_chunks = chunk_ids(IDs, n_jobs)

    gpu_cycle = itertools.cycle(args.gpus)
    job_inputs = []
    pp_jobs = []
    print('\n{} model/checkpoint combinations to run for {} IDs'.format(len(runs), len(IDs)))
    for model, channels, model_dir, checkpoint_name, ckpt_suffix in runs:
        addname = '_' + args.addname if hasattr(args, 'addname') else ''
        plansname = model.split('__')[1]

        m = os.path.basename(model_dir)
        if 'MynnUNetTrainer' in m:
            name = m.split('MynnUNetTrainer')[1].split('__')[0]#.replace('__','')
            addname = name+addname
            if addname and addname[0] != '_':
                addname = '_'+addname

        if plansname=='nnUNetPlans':
            addname = '_org' + addname
        elif 'ResEnc' in plansname:
            name = '_'+plansname.replace('nnUNet','').replace('Plans','').replace('UNet','')
            addname = name + addname

        # an empty addname in the yml used to leave a dangling '_' in the folder name
        addname = re.sub('_+', '_', addname).rstrip('_')

        subdir_out = '{}_{}{}{}'.format(args.image_dir, model.split(os.sep)[0], addname, ckpt_suffix)
        print('{} + {} -> {}'.format(m, checkpoint_name, subdir_out))
        for job in range(n_jobs):
            gpu_id = next(gpu_cycle)
            save_probabilities, fold = False, None
            ID_selection = ID_chunks[job]
            dir_in = os.path.join(args.p_out, args.image_dir)
            dir_out = os.path.join(args.p_out, subdir_out)
            if isinstance(fold_cfg, int):
                # a single fold predicts with that fold only, but the segmentations go
                # straight into the output folder - no fold_X subfolder
                save_probabilities = True
                fold = fold_cfg
            # a single fold writes the npz probability maps by default, which gets expensive
            # once a yml runs many checkpoints. 'save_probabilities: false' turns it off
            if hasattr(args, 'save_probabilities'):
                save_probabilities = bool(args.save_probabilities)

            print(dir_in, dir_out)
            files_in, files_out = nnunet_input_output_files_list(ID_selection,
                                                                 channels,
                                                                 dir_in,
                                                                 dir_out,
                                                                 overwrite=args.overwrite,
                                                                 ID_splitter=args.ID_splitter if hasattr(args, 'ID_splitter') else '_'
                                                                 )
            print('Files in and out examples',files_in[:3], files_out[:3])

            if len(files_in) == 0:
                print(f"No files to segment for {model} in job {job}. Skipping.")
                continue
            else:
                # only now, so that a run with nothing to do does not litter the data folder
                # with empty output directories
                os.makedirs(dir_out, exist_ok=True)
                inp = (args.yml_args, files_in, files_out, model_dir, gpu_id, save_probabilities, fold,
                       args.use_monai_inferers, checkpoint_name)
                job_inputs.append(inp)

    if len(job_inputs) > 0:
        #print('Starting multiprocessing with {} jobs'.format(len(job_inputs)))
        main_segmentation_processor(job_inputs,  n_procs=1)


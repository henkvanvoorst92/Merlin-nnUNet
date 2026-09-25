import numpy as np
import torch
from threadpoolctl import threadpool_limits

# from nnunetv2.training.dataloading.base_data_loader import nnUNetDataLoaderBase
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
from typing import Union, List, Tuple
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader


class nnUNetDataLoader3D_channel_sampler(nnUNetDataLoader):
    def __init__(
        self,
        data: nnUNetDataset,
        batch_size: int,
        patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
        final_patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
        label_manager,  #: LabelManager
        oversample_foreground_percent: float = 0.0,
        sampling_probabilities: Union[List[int], Tuple[int, ...], np.ndarray] = None,
        pad_sides: Union[List[int], Tuple[int, ...], np.ndarray] = None,
        probabilistic_oversampling: bool = False,
        transforms=None,
        multichannel_val_loader=False,
        img_gt_sampling_strategy=(False, False, False, None, None, None),
    ):

        super().__init__(
            data=data,
            batch_size=batch_size,
            patch_size=patch_size,
            final_patch_size=final_patch_size,
            label_manager=label_manager,
            oversample_foreground_percent=oversample_foreground_percent,
            sampling_probabilities=sampling_probabilities,
            pad_sides=pad_sides,
            probabilistic_oversampling=probabilistic_oversampling,
            transforms=transforms,
        )

        self.img_gt_sampling_strategy = img_gt_sampling_strategy
        (
            self.random_gt_sampling,
            self.random_img_sampling,
            self.random_gt_img_sampling,
            self.ix_seg,
            self.ix_img,
            self.possible_channels,
        ) = img_gt_sampling_strategy
        # self.random_gt_sampling: samples ground truth from channel
        # self.random_img_sampling: samples image from channel
        # self.random_gt_img_sampling: samples both image and ground truth from channel with same index!
        # self.ix_seg and self.ix_img: index of the segmentation and image channel if predifined (overrules random sampling)
        # self.possible_channels: list of possible channels to sample from, if None all channels are used
        self.multichannel_val_loader = multichannel_val_loader  # True if validation should be performed on all channels per ID

        self.data_shape, self.seg_shape = self.my_determine_shapes()

    # changed because shape should be different
    def my_determine_shapes(self):

        example = self._data.load_case(self.indices[0])
        if len(example) == 3:
            data, seg, properties = example
        elif len(example) == 4:
            data, seg, seg_prev, properties = (
                example  # load_case returns (data, seg, seg_prev, properties)
            )

        # num_color_channels: input channels the network sees
        # n_sampled: how many (image, gt) pairs one case yields, i.e. how many channels are sampled
        if self.random_gt_sampling:
            # the image is the same for every rater, so all of its channels stay as input
            num_color_channels = data.shape[0]  # only for multichannel training
            n_sampled = seg.shape[0]
        elif self.random_img_sampling or self.random_gt_img_sampling:
            num_color_channels = 1
            n_sampled = data.shape[0]
        else:
            # only ix_seg / ix_img given: a single fixed channel, no sampling
            num_color_channels = 1 if self.ix_img is not None else data.shape[0]
            n_sampled = 1
        if self.possible_channels is not None and (
            self.random_gt_sampling
            or self.random_img_sampling
            or self.random_gt_img_sampling
        ):
            # possible_channels restricts what the random sampling may pick. With a fixed
            # ix_seg / ix_img there is nothing to pick, so one row per case is enough
            n_sampled = len(self.possible_channels)

        if self.multichannel_val_loader:
            # stack all sampled channels in the batch dim for validation of all channels w gt.
            # data and seg must get the same number of rows, the number of *sampled* channels -
            # using data.shape[0] for one and seg.shape[0] for the other breaks as soon as the
            # image and the ground truth do not have the same number of channels
            n_rows = self.batch_size * n_sampled
        else:
            n_rows = self.batch_size
        data_shape = (n_rows, num_color_channels, *self.patch_size)
        seg_shape = (n_rows, 1, *self.patch_size)

        return data_shape, seg_shape

    def apply_transforms(self, data_all, seg_all, n_rows: int = None):
        """nnU-Net v2 applies the augmentations inside the data loader, one batch entry at a
        time. n_rows defaults to every row that was filled (not just self.batch_size, which is
        wrong whenever one case contributes several rows, as in the multichannel val loader)."""
        if self.transforms is None:
            return data_all, seg_all
        n_rows = data_all.shape[0] if n_rows is None else n_rows
        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                data_all = torch.from_numpy(data_all).float()
                seg_all = torch.from_numpy(seg_all).to(torch.int16)
                images = []
                segs = []
                for b in range(n_rows):
                    tmp = self.transforms(
                        **{"image": data_all[b], "segmentation": seg_all[b]}
                    )
                    images.append(tmp["image"])
                    segs.append(tmp["segmentation"])
                data_all = torch.stack(images)
                if isinstance(segs[0], list):
                    # deep supervision: one target per resolution
                    seg_all = [
                        torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))
                    ]
                else:
                    seg_all = torch.stack(segs)
                del segs, images
        return data_all, seg_all

    def raise_unpaired_channels(self, data, seg):
        raise ValueError(
            f"--random_gt_img_pair samples the same channel index from the image and from the "
            f"ground truth, so both need the same number of channels - but this case has "
            f"image {tuple(data.shape)} and segmentation {tuple(seg.shape)}. With one image "
            f"channel and several ground truth channels (raters), use --random_gt_sampling: it "
            f"keeps the image and samples one rater. With several image channels and one gt, use "
            f"--random_img_sampling. Restrict which channels are sampled with --possible_channels."
        )

    def multichannel_validation_batch(self, selected_keys):
        # implement loading of all channels in a batch for validation

        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        case_properties = []
        ix_count = 0
        new_selected_keys = []
        for j, i in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training, especially if many patches are empty
            # (Lung for example)
            force_fg = self.get_do_oversample(j)

            case = self._data.load_case(i)
            if len(case) == 3:
                data, seg, properties = case
            elif len(case) == 4:
                data, seg, __, properties = case

            # define what channels should be get
            d_chans = (
                np.arange(data.shape[0])
                if self.possible_channels is None
                else np.array(self.possible_channels)
            )
            s_chans = (
                np.arange(seg.shape[0])
                if self.possible_channels is None
                else np.array(self.possible_channels)
            )

            if self.random_gt_img_sampling:
                # data and seg channels (multiple image-gt pairs) are separate instances in batch
                # img and gt per channel below to eachother
                if seg.shape[0] != data.shape[0]:
                    self.raise_unpaired_channels(data, seg)
                data_lst = [data[i : i + 1] for i in d_chans]
                seg_lst = [seg[i : i + 1] for i in s_chans]
            elif self.random_gt_sampling:
                # random gt always same input img: the whole image (all of its channels, that is
                # what the network was built for), paired with each ground truth channel in turn
                data_lst = [data for i in s_chans]
                seg_lst = [seg[i : i + 1] for i in s_chans]
            elif self.random_img_sampling:
                # ranodm img always same gt
                data_lst = [data[i : i + 1] for i in d_chans]
                seg_lst = [seg[0:1] for i in d_chans]
            elif self.ix_seg is not None or self.ix_img is not None:
                # fixed channel index: one image/gt pair per case, no sampling
                data_lst = [
                    data[self.ix_img : self.ix_img + 1]
                    if self.ix_img is not None
                    else data
                ]
                ix_seg = self.ix_seg if self.ix_seg is not None else 0
                seg_lst = [seg[ix_seg : ix_seg + 1]]
            else:
                raise RuntimeError(
                    "multichannel_val_loader needs one of random_gt_sampling, "
                    "random_img_sampling, random_gt_img_pair, ix_seg or ix_img to know "
                    f"what to sample, got {self.img_gt_sampling_strategy}"
                )

            if len(data_lst) != len(seg_lst):
                raise ValueError(
                    "Number of data channels and segmentation channels do not match!",
                    len(data_lst),
                    len(seg_lst),
                )

            case_properties.append(properties)
            for k in range(len(data_lst)):
                data = data_lst[k]
                seg = seg_lst[k]
                # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
                # self._data.load_case(i) (see nnUNetDataset.load_case)
                shape = data.shape[1:]
                dim = len(shape)
                bbox_lbs, bbox_ubs = self.get_bbox(
                    shape, force_fg, properties["class_locations"]
                )

                # whoever wrote this knew what he was doing (hint: it was me). We first crop the data to the region of the
                # bbox that actually lies within the data. This will result in a smaller array which is then faster to pad.
                # valid_bbox is just the coord that lied within the data cube. It will be padded to match the patch size
                # later
                valid_bbox_lbs = np.clip(bbox_lbs, a_min=0, a_max=None)
                valid_bbox_ubs = np.minimum(shape, bbox_ubs)

                # At this point you might ask yourself why we would treat seg differently from seg_from_previous_stage.
                # Why not just concatenate them here and forget about the if statements? Well that's because segneeds to
                # be padded with -1 constant whereas seg_from_previous_stage needs to be padded with 0s (we could also
                # remove label -1 in the data augmentation but this way it is less error prone)
                this_slice = tuple(
                    [slice(0, data.shape[0])]
                    + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
                )
                data = data[this_slice]

                this_slice = tuple(
                    [slice(0, seg.shape[0])]
                    + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
                )
                seg = seg[this_slice]

                padding = [
                    (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                    for i in range(dim)
                ]
                padding = ((0, 0), *padding)

                data_all[ix_count] = np.pad(
                    data, padding, "constant", constant_values=0
                )
                seg_all[ix_count] = np.pad(seg, padding, "constant", constant_values=-1)
                new_selected_keys.append(i)
                ix_count += 1

        # outside the loop over selected_keys: every (case, channel) row has been filled by now
        data_all, seg_all = self.apply_transforms(data_all, seg_all, ix_count)

        return {
            "data": data_all,
            "target": seg_all,
            "properties": case_properties,
            "keys": np.array(new_selected_keys),
        }

    def multichannel_train_sampling(self, selected_keys):
        # preallocate memory for data and seg
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        case_properties = []

        for j, i in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training, especially if many patches are empty
            # (Lung for example)
            force_fg = self.get_do_oversample(j)

            case = self._data.load_case(i)
            if len(case) == 3:
                data, seg, properties = case
            elif len(case) == 4:
                data, seg, __, properties = case

            # sample index
            if len(data.shape) > 3 or len(seg.shape) > 3:
                ix_seg = None
                if self.random_gt_img_sampling:
                    if seg.shape[0] != data.shape[0]:
                        self.raise_unpaired_channels(data, seg)
                    # rand opt is indices to consider for sampling (can be restricted to not include all)
                    rand_opts = (
                        np.arange(data.shape[0])
                        if self.possible_channels is None
                        else np.array(self.possible_channels)
                    )
                    ix = np.random.choice(rand_opts)
                    ix_seg = ix if self.ix_seg is None else self.ix_seg
                    ix_img = ix if self.ix_img is None else self.ix_img
                    # fetch the right channel
                    seg = seg[ix_seg : ix_seg + 1]
                    data = data[ix_img : ix_img + 1]
                elif self.random_gt_sampling:
                    rand_opts = (
                        np.arange(seg.shape[0])
                        if self.possible_channels is None
                        else np.array(self.possible_channels)
                    )
                    ix = np.random.choice(rand_opts)
                    ix_seg = ix if self.ix_seg is None else self.ix_seg
                    # fetch the right channel
                    seg = seg[ix_seg : ix_seg + 1]
                elif self.random_img_sampling:
                    rand_opts = (
                        np.arange(data.shape[0])
                        if self.possible_channels is None
                        else np.array(self.possible_channels)
                    )
                    ix = np.random.choice(rand_opts)
                    ix_img = ix if self.ix_img is None else self.ix_img
                    data = data[ix_img : ix_img + 1]
                    # the gt is not sampled here, but seg_all holds one channel per batch
                    # entry, so the first one is the one being trained on
                    ix_seg = 0
                    seg = seg[0:1]
                else:
                    # no random sampling: ix_seg / ix_img pick one fixed channel, and seg_all
                    # holds a single ground truth channel per batch entry either way
                    ix_seg = self.ix_seg if self.ix_seg is not None else 0
                    seg = seg[ix_seg : ix_seg + 1]
                    if self.ix_img is not None:
                        data = data[self.ix_img : self.ix_img + 1]

                if ix_seg is not None:
                    # keep only the foreground coordinates of the ground truth channel that
                    # is actually being trained on, otherwise force_fg centers patches on
                    # voxels another rater annotated and the patch comes out empty. For a
                    # single-channel ground truth this filters nothing (all coordinates
                    # carry channel 0)
                    properties = properties.copy()  # don't know if this is required
                    # the inner dict is shared with the case properties (and, for datasets
                    # that cache them, with the next epoch), so replace it instead of writing
                    # the filtered coordinates into it
                    properties["class_locations"] = dict(properties["class_locations"])
                    # select the foreground coordinates available for sampling
                    coords = properties["class_locations"][1]
                    select_coords = coords[:, 0] == ix_seg
                    properties["class_locations"][1] = coords[select_coords]

            case_properties.append(properties)

            # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
            # self._data.load_case(i) (see nnUNetDataset.load_case)
            shape = data.shape[1:]
            dim = len(shape)
            bbox_lbs, bbox_ubs = self.get_bbox(
                shape, force_fg, properties["class_locations"]
            )

            # whoever wrote this knew what he was doing (hint: it was me). We first crop the data to the region of the
            # bbox that actually lies within the data. This will result in a smaller array which is then faster to pad.
            # valid_bbox is just the coord that lied within the data cube. It will be padded to match the patch size
            # later
            valid_bbox_lbs = np.clip(bbox_lbs, a_min=0, a_max=None)
            valid_bbox_ubs = np.minimum(shape, bbox_ubs)

            # At this point you might ask yourself why we would treat seg differently from seg_from_previous_stage.
            # Why not just concatenate them here and forget about the if statements? Well that's because segneeds to
            # be padded with -1 constant whereas seg_from_previous_stage needs to be padded with 0s (we could also
            # remove label -1 in the data augmentation but this way it is less error prone)
            this_slice = tuple(
                [slice(0, data.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            data = data[this_slice]

            this_slice = tuple(
                [slice(0, seg.shape[0])]
                + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)]
            )
            seg = seg[this_slice]

            padding = [
                (-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0))
                for i in range(dim)
            ]
            padding = ((0, 0), *padding)
            data_all[j] = np.pad(data, padding, "constant", constant_values=0)
            seg_all[j] = np.pad(seg, padding, "constant", constant_values=-1)

        # {'data': data_all, 'seg': seg_all, 'properties': case_properties, 'keys': selected_keys}
        data_all, seg_all = self.apply_transforms(data_all, seg_all, self.batch_size)

        return {"data": data_all, "target": seg_all, "keys": selected_keys}

    def generate_train_batch(self):
        selected_keys = self.get_indices()

        if self.multichannel_val_loader:
            output = self.multichannel_validation_batch(selected_keys)
        else:
            output = self.multichannel_train_sampling(selected_keys)

        return output


if __name__ == "__main__":
    folder = "/media/fabian/data/nnUNet_preprocessed/Dataset002_Heart/3d_fullres"
    ds = nnUNetDataset(folder, 0)  # this should not load the properties!
    # dl = nnUNetDataLoader3D(ds, 5, (16, 16, 16), (16, 16, 16), 0.33, None, None)
    a = next(dl)

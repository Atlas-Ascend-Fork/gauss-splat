# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Multi-scale training dataset for the FastGS resolution schedule
# (--res-schedule thirds/quarter_then_full/half_then_full/half/quarter).
# Subclasses the upstream datasets.colmap.Dataset; the upstream file stays untouched.
# scale=1 (the default) delegates to the upstream Dataset exactly.

import time
from typing import Any, Dict, Optional

import cv2
import imageio
import numpy as np
import torch

from datasets.colmap import Dataset, Parser


class MultiScaleDataset(Dataset):
    """Upstream Dataset subclass + per-scale downsampling (image/mask/K) with a preloaded cache.

    scale != 1 serves images from `_scaled_cache` built by `precompute_cache()`;
    intrinsics K are rescaled with the image so projections stay consistent, and
    patch_size is compensated by 1/scale to keep the effective field of view.
    """

    def __init__(
        self,
        parser: Parser,
        split: str = "train",
        patch_size: Optional[int] = None,
        load_depths: bool = False,
        scale: int = 1,
    ):
        super().__init__(parser, split=split, patch_size=patch_size, load_depths=load_depths)
        self.scale = int(scale)
        self._scaled_cache: Dict[int, Any] = {}

    def __getitem__(self, item: int) -> Dict[str, Any]:
        if self.scale == 1:
            return super().__getitem__(item)

        index = self.indices[item]
        camtoworlds = self.parser.camtoworlds[index]

        cached = self._scaled_cache.get(item)
        if cached is None:
            raise RuntimeError(
                f"Dataset scale={self.scale} cache is not built; "
                "call precompute_cache() before creating the DataLoader."
            )
        image, kmat, mask = cached
        kmat = kmat.copy()

        if self.patch_size is not None:
            image, kmat, mask = self._crop_patch(image, kmat, mask)

        data = {
            "K": torch.from_numpy(kmat).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image": torch.from_numpy(image),  # keep uint8; convert on device
            "image_id": item,  # the index of the image in the dataset
        }
        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()

        if self.load_depths:
            data.update(self._load_depth_data(index, camtoworlds, kmat, image))

        return data

    def precompute_cache(self) -> float:
        """Pre-load, undistort and resize every training image for this scale."""
        if self.scale == 1:
            return 0.0
        start = time.time()
        self._scaled_cache = {
            item: self._load_image_and_kmat(item, self.scale)
            for item in range(len(self))
        }
        return time.time() - start

    def _load_image_and_kmat(self, item: int, scale: int):
        index = self.indices[item]
        image = imageio.imread(self.parser.image_paths[index])[..., :3]
        camera_id = self.parser.camera_ids[index]
        kmat = self.parser.Ks_dict[camera_id].copy()  # undistorted K
        params = self.parser.params_dict[camera_id]
        mask = self.parser.mask_dict[camera_id]

        if len(params) > 0:
            # Images are distorted. Undistort them.
            mapx, mapy = (
                self.parser.mapx_dict[camera_id],
                self.parser.mapy_dict[camera_id],
            )
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            x, y, w, h = self.parser.roi_undist_dict[camera_id]
            image = image[y:y + h, x:x + w]
            if mask is not None:
                mask = mask[y:y + h, x:x + w]

        if scale != 1:
            height, width = image.shape[:2]
            new_height = max(1, height // scale)
            new_width = max(1, width // scale)
            image = cv2.resize(
                image, (new_width, new_height), interpolation=cv2.INTER_AREA
            )
            if mask is not None:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (new_width, new_height),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            kmat[0, :] *= new_width / width
            kmat[1, :] *= new_height / height
        return image, kmat, mask

    def _crop_patch(self, image, kmat, mask):
        # Keep the same effective field of view as full-res crop -> downsample.
        patch_size = max(1, int(round(self.patch_size / self.scale)))
        h, w = image.shape[:2]
        x = np.random.randint(0, max(w - patch_size + 1, 1))
        y = np.random.randint(0, max(h - patch_size + 1, 1))
        image = image[y:y + patch_size, x:x + patch_size]
        if mask is not None:
            mask = mask[y:y + patch_size, x:x + patch_size]
        kmat[0, 2] -= x
        kmat[1, 2] -= y
        return image, kmat, mask

    def _load_depth_data(self, index, camtoworlds, kmat, image) -> Dict[str, Any]:
        # projected points to image plane to get depths
        worldtocams = np.linalg.inv(camtoworlds)
        image_name = self.parser.image_names[index]
        point_indices = self.parser.point_indices.get(
            image_name, np.empty(0, dtype=np.int32)
        )
        points_world = self.parser.points[point_indices]
        points_cam = (worldtocams[:3, :3] @ points_world.T + worldtocams[:3, 3:4]).T
        points_proj = (kmat @ points_cam.T).T
        points = points_proj[:, :2] / points_proj[:, 2:3]  # (M, 2)
        depths = points_cam[:, 2]  # (M,)
        # filter out points outside the image
        selector = (
            (points[:, 0] >= 0)
            & (points[:, 0] < image.shape[1])
            & (points[:, 1] >= 0)
            & (points[:, 1] < image.shape[0])
            & (depths > 0)
        )
        points = points[selector]
        depths = depths[selector]
        return {
            "points": torch.from_numpy(points).float(),
            "depths": torch.from_numpy(depths).float(),
        }

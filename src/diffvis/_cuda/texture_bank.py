"""Python wrapper for resident GPU ``EsdfTextureBank`` (cudaArray + dual tex3D)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ._loader import load_ops


class EsdfTextureBank:
    """Resident GPU pool of 3D ESDF textures with async double-buffered reload."""

    def __init__(
        self,
        esdf_batch: torch.Tensor,
        origins: torch.Tensor,
        voxel_sizes: torch.Tensor,
        occ_batch: torch.Tensor | None = None,
    ) -> None:
        load_ops()
        self._native = torch.classes.diffvis_cuda.EsdfTextureBank(
            esdf_batch,
            origins,
            voxel_sizes,
            occ_batch,
        )
        # Constant pointer identity for the bank's lifetime; cached as plain int
        # so torch.compile traces bank.handle with zero graph breaks.
        self._handle = int(self._native.handle())

    @classmethod
    def from_npz_files(
        cls,
        esdf_paths: Sequence[str | Path],
        *,
        occ_paths: Sequence[str | Path] | None = None,
    ) -> EsdfTextureBank:
        """Load shape-compatible ESDF (and optional OCC) .npz maps into GPU textures."""
        if not esdf_paths:
            raise ValueError("esdf_paths must not be empty")
        if occ_paths is not None and len(occ_paths) != len(esdf_paths):
            raise ValueError("occ_paths must have the same length as esdf_paths")

        esdf_list: list[np.ndarray] = []
        origins_list: list[np.ndarray] = []
        voxels_list: list[float] = []
        for path in esdf_paths:
            with np.load(path) as data:
                esdf_list.append(np.asarray(data["esdf"], dtype=np.float32))
                bounds = np.asarray(data["bounds"], dtype=np.float32)
                origins_list.append(
                    np.array([bounds[0], bounds[2], bounds[4]], dtype=np.float32)
                )
                voxels_list.append(float(data["resolution"]))

        esdf_batch = torch.from_numpy(np.stack(esdf_list, axis=0))
        origins = torch.from_numpy(np.stack(origins_list, axis=0))
        voxel_sizes = torch.tensor(voxels_list, dtype=torch.float32)

        occ_batch: torch.Tensor | None = None
        if occ_paths is not None:
            occ_list: list[np.ndarray] = []
            for path in occ_paths:
                with np.load(path) as data:
                    occ_list.append(np.asarray(data["occupancy_map"], dtype=np.uint8))
            occ_batch = torch.from_numpy(np.stack(occ_list, axis=0))

        return cls(esdf_batch, origins, voxel_sizes, occ_batch=occ_batch)

    def begin_async_reload(
        self,
        esdf_batch: torch.Tensor,
        origins: torch.Tensor,
        voxel_sizes: torch.Tensor,
        occ_batch: torch.Tensor | None = None,
    ) -> None:
        """Start uploading a replacement map pool on the bank's copy stream."""
        self._native.begin_async_reload(esdf_batch, origins, voxel_sizes, occ_batch)

    def commit_reload(self) -> None:
        """Synchronize the staged upload and atomically swap the active texture pool."""
        self._native.commit_reload()

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def pool_size(self) -> int:
        return int(self._native.pool_size())

    @property
    def vram_bytes(self) -> int:
        return int(self._native.vram_bytes())

    @property
    def device_index(self) -> int:
        return int(self._native.device_index())

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.device_index)

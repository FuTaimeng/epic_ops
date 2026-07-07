"""Pure-PyTorch drop-in replacement for Open3D's ``torch.ops.open3d.voxelize``.

GAPartNet's data pipeline (``epic_ops.voxelize``) calls the Open3D custom op
``torch.ops.open3d.voxelize``. Open3D's prebuilt wheels pin a specific PyTorch
version and don't support Blackwell (sm_120), and building Open3D's PyTorch
ops from source against modern PyTorch is heavy.

This module registers the same op name (``open3d::voxelize``) against an
equivalent pure-PyTorch implementation so the rest of the codebase is
unchanged. The semantics match Open3D: points are bucketed into a uniform
voxel grid; per batch (defined by ``row_splits``) voxels are returned in
order of first appearance, together with the CSR mapping of voxels ->
point indices.

Returns:
    voxel_coords        (V, 4) int32  -> [batch_id, ix, iy, iz]
    voxel_point_indices (Np,) int32   -> point indices, grouped per voxel
    voxel_point_row_splits (V+1,) int64
    voxel_batch_splits (B+1,) int64
"""
from typing import Tuple

import torch

_REGISTERED = False
_LIB_HOLDER = None


def _voxelize(
    points: torch.Tensor,
    row_splits: torch.Tensor,
    voxel_size: torch.Tensor,
    points_range_min: torch.Tensor,
    points_range_max: torch.Tensor,
    max_points_per_voxel: int = 2**63 - 1,
    max_voxels: int = 2**63 - 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = points.device
    pts = points.detach()
    rs = row_splits.detach().to(torch.int64)
    vs = voxel_size.detach().to(pts.dtype)
    pmin = points_range_min.detach().to(pts.dtype)

    num_batch = int(rs.shape[0]) - 1

    all_voxel_coords = []
    all_point_indices = []
    all_counts = []  # points-per-voxel, across all batches/voxels in order
    batch_voxel_counts = [0]  # number of voxels per batch (cumulative)

    for b in range(num_batch):
        start = int(rs[b].item())
        end = int(rs[b + 1].item())
        pts_b = pts[start:end]
        n = pts_b.shape[0]
        if n == 0:
            batch_voxel_counts.append(batch_voxel_counts[-1])
            continue

        # integer grid coordinates per point
        grid = torch.floor((pts_b - pmin) / vs).to(torch.int32)
        g64 = grid.to(torch.int64)
        gmin = g64.amin(dim=0)
        gshift = g64 - gmin
        span = gshift.amax(dim=0) + 1
        keys = gshift[:, 0] * (span[1] * span[2]) + gshift[:, 1] * span[2] + gshift[:, 2]

        # torch.unique with sorted=False returns first-seen order
        uniq, inverse = torch.unique(keys, return_inverse=True, sorted=False)
        num_vox = min(int(uniq.shape[0]), max_voxels)

        counts_full = torch.bincount(inverse, minlength=int(uniq.shape[0]))[:num_vox]

        # cap points per voxel
        if max_points_per_voxel < 2**63 - 1:
            counts_full = torch.clamp(counts_full, max=max_points_per_voxel)

        # stable order by voxel id
        order = torch.argsort(inverse, stable=True)

        # apply per-voxel cap by keeping only the first `counts_full[v]` per group
        if max_points_per_voxel < 2**63 - 1:
            keep_mask = torch.zeros(n, dtype=torch.bool, device=device)
            cursor = 0
            for v in range(num_vox):
                c = int(counts_full[v].item())
                keep_mask[order[cursor:cursor + c]] = True
                cursor += int(torch.bincount(inverse, minlength=int(uniq.shape[0]))[:num_vox][v].item())
            order = order[keep_mask[order]]

        # voxel coords from the first member of each voxel
        if num_vox > 0:
            offsets = torch.cat([
                torch.zeros(1, dtype=torch.long, device=device),
                torch.cumsum(counts_full, dim=0)[:-1],
            ])
            first_member = order[offsets]
            # NOTE: Open3D's voxelize returns voxel grid coords as (V, 3)
            # (xyz only, no batch column). The batch index is prepended later
            # in PointCloudBatch.collate, so we must NOT include it here.
            voxel_coords_b = grid[first_member]  # (num_vox, 3) int32
            global_idx = (order + start).to(torch.int64)
        else:
            voxel_coords_b = torch.zeros((0, 3), dtype=torch.int32, device=device)
            global_idx = torch.zeros((0,), dtype=torch.int64, device=device)

        all_voxel_coords.append(voxel_coords_b)
        all_point_indices.append(global_idx)
        all_counts.append(counts_full)
        batch_voxel_counts.append(batch_voxel_counts[-1] + num_vox)

    if all_voxel_coords:
        voxel_coords = torch.cat(
            [t for t in all_voxel_coords if t.shape[0]], dim=0
        ) if any(t.shape[0] for t in all_voxel_coords) else torch.zeros((0, 3), dtype=torch.int32, device=device)
        voxel_point_indices = torch.cat(
            [t for t in all_point_indices if t.shape[0]], dim=0
        ) if any(t.shape[0] for t in all_point_indices) else torch.zeros((0,), dtype=torch.int64, device=device)
    else:
        voxel_coords = torch.zeros((0, 3), dtype=torch.int32, device=device)
        voxel_point_indices = torch.zeros((0,), dtype=torch.int64, device=device)

    if all_counts:
        counts_all = torch.cat(all_counts)
        voxel_point_row_splits = torch.cat([
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.cumsum(counts_all, dim=0).to(torch.int64),
        ])
    else:
        voxel_point_row_splits = torch.zeros(1, dtype=torch.int64, device=device)

    voxel_batch_splits = torch.tensor(batch_voxel_counts, dtype=torch.int64, device=device)

    return voxel_coords, voxel_point_indices, voxel_point_row_splits, voxel_batch_splits


_LIB_HOLDER = None  # set in register_open3d_voxelize_shim; see note there


def register_open3d_voxelize_shim() -> None:
    """Register ``open3d::voxelize`` op against the native impl if Open3D's
    own op is unavailable. Idempotent."""
    global _REGISTERED, _LIB_HOLDER
    if _REGISTERED:
        return
    try:
        import open3d  # noqa: F401
        # If open3d importable AND its ml ops load, leave it to Open3D.
        import open3d.ml.torch  # noqa: F401
        _REGISTERED = True
        return
    except Exception:
        pass

    lib = torch.library.Library("open3d", "DEF")
    lib.define(
        "voxelize(Tensor points, Tensor row_splits, Tensor voxel_size, "
        "Tensor points_range_min, Tensor points_range_max, "
        "int max_points_per_voxel, int max_voxels) "
        "-> (Tensor, Tensor, Tensor, Tensor)"
    )

    @torch.library.impl(lib, "voxelize", "CompositeImplicitAutograd")
    def _impl(points, row_splits, voxel_size, points_range_min,
              points_range_max, max_points_per_voxel, max_voxels):
        return _voxelize(
            points, row_splits, voxel_size,
            points_range_min, points_range_max,
            max_points_per_voxel, max_voxels,
        )

    # Keep a reference so the Library (and its registrations) is not GC'd.
    _LIB_HOLDER = lib
    _REGISTERED = True

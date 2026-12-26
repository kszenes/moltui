from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, zoom
from skimage.measure import marching_cubes

from .parsers import BOHR_TO_ANGSTROM, CubeData

COLOR_POSITIVE = (255, 135, 0)  # orange
COLOR_NEGATIVE = (30, 100, 255)  # blue


@dataclass
class IsosurfaceMesh:
    vertices: np.ndarray  # (N, 3) in Angstrom
    faces: np.ndarray  # (M, 3) triangle indices
    normals: np.ndarray  # (N, 3) vertex normals
    color: tuple[int, int, int]


def extract_isosurfaces(
    cube_data: CubeData,
    isovalue: float = 0.05,
    step: int = 1,
    upsample: int = 1,
    smooth_normals: bool = False,
) -> list[IsosurfaceMesh]:
    data = cube_data.data[::step, ::step, ::step]
    axes_ang = step * cube_data.axes * BOHR_TO_ANGSTROM  # rows: one voxel step along each axis
    if upsample > 1:
        data = zoom(data, upsample, order=3)
        axes_ang = axes_ang / upsample
    origin_ang = cube_data.origin * BOHR_TO_ANGSTROM
    to_gradient = np.linalg.inv(axes_ang).T  # per-voxel derivatives -> Cartesian gradient
    left_handed = np.linalg.det(axes_ang) < 0

    if smooth_normals:
        # Cubic interpolation of the field gradient removes the shading bands that
        # marching cubes' per-voxel normals leave at high resolution.
        with ThreadPoolExecutor(3) as pool:
            gradient = list(pool.map(lambda g: spline_filter(g, order=3), np.gradient(data)))

    meshes = []
    for level, color in [(isovalue, COLOR_POSITIVE), (-isovalue, COLOR_NEGATIVE)]:
        if data.max() < level or data.min() > level:
            continue
        verts, faces, descent, _ = marching_cubes(data, level)
        normals = -descent  # the gradient, toward increasing values
        world_verts = origin_ang + verts @ axes_ang
        if smooth_normals:
            normals = np.column_stack(
                [map_coordinates(g, verts.T, order=3, prefilter=False) for g in gradient]
            )
        normals = normals @ to_gradient
        # Normalize normals
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms[norms < 1e-10] = 1.0
        normals = normals / norms
        # For positive isovalue the gradient points inward (into the lobe),
        # so flip normals outward and reverse face winding to match.
        if level > 0:
            normals = -normals
        if (level > 0) != left_handed:
            faces = faces[:, ::-1]
        meshes.append(IsosurfaceMesh(world_verts, faces, normals, color))

    return meshes

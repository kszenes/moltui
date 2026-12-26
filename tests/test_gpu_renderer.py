import numpy as np
import pytest

from moltui.elements import Atom, Molecule, get_element_by_number
from moltui.image_renderer import render_scene, rotation_matrix
from moltui.isosurface import COLOR_NEGATIVE, COLOR_POSITIVE, extract_isosurfaces
from moltui.parsers import CubeData

pytest.importorskip("wgpu")
from moltui.gpu_renderer import _MAX_LAYERS, GpuRenderer, _assign_layers  # noqa: E402

SCENE = {
    "bg_color": (0, 0, 0),
    "isosurfaces": None,
    "ssaa": 2,
    "pan": (0.0, 0.0),
    "highlighted_atoms": None,
    "licorice": False,
    "vdw": False,
    "ambient": 0.31,
    "diffuse": 0.72,
    "specular": 0.75,
    "shininess": 250.0,
    "atom_scale": 0.35,
    "bond_radius": 0.08,
    "show_cell": True,
    "cell_line_width": 2,
    "fov": None,
    "isosurface_alpha": 0.85,
}


@pytest.fixture(scope="module")
def gpu() -> GpuRenderer:
    try:
        return GpuRenderer()
    except Exception as exc:
        pytest.skip(f"no usable GPU: {exc}")


def _molecule(lattice: np.ndarray | None = None) -> Molecule:
    positions = [(0, 0, 0), (1.3, 0.2, 0.4), (-0.9, 1.0, -0.6), (-0.5, -1.2, 0.7)]
    atoms = [
        Atom(get_element_by_number(z), np.array(p, dtype=float))
        for z, p in zip((6, 8, 7, 1), positions)
    ]
    return Molecule(atoms=atoms, bonds=[(0, 1), (0, 2), (0, 3)], lattice=lattice)


def _d_orbital():
    """dz2: a ring that passes both in front of and behind the two lobes it surrounds."""
    axis = np.linspace(-6, 6, 60)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    r2 = x**2 + y**2 + z**2
    cube = CubeData(
        molecule=_molecule(),
        origin=np.full(3, -6.0),
        axes=np.eye(3) * (axis[1] - axis[0]),
        n_points=(60, 60, 60),
        data=(3 * z**2 - r2) * np.exp(-np.sqrt(r2)) * 0.2,
    )
    meshes = extract_isosurfaces(cube, isovalue=0.05, smooth_normals=True)
    assert [mesh.color for mesh in meshes] == [COLOR_POSITIVE, COLOR_NEGATIVE]
    return meshes


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"licorice": True, "bond_radius": 0.15, "highlighted_atoms": {1}},
        {"vdw": True, "pan": (0.4, -0.3), "bg_color": (255, 255, 255)},
        {"lattice": np.array([[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.0, 0.4, 3.0]])},
        # With wider lines, the CPU's dashes differ between the rows of pixels.
        {"lattice": np.diag([3.0, 3.5, 3.2]), "cell_dash": (40, 30), "cell_line_width": 1},
        {"orbital": True},
        {"orbital": True, "isosurface_alpha": 0.4, "bg_color": (255, 255, 255)},
        {"orbital": True, "isosurface_alpha": 1.0, "ssaa": 1},
        {"orbital": True, "camera_distance": 400.0, "fov": 150.0},
        {"orbital": True, "camera_distance": 1.0},  # inside the orbital
    ],
    ids=lambda options: "-".join(options) or "default",
)
def test_gpu_draws_the_same_picture_as_the_cpu(gpu, options):
    options = {**SCENE, **options}
    molecule = _molecule(options.pop("lattice", None))
    distance = options.pop("camera_distance", 4.0)
    if options.pop("orbital", False):
        options["isosurfaces"] = _d_orbital()
    view = (400, 300, molecule, rotation_matrix(1.1, 0.5, 0.2), distance)
    expected, hit = render_scene(*view, **options)
    actual = gpu.render(*view, **options)
    assert (actual[..., 3] == 255).all()
    actual = actual[..., :3]
    assert actual.shape == expected.shape
    # Outlines may be off by a fraction of a pixel, so compare the averages of small blocks.
    blocks = [image.reshape(75, 4, 100, 4, 3).mean(axis=(1, 3)) for image in (expected, actual)]
    drawn = hit.reshape(75, 4, 100, 4).any(axis=(1, 3))
    assert drawn.sum() > 200
    different = np.abs(blocks[0] - blocks[1]).max(axis=2) > 24
    assert different.sum() <= 0.01 * drawn.sum()


@pytest.mark.parametrize("opacity", [0.4, 1.0])
def test_transparent_background_matches_the_cpu(gpu, opacity):
    options = {**SCENE, "isosurfaces": _d_orbital(), "isosurface_alpha": opacity}
    view = (400, 300, _molecule(), rotation_matrix(1.1, 0.5, 0.2), 6.0)
    images = [
        render_scene(*view, **options, transparent_bg=True)[0],
        gpu.render(*view, **options, transparent_bg=True),
    ]
    assert (images[1][0, 0] == 0).all()
    alphas = [image[..., 3].astype(int) for image in images]
    assert 0.05 < (alphas[0] > 0).mean() < 0.95
    # Compare over white, in small blocks, as outlines may be off by a fraction of a pixel.
    over_white = [255 + (image[..., :3] - 255.0) * (image[..., 3:] / 255.0) for image in images]
    for a, b in (over_white, [alpha[..., None] for alpha in alphas]):
        a, b = (x.reshape(75, 4, 100, 4, -1).mean(axis=(1, 3)) for x in (a, b))
        assert (np.abs(a - b).max(axis=2) > 24).mean() < 0.01


def test_overlapping_lobes_get_different_layers():
    boxes = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 0, 30, 10], [8, 8, 22, 9]])
    assert _assign_layers(boxes).tolist() == [0, 1, 0, 2]
    crowded = np.tile([0, 0, 1, 1], (_MAX_LAYERS + 3, 1))
    assert _assign_layers(crowded).max() == _MAX_LAYERS - 1

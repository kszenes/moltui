import re
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from textual.widgets import Input, TabbedContent

from moltui.app import (
    _EXPORT_CAMERA_DISTANCE,
    MoleculeView,
    MoltuiApp,
    TrajectoryData,
    _build_view_render_scene,
    _export_camera,
    _export_render_kwargs,
)
from moltui.elements import Atom, Molecule, get_element
from moltui.geometry_panel import GeometryPanel
from moltui.image_renderer import render_scene, rotation_matrix
from moltui.isosurface import IsosurfaceMesh
from moltui.pdf_export import write_pdf
from moltui.visual_panel import Slider, Toggle


def test_export_render_kwargs_use_view_lighting_and_geometry_settings():
    view = SimpleNamespace(
        licorice=True,
        vdw=False,
        ambient=0.46,
        diffuse=0.58,
        specular=0.21,
        shininess=44.0,
        atom_scale=0.42,
        bond_radius=0.11,
    )

    kwargs = _export_render_kwargs(view)

    assert kwargs["ssaa"] == 3
    assert kwargs["licorice"] is True
    assert kwargs["vdw"] is False
    assert kwargs["ambient"] == 0.46
    assert kwargs["diffuse"] == 0.58
    assert kwargs["specular"] == 0.21
    assert kwargs["shininess"] == 44.0
    assert kwargs["atom_scale"] == 0.42
    assert kwargs["bond_radius"] == 0.11
    assert kwargs["cell_dash"] == (5, 3)
    assert kwargs["cell_line_width"] == 2


def test_build_view_render_scene_includes_periodic_ghosts_for_export_path():
    C = get_element("C")
    lattice = np.array(
        [
            [2.46, 0.0, 0.0],
            [-1.23, 2.13042249, 0.0],
            [0.0, 0.0, 6.71],
        ]
    )
    molecule = Molecule(
        atoms=[
            Atom(C, np.array([0.0, 0.0, 0.0])),
            Atom(C, np.array([0.0, 1.42028166, 0.0])),
            Atom(C, np.array([0.0, 0.0, 3.355])),
            Atom(C, np.array([1.23, 0.71014083, 3.355])),
        ],
        bonds=[],
        lattice=lattice,
    )
    molecule.detect_bonds_periodic()

    view = SimpleNamespace(
        molecule=molecule,
        isosurfaces=[],
        show_orbitals=False,
        show_replication=True,
        show_cell=True,
        show_bonds=True,
    )

    render_mol, isos, show_cell = _build_view_render_scene(view)

    assert len(render_mol.bonds) == 36
    assert isos is None
    assert show_cell is True


def test_build_view_render_scene_filters_cross_cell_bonds_without_ghosts():
    C = get_element("C")
    lattice = np.array(
        [
            [2.46, 0.0, 0.0],
            [-1.23, 2.13042249, 0.0],
            [0.0, 0.0, 6.71],
        ]
    )
    molecule = Molecule(
        atoms=[
            Atom(C, np.array([0.0, 0.0, 0.0])),
            Atom(C, np.array([0.0, 1.42028166, 0.0])),
            Atom(C, np.array([0.0, 0.0, 3.355])),
            Atom(C, np.array([1.23, 0.71014083, 3.355])),
        ],
        bonds=[],
        lattice=lattice,
    )
    molecule.detect_bonds_periodic()

    view = SimpleNamespace(
        molecule=molecule,
        isosurfaces=[],
        show_orbitals=False,
        show_replication=False,
        show_cell=True,
        show_bonds=True,
    )

    render_mol, isos, show_cell = _build_view_render_scene(view)

    assert len(render_mol.atoms) == 4
    assert len(render_mol.bonds) == 2
    assert isos is None
    assert show_cell is True


def _water() -> Molecule:
    O, H = get_element("O"), get_element("H")
    mol = Molecule(
        atoms=[
            Atom(O, np.array([0.0, 0.0, 0.0])),
            Atom(H, np.array([0.76, 0.59, 0.3])),
            Atom(H, np.array([-0.76, 0.59, 0.0])),
        ],
        bonds=[],
    )
    mol.detect_bonds()
    return mol


def _view(mol: Molecule) -> MoleculeView:
    view = MoleculeView()
    view.molecule = mol
    view.fit_camera()
    return view


def test_export_uses_contrast_lighting_until_user_changes_it():
    view = _view(_water())
    assert _export_render_kwargs(view)["shininess"] == 250.0
    assert _export_render_kwargs(view)["ambient"] == 0.31
    view.ambient = 0.7
    kwargs = _export_render_kwargs(view)
    assert kwargs["ambient"] == 0.7
    assert kwargs["shininess"] == 250.0


@pytest.mark.parametrize("angles", [(0.0, 0.0, 0.0), (0.4, 1.1, -0.7)])
def test_export_auto_frames_untouched_view_in_any_orientation(angles):
    view = _view(_water())
    view.rot_matrix = rotation_matrix(*angles)
    mol = view.molecule
    size = (400, 300)
    fov, pan = _export_camera(view, mol, None, False, size)
    _, hit = render_scene(
        *size,
        mol,
        view.rot_matrix,
        _EXPORT_CAMERA_DISTANCE,
        fov=fov,
        pan=pan,
        atom_scale=view.atom_scale,
        bond_radius=view.bond_radius,
    )
    ys, xs = np.where(hit)
    margins = [xs.min(), size[0] - 1 - xs.max(), ys.min(), size[1] - 1 - ys.max()]
    assert min(margins) > 0
    assert abs(margins[0] - margins[1]) <= 4
    assert abs(margins[2] - margins[3]) <= 4
    fill = max(np.ptp(xs) / size[0], np.ptp(ys) / size[1])
    assert 0.85 < fill < 0.97


def test_export_keeps_user_zoom_and_pan():
    view = _view(_water())
    view.camera_distance -= 1.5
    view.pan_x = 0.3
    fov, pan = _export_camera(view, view.molecule, None, False, (400, 300))
    assert pan == (0.3, 0.0)
    assert fov / _EXPORT_CAMERA_DISTANCE == pytest.approx(1.5 / view.camera_distance)


def _quad(z: float, color: tuple[int, int, int]) -> IsosurfaceMesh:
    vertices = np.array([[-1, -1, z], [1, -1, z], [1, 1, z], [-1, 1, z]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    normals = np.tile([0.0, 0.0, 1.0], (4, 1))
    return IsosurfaceMesh(vertices, faces, normals, color)


def test_transparent_lobes_blend_by_depth_without_seams():
    mol = Molecule(atoms=[Atom(get_element("O"), np.zeros(3))], bonds=[])
    red, blue = _quad(1.0, (200, 0, 0)), _quad(-1.0, (0, 0, 200))

    def draw(meshes):
        return render_scene(
            101,
            101,
            mol,
            np.eye(3),
            8.0,
            bg_color=(255, 255, 255),
            isosurfaces=meshes,
            ssaa=1,
            ambient=1.0,
            diffuse=0.0,
            specular=0.0,
            isosurface_alpha=0.5,
        )[0].astype(int)

    pixels = draw([red, blue])
    np.testing.assert_array_equal(pixels, draw([blue, red]))  # mesh order is irrelevant
    corner = pixels[45, 45]
    np.testing.assert_allclose(corner, [164, 64, 114], atol=2)  # red over blue over white
    # The quad's diagonal is shared by two triangles and must not be blended twice.
    assert (np.ptp([pixels[i, i] for i in range(43, 47)], axis=0) == 0).all()
    # The atom between the lobes shows through the front one only.
    np.testing.assert_allclose(pixels[50, 50], [228, 6, 6], atol=2)


@pytest.mark.asyncio
async def test_export_opacity_slider_reaches_export(tmp_path, monkeypatch):
    seen = {}

    def fake_render(width, height, *args, **kwargs):
        if "isosurface_alpha" in kwargs:  # the export, not a live redraw
            seen.update(kwargs)
        return np.zeros((height, width, 3), np.uint8), np.zeros((height, width), bool)

    monkeypatch.setattr("moltui.app.render_scene", fake_render)
    app = MoltuiApp(
        molecule=_water(),
        filepath=str(tmp_path / "water.xyz"),
        isosurfaces=[_quad(1.0, (255, 135, 0))],
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app.query_one(MoleculeView).show_orbitals = True
        app.query_one("#slider-export-opacity", Slider).action_decrease()
        await pilot.pause()
        await app._export_async(app._default_export_path("png"))
    assert (tmp_path / "water.png").exists()
    assert seen["isosurface_alpha"] == pytest.approx(0.80)
    assert seen["isosurfaces"][0].color == (255, 128, 0)


def test_pdf_stores_image_losslessly_at_requested_size(tmp_path):
    pixels = np.random.default_rng(0).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    path = tmp_path / "out.pdf"
    write_pdf(path, pixels, dpi=100)
    data = path.read_bytes()

    assert b"/MediaBox [0 0 28.8000 21.6000]" in data
    # Every cross-reference entry points at its object.
    for number, offset in enumerate(re.findall(rb"(\d{10}) 00000 n", data), start=1):
        assert data[int(offset) :].startswith(b"%d 0 obj" % number)
    image = data[data.index(b"/Subtype /Image") :]
    length = int(re.search(rb"/Length (\d+)", image).group(1))
    start = image.index(b"stream\n") + len(b"stream\n")
    rows = np.frombuffer(zlib.decompress(image[start : start + length]), np.uint8).reshape(30, -1)
    assert (rows[:, 0] == 2).all()
    decoded = np.cumsum(rows[:, 1:], axis=0, dtype=np.uint8).reshape(pixels.shape)
    np.testing.assert_array_equal(decoded, pixels)


@pytest.mark.asyncio
async def test_shift_e_exports_pdf(tmp_path):
    app = MoltuiApp(molecule=_water(), filepath=str(tmp_path / "water.xyz"))
    out = tmp_path / "water.pdf"
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("E")
        await pilot.press("enter")
        for _ in range(100):
            if out.exists():
                break
            await pilot.pause(0.05)
    assert out.read_bytes().startswith(b"%PDF-")
    assert not (tmp_path / "water.png").exists()


@pytest.mark.parametrize("isosurface_alpha", [0.5, 1.0])
@pytest.mark.parametrize("ssaa", [1, 3])
def test_transparent_export_matches_opaque_one_on_any_background(isosurface_alpha, ssaa):
    mol = _water()
    meshes = [_quad(0.8, (200, 120, 0)), _quad(-0.8, (0, 90, 200))]

    def draw(**kwargs):
        return render_scene(
            120,
            90,
            mol,
            rotation_matrix(0.3, 0.4, 0),
            6.0,
            isosurfaces=meshes,
            isosurface_alpha=isosurface_alpha,
            ssaa=ssaa,
            **kwargs,
        )[0].astype(float)

    rgba = draw(transparent_bg=True)
    assert rgba.shape == (90, 120, 4)
    assert rgba[0, 0, 3] == 0
    assert rgba[..., 3].max() == 255
    alpha = rgba[..., 3:] / 255
    for background in [(255, 255, 255), (30, 120, 60)]:
        composited = rgba[..., :3] * alpha + np.array(background) * (1 - alpha)
        np.testing.assert_allclose(composited, draw(bg_color=background), atol=2.5)


def test_pdf_keeps_transparency_as_a_soft_mask(tmp_path):
    pixels = np.random.default_rng(0).integers(0, 256, (30, 40, 4), dtype=np.uint8)
    path = tmp_path / "out.pdf"
    write_pdf(path, pixels, dpi=100)
    color, mask = path.read_bytes().split(b"/Subtype /Image")[1:]
    assert b"/SMask 6 0 R" in color
    assert b"/ColorSpace /DeviceGray" in mask
    start = mask.index(b"stream\n") + len(b"stream\n")
    length = int(re.search(rb"/Length (\d+)", mask).group(1))
    rows = np.frombuffer(zlib.decompress(mask[start : start + length]), np.uint8).reshape(30, -1)
    decoded = np.cumsum(rows[:, 1:], axis=0, dtype=np.uint8)
    np.testing.assert_array_equal(decoded, pixels[..., 3])


@pytest.mark.asyncio
async def test_png_is_transparent_unless_toggled_off(tmp_path):
    app = MoltuiApp(molecule=_water(), filepath=str(tmp_path / "water.xyz"))
    async with app.run_test() as pilot:
        await pilot.pause()
        await app._export_async(app._default_export_path("png"))
        with Image.open(tmp_path / "water.png") as image:
            assert image.mode == "RGBA"
            assert image.getpixel((0, 0))[3] == 0

        app.query_one("#checkbox-transparent-export", Toggle).action_flip()
        await pilot.pause()
        await app._export_async(app._default_export_path("png"))
        with Image.open(tmp_path / "water.png") as image:
            assert image.mode == "RGB"
            assert image.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.asyncio
async def test_export_style_is_light_unless_dark_style_is_on(tmp_path):
    carbon = Molecule(atoms=[Atom(get_element("C"), np.zeros(3))], bonds=[])
    app = MoltuiApp(molecule=carbon, filepath=str(tmp_path / "c.xyz"))
    app.transparent_export = False

    async def export() -> tuple[tuple[int, ...], int]:
        await app._export_async(app._default_export_path("png"))
        with Image.open(tmp_path / "c.png") as image:
            pixels = np.asarray(image)
        return tuple(pixels[0, 0].tolist()), int(pixels[600, 800, 0])

    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.query_one(MoleculeView).dark_bg  # the terminal theme must not matter
        light_bg, light_carbon = await export()
        app.query_one("#checkbox-dark-export", Toggle).action_flip()
        await pilot.pause()
        dark_bg, dark_carbon = await export()
    assert light_bg == (255, 255, 255)
    assert dark_bg == (0, 0, 0)
    assert light_carbon < dark_carbon


@pytest.fixture
def instant_render(monkeypatch):
    """Skip the export render; the terminal view still renders normally."""

    def render(*args, **kwargs):
        if "transparent_bg" in kwargs:
            return np.zeros((4, 4, 4), dtype=np.uint8), None
        return render_scene(*args, **kwargs)

    monkeypatch.setattr("moltui.app.render_scene", render)


async def _finish_export(app, pilot):
    await pilot.pause()
    await app._export_task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("typed", "saved"),
    [
        ("fig 1", "fig 1.png"),
        ("fig.v2", "fig.v2.png"),
        ("fig.png", "fig.png"),
        ("figures/a.png", "figures/a.png"),
        ("a[/b]", "a[/b].png"),
    ],
)
async def test_export_dialog_uses_typed_name(tmp_path, instant_render, typed, saved):
    (tmp_path / "figures").mkdir()
    (tmp_path / "a[").mkdir()
    app = MoltuiApp(molecule=_water(), filepath=str(tmp_path / "water.xyz"))
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("e")
        assert app.screen.query_one(Input).value == "water"
        app.screen.query_one(Input).value = typed
        await pilot.press("enter")
        await _finish_export(app, pilot)
        assert len(app.screen_stack) == 1
    data = (tmp_path / saved).read_bytes()
    assert data.startswith(b"\x89PNG")
    assert not (tmp_path / "water.png").exists()


@pytest.mark.asyncio
async def test_export_dialog_accepts_absolute_path_and_warns_before_overwriting(
    tmp_path, instant_render
):
    other = tmp_path / "other"
    other.mkdir()
    (other / "old.png").write_bytes(b"old")
    app = MoltuiApp(molecule=_water(), filepath=str(tmp_path / "water.xyz"))
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("e")
        target = app.screen.query_one("#export-target")
        await pilot.pause()
        assert str(target.render()).startswith("Saves to")
        assert target.region.width > 0
        app.screen.query_one(Input).value = str(other / "old")
        await pilot.pause()
        assert str(target.render()) == f"Overwrites old.png in {other}"
        await pilot.press("enter")
        await _finish_export(app, pilot)
    assert (other / "old.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.asyncio
async def test_export_dialog_extension_is_fixed(tmp_path, instant_render):
    app = MoltuiApp(molecule=_water(), filepath=str(tmp_path / "water.v1.xyz"))
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("e")
        name = app.screen.query_one(Input)
        extension = app.screen.query_one("#export-extension")
        assert name.value == "water.v1"
        assert name.cursor_position == len("water.v1")
        assert str(extension.render()) == ".png"
        assert extension.region.x == name.region.right  # reads as one file name
        await pilot.press(*"query")  # replaces the name; q must not quit, nor e export
        assert name.value == "query"
        await pilot.pause()
        assert extension.region.x == name.region.right
        await pilot.press("escape", "e", "right", "2")
        assert app.screen.query_one(Input).value == "water.v12"
        await pilot.press("ctrl+u", "delete", "backspace", "a", "enter")
        await _finish_export(app, pilot)
    assert (tmp_path / "a.png").exists()


def _screen_text(view: MoleculeView) -> np.ndarray:
    return np.array([list(view.render_line(y).text) for y in range(view.size.height)])


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [(80, 24), (60, 50)])
@pytest.mark.parametrize("user_framing", [False, True])
async def test_preview_rectangle_shows_what_is_exported(tmp_path, terminal, user_framing):
    app = MoltuiApp(molecule=_water(), filepath=str(tmp_path / "water.xyz"))
    async with app.run_test(size=terminal) as pilot:
        await pilot.pause()
        view = app.query_one(MoleculeView)
        view.show_atom_numbers = True  # shown in the terminal, but never exported
        if user_framing:
            view.camera_distance -= 1.8
            view.pan_x = 0.3
        view._invalidate_cache()
        before = _screen_text(view)
        await pilot.press("e")
        await pilot.pause()
        text = _screen_text(view)
        (top,), (left,) = np.where(text == "┌")
        (bottom,), (right,) = np.where(text == "┘")
        bar = app.screen.query_one("#export-bar").region
        assert view.region.y + bottom < bar.y
        assert (text[top + 1 : bottom, [left, right]] == "│").all()
        assert (text[[top, bottom], left + 1 : right] == "─").all()
        inside = text[top + 1 : bottom, left + 1 : right].copy()
        rows, cols = inside.shape
        assert cols * 2 / (rows * 4) == pytest.approx(4 / 3, abs=0.05)
        text[top : bottom + 1, left : right + 1] = " "
        assert (text == " ").all()  # nothing outside the rectangle

        await pilot.press("enter")
        await _finish_export(app, pilot)
        np.testing.assert_array_equal(_screen_text(view), before)

    with Image.open(tmp_path / "water.png") as image:
        exported = np.asarray(image)[..., 3] > 0
    drawn = inside != " "
    for axis, cells in ((0, cols), (1, rows)):
        shown = np.flatnonzero(drawn.any(axis=axis))
        saved = np.flatnonzero(exported.any(axis=axis)) * cells / exported.shape[1 - axis]
        assert shown[0] == pytest.approx(saved[0], abs=1.01)
        assert shown[-1] == pytest.approx(saved[-1], abs=1.01)


@pytest.mark.asyncio
async def test_escape_cancels_export(tmp_path):
    app = MoltuiApp(molecule=_water(), filepath=str(tmp_path / "water.xyz"))
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("e", "escape")
        await pilot.pause()
        assert len(app.screen_stack) == 1
        assert app._export_task is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_export_dialog_holds_the_frame_and_keeps_keys_to_itself(tmp_path):
    mol = _water()
    frames = np.stack([[a.position + 0.01 * i for a in mol.atoms] for i in range(50)])
    app = MoltuiApp(
        molecule=mol,
        filepath=str(tmp_path / "water.xyz"),
        trajectory_data=TrajectoryData(frames=frames),
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app._is_playing
        tabs = app.query_one(GeometryPanel).query_one(TabbedContent)
        app.query_one(GeometryPanel).add_class("visible")
        active_tab = tabs.active
        await pilot.press("e")
        frame = app.trajectory_data.frame_index
        await pilot.press("tab", "ctrl+u", "g", "n")
        await pilot.pause(0.5)
        assert app.trajectory_data.frame_index == frame
        assert tabs.active == active_tab
        assert app.screen.query_one(Input).value == "gn"
        await pilot.press("escape")
        await pilot.pause()
        assert app._is_playing

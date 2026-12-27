import re
import sys
import warnings
import zlib
from base64 import b64decode

import numpy as np
import pytest
from rich.cells import cell_len
from textual.messages import TerminalSupportsSynchronizedOutput
from textual.widgets import Header

from moltui import kitty
from moltui.app import MoleculeView, MoltuiApp, _compute_mo_isosurfaces, _export_camera, run
from moltui.elements import Atom, Molecule, get_element_by_number
from moltui.image_renderer import rotation_matrix
from moltui.isosurface import COLOR_POSITIVE, IsosurfaceMesh
from moltui.molden import load_molden_data

CELL = (10, 20)


def _commands(data: str) -> list[tuple[dict[str, str], str]]:
    """The graphics commands in terminal output, as (keys, payload)."""
    return [
        (dict(key.split("=") for key in keys.split(",")), payload)
        for keys, payload in re.findall(r"\x1b_G([^;\x1b]*);?([^\x1b]*)\x1b\\", data)
    ]


def _images(data: str) -> list[np.ndarray]:
    """Decode every image in terminal output."""
    images, payload, size = [], "", (0, 0)
    for keys, part in _commands(data):
        if "s" in keys:
            payload, size = "", (int(keys["v"]), int(keys["s"]))
        payload += part
        if keys.get("m") == "0":
            pixels = np.frombuffer(zlib.decompress(b64decode(payload)), dtype=np.uint8)
            images.append(pixels.reshape(*size, 3))
    return images


def _molecule() -> Molecule:
    carbon, oxygen = get_element_by_number(6), get_element_by_number(8)
    return Molecule(
        atoms=[Atom(carbon, np.zeros(3)), Atom(oxygen, np.array([1.2, 0.0, 0.0]))],
        bonds=[(0, 1)],
    )


def test_image_survives_the_round_trip():
    pixels = np.random.default_rng(0).integers(0, 256, (70, 90, 3), dtype=np.uint8)
    data = kitty.show_image(pixels, 9, 4)
    assert all(len(payload) <= 4096 for _, payload in _commands(data))
    (image,) = _images(data)
    np.testing.assert_array_equal(image, pixels)


def test_image_is_placed_after_all_of_its_data():
    # kitty redraws the cells on the command with U=1. If that comes before the last chunk
    # and kitty draws a frame in between, the image stays invisible.
    pixels = np.random.default_rng(0).integers(0, 256, (70, 90, 3), dtype=np.uint8)
    commands = _commands(kitty.show_image(pixels, 9, 4))
    assert len(commands) > 2
    assert [i for i, (keys, _) in enumerate(commands) if "U" in keys] == [len(commands) - 1]
    assert commands[-1][0]["c"] == "9" and commands[-1][0]["r"] == "4"


def test_each_cell_names_its_place_in_the_image():
    numbers = kitty._DIACRITICS
    assert len(numbers) == len(set(numbers)) == 297
    # Spot checks against kitty's list, whose order gives the numbers.
    assert [ord(numbers[i]) for i in (0, 1, 2, 296)] == [0x305, 0x30D, 0x30E, 0x1D244]
    cells = kitty.placeholder_cells(2, 300, kitty.Style(bgcolor="black"))
    assert cells[5].text == "\U0010eeee" + numbers[2] + numbers[5]
    assert cells[299].text == "\U0010eeee" + numbers[2]
    assert all(cell_len(cell.text) == 1 for cell in cells)
    color = cells[0].style.color.triplet
    assert color.red << 16 | color.green << 8 | color.blue == kitty._IMAGE_ID


@pytest.mark.parametrize(
    "reply, supported",
    [
        ("\x1bP>|kitty(0.51.1)\x1b\\\x1b[?62;c", True),
        ("\x1bP>|kitty(0.27.1)\x1b\\\x1b[?62;c", False),
        ("\x1bP>|ghostty 1.2.0\x1b\\\x1b[?62;22c", True),
        ("\x1bP>|WezTerm 20240203\x1b\\\x1b[?65;4c", False),
        ("\x1bP>|tmux 3.5a\x1b\\\x1b[?1;2c", False),
        ("\x1b[?1;2c", False),
        ("", False),
    ],
)
def test_terminal_detection(reply, supported):
    assert kitty._supports_placeholders(reply) is supported


@pytest.fixture
def sent(monkeypatch) -> list[str]:
    """What the app writes to the terminal besides Textual's own output."""
    output: list[str] = []

    def write(view: MoleculeView, data: str) -> None:
        output.append(data)
        if "\x1b[?2026$p" in data:  # the terminal answers once it has read the image
            view.app.post_message(TerminalSupportsSynchronizedOutput())

    monkeypatch.setattr(kitty, "cell_size", lambda: CELL)
    monkeypatch.setattr(kitty, "shared_memory", False)
    monkeypatch.setattr("moltui.app._load_gpu_renderer", lambda: None)
    monkeypatch.setattr(MoleculeView, "_write_to_terminal", write)
    return output


async def _until(pilot, condition) -> None:
    for _ in range(100):
        if condition():
            return
        await pilot.pause(0.05)
    raise AssertionError("condition was never met")


@pytest.mark.asyncio
async def test_quick_image_is_followed_by_a_sharp_one(sent, monkeypatch):
    monkeypatch.setattr("moltui.app._DRAFT_PIXELS", 10_000)
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await _until(pilot, lambda: len(sent) > 1 and app.query_one(MoleculeView)._sharp_task)
        view = app.query_one(MoleculeView)
        await view._sharp_task
        sent.clear()
        app.action_rotate_left()
        await _until(pilot, lambda: len(sent) == 2)
        (draft,), (sharp,) = _images(sent[0]), _images(sent[1])
        full = (view.size.height * CELL[1], view.size.width * CELL[0])
        assert sharp.shape[:2] == full
        assert draft.shape[0] * draft.shape[1] == pytest.approx(10_000, rel=0.02)
        assert draft.shape[1] / draft.shape[0] == pytest.approx(full[1] / full[0], rel=0.02)
        assert sharp.max() > 100  # the molecule is there
        text = view.render_line(3).text
        assert text.count("\U0010eeee") == view.size.width
    assert _commands(sent[-1])[-1][0]["a"] == "d"  # the image is removed on exit


@pytest.mark.asyncio
async def test_outdated_sharp_image_is_dropped(sent):
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        view = app.query_one(MoleculeView)
        await _until(pilot, lambda: view._sharp_task is not None)
        view._image_version += 1  # as if the view had changed while it was rendering
        sent.clear()
        await view._sharp_task
        assert sent == []


@pytest.mark.asyncio
async def test_export_preview_shows_the_image_inside_the_outline(sent):
    app = MoltuiApp(_molecule(), filepath="mol.xyz", use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("e")
        await pilot.pause()
        view = app.query_one(MoleculeView)
        left, top, cols, rows = view._export_frame(*view.size, CELL)
        assert cols * CELL[0] / (rows * CELL[1]) == pytest.approx(4 / 3, rel=0.05)
        line = view.render_line(top)
        assert line.crop(left - 1, left).text == "│"
        assert line.crop(left, left + cols).text.count("\U0010eeee") == cols
        assert line.crop(left + cols).text.startswith("│")


@pytest.mark.asyncio
async def test_command_palette_keeps_the_image_colors(sent):
    # Dimmed cells would name another image, and the molecule would disappear.
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert app.screen.styles.background.a == 0


@pytest.mark.asyncio
async def test_isosurface_opacity_applies_to_the_image(sent):
    vertices = np.array([[-1.0, -1.0, 1.0], [2.0, -1.0, 1.0], [0.5, 2.0, 1.0]])
    normals = np.tile([0.0, 0.0, 1.0], (3, 1))
    mesh = IsosurfaceMesh(vertices, np.array([[0, 1, 2]]), normals, COLOR_POSITIVE)
    app = MoltuiApp(_molecule(), isosurfaces=[mesh], use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        from moltui.visual_panel import VisualPanel

        await pilot.pause()
        view = app.query_one(MoleculeView)
        view.show_orbitals = True
        images = []
        for opacity in (0.9, 0.3):
            sent.clear()
            app.query_one(VisualPanel).post_message(VisualPanel.ExportOpacityChanged(opacity))
            # One sharp image may still arrive for the previous opacity.
            await _until(pilot, lambda: view.image_opacity == opacity and len(sent) >= 2)
            await view._sharp_task
            images.append(_images(sent[-1])[0].astype(int).sum())
        assert images[0] != images[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("no_color", [False, True])
async def test_braille_without_kitty_or_color(sent, monkeypatch, no_color):
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    app = MoltuiApp(_molecule(), use_kitty=no_color)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause(0.3)
        text = "".join(app.query_one(MoleculeView).render_line(y).text for y in range(28))
        assert "\U0010eeee" not in text
        assert any(0x2800 < ord(ch) < 0x2900 for ch in text)
    assert sent == []


class _FakeGpu:
    """Counts the frames it draws, and can be made to fail."""

    def __init__(self) -> None:
        self.frames = 0
        self.broken = False

    def render(self, width, height, molecule, rot, camera_distance, **options):
        if self.broken:
            raise RuntimeError("device lost")
        self.frames += 1
        return np.full((height, width, 3), 7, dtype=np.uint8)


@pytest.fixture
def gpu(sent, monkeypatch) -> _FakeGpu:
    fake = _FakeGpu()
    monkeypatch.setattr("moltui.app._load_gpu_renderer", lambda: fake)
    return fake


@pytest.mark.asyncio
async def test_gpu_draws_one_sharp_image_per_change(sent, gpu, monkeypatch):
    monkeypatch.setattr("moltui.app._DRAFT_PIXELS", 10_000_000)  # small enough for any link
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await _until(pilot, lambda: gpu.frames)
        await pilot.pause(0.3)
        view = app.query_one(MoleculeView)
        painted: list[int] = []
        render_line = view.render_line
        monkeypatch.setattr(view, "render_line", lambda y: (painted.append(y), render_line(y))[1])
        sent.clear()
        app.action_rotate_left()
        await _until(pilot, lambda: sent)
        await pilot.pause(0.3)  # long enough for a second image, which must not come
        (image,) = _images("".join(sent))
        assert image.shape[:2] == (view.size.height * CELL[1], view.size.width * CELL[0])
        assert (image == 7).all()
        assert painted == []  # the cells stay the same, only the image is new

        app.action_toggle_atom_numbers()
        await _until(pilot, lambda: painted)
        text = "".join(view.render_line(y).text for y in range(view.size.height))
        assert "1" in text and "2" in text


@pytest.mark.asyncio
async def test_without_shared_memory_the_gpu_draws_a_small_image_first(sent, gpu, monkeypatch):
    monkeypatch.setattr("moltui.app._DRAFT_PIXELS", 10_000)
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await _until(pilot, lambda: gpu.frames)
        await pilot.pause(0.4)
        sent.clear()
        app.action_rotate_left()
        await _until(pilot, lambda: len(sent) == 2)
        small, sharp = _images("".join(sent))
        view = app.query_one(MoleculeView)
        assert small.shape[0] * small.shape[1] == pytest.approx(10_000, rel=0.02)
        assert sharp.shape[:2] == (view.size.height * CELL[1], view.size.width * CELL[0])
        assert (sharp == 7).all()  # also from the GPU


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", [True, False])
async def test_images_do_not_pile_up_on_a_slow_link(sent, gpu, monkeypatch, answers):
    # Over ssh, a held key drew images faster than they arrived. kitty drops the old image
    # when a new one starts, so the molecule was gone until the queue was empty.
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await _until(pilot, lambda: gpu.frames)
        await pilot.pause(0.4)
        monkeypatch.setattr("moltui.app._CONFIRM_TIMEOUT", 60.0 if answers else 0.5)
        monkeypatch.setattr(MoleculeView, "_write_to_terminal", lambda _, data: sent.append(data))
        view = app.query_one(MoleculeView)
        drawn = []
        render = gpu.render
        monkeypatch.setattr(
            gpu,
            "render",
            lambda w, h, mol, rot, *a, **k: (drawn.append(rot), render(w, h, mol, rot, *a, **k))[1],
        )
        sent.clear()
        for _ in range(5):
            app.action_rotate_left()
            await pilot.pause(0.01)
        assert len(sent) == len(drawn) == 1
        if answers:
            app.post_message(TerminalSupportsSynchronizedOutput())
        await _until(pilot, lambda: len(sent) > 1)
        np.testing.assert_array_equal(drawn[1], view.rot_matrix)  # skips to the newest view


@pytest.mark.asyncio
async def test_broken_gpu_falls_back_to_the_cpu(sent, gpu):
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await _until(pilot, lambda: gpu.frames)
        gpu.broken = True
        sent.clear()
        app.action_rotate_left()
        await _until(pilot, lambda: sent)
        assert _images(sent[0])[0].max() > 100
        assert app.query_one(MoleculeView)._gpu is None


def _shown_renderer(app: MoltuiApp) -> str:
    """The text in the right corner of the header."""
    header = app.query_one(Header)
    corner = app.query_one("#renderer")
    assert corner.region.right == header.region.right and corner.region.height == 1
    return corner.render_line(0).text.strip()


@pytest.mark.asyncio
async def test_header_names_the_renderer_in_use(sent, gpu, monkeypatch):
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await _until(pilot, lambda: _shown_renderer(app) == "kitty (GPU)")
        gpu.broken = True
        app.action_rotate_left()
        await _until(pilot, lambda: _shown_renderer(app) == "kitty (CPU)")
        monkeypatch.setattr(kitty, "cell_size", lambda: None)  # images became impossible
        app.action_rotate_left()
        await _until(pilot, lambda: _shown_renderer(app) == "braille")


@pytest.mark.asyncio
async def test_header_names_braille():
    app = MoltuiApp(_molecule())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert _shown_renderer(app) == "braille"


@pytest.mark.asyncio
async def test_key_switches_between_kitty_and_braille(sent, gpu):
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        view = app.query_one(MoleculeView)

        def text() -> str:
            return "".join(view.render_line(y).text for y in range(view.size.height))

        await _until(pilot, lambda: _shown_renderer(app) == "kitty (GPU)")
        sent.clear()
        await pilot.press("R")
        await _until(pilot, lambda: _shown_renderer(app) == "braille")
        assert "\U0010eeee" not in text()
        assert [keys["a"] for keys, _ in _commands("".join(sent))] == ["d"]  # image removed
        assert not app.has_class("-kitty")

        sent.clear()
        await pilot.press("R")
        await _until(pilot, lambda: _shown_renderer(app) == "kitty (GPU)")
        assert "\U0010eeee" in text()
        assert len(_images("".join(sent))) == 1
        assert app.has_class("-kitty")


@pytest.mark.asyncio
async def test_switching_to_braille_drops_a_pending_sharp_image(sent):
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await _until(pilot, lambda: sent)
        await pilot.press("l", "R")
        await _until(pilot, lambda: _shown_renderer(app) == "braille")
        sent.clear()
        await pilot.pause(0.5)
        assert sent == []


@pytest.mark.asyncio
async def test_started_in_braille_the_key_turns_images_on(sent, gpu):
    app = MoltuiApp(_molecule(), kitty_available=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert _shown_renderer(app) == "braille" and sent == []
        await pilot.press("R")
        await _until(pilot, lambda: _shown_renderer(app) == "kitty (GPU)")


@pytest.mark.asyncio
async def test_no_switch_where_images_are_impossible(sent):
    app = MoltuiApp(_molecule())
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("R")
        await pilot.pause()
        assert _shown_renderer(app) == "braille" and sent == []
        assert "R" not in app.screen.active_bindings


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_false_matmul_warnings_are_hidden_on_macos(tmp_path, monkeypatch, platform):
    # NumPy < 2.3 warns about correct matrix products on Apple M4 chips.
    path = tmp_path / "mol.xyz"
    path.write_text("1\n\nC 0 0 0\n")

    def run_app(self) -> None:
        warnings.warn("divide by zero encountered in matmul", RuntimeWarning)
        warnings.warn("divide by zero encountered in divide", RuntimeWarning)

    monkeypatch.setattr(MoltuiApp, "run", run_app)
    monkeypatch.setattr(sys, "argv", ["moltui", "--renderer", "braille", str(path)])
    monkeypatch.setattr(sys, "platform", platform)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    messages = [str(warning.message) for warning in caught]
    hidden = [] if platform == "darwin" else ["divide by zero encountered in matmul"]
    assert messages == [*hidden, "divide by zero encountered in divide"]


def test_image_in_shared_memory(monkeypatch):
    shared_memory = pytest.importorskip("multiprocessing.shared_memory")
    pytest.importorskip("_posixshmem")
    monkeypatch.setattr(kitty, "shared_memory", True)
    pixels = np.random.default_rng(0).integers(0, 256, (70, 90, 4), dtype=np.uint8)
    (keys, payload), (placement, _) = _commands(kitty.show_image(pixels, 9, 4))
    assert (keys["t"], keys["f"], keys["s"], keys["v"]) == ("s", "32", "90", "70")
    assert "o" not in keys and placement["U"] == "1"
    # The terminal's part: read it, then remove it.
    memory = shared_memory.SharedMemory(b64decode(payload).decode().lstrip("/"))
    np.testing.assert_array_equal(np.frombuffer(memory.buf, np.uint8, 25200), pixels.ravel())
    memory.close()
    memory.unlink()


@pytest.mark.asyncio
async def test_view_glides_to_where_the_keys_point(sent, gpu, monkeypatch):
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await _until(pilot, lambda: gpu.frames)
        monkeypatch.setattr(kitty, "shared_memory", True)
        monkeypatch.setattr(kitty, "show_image", lambda *_: "")
        view = app.query_one(MoleculeView)
        start, distance = view.rot_matrix, view.camera_distance
        angles = []
        redraw = view._draw_image

        def record(*args):
            turned = view.rot_matrix @ start.T
            angles.append(np.arctan2(turned[0, 2], turned[0, 0]))
            redraw(*args)

        monkeypatch.setattr(view, "_draw_image", record)
        await pilot.press("l", "l")
        await _until(pilot, lambda: view._glide_timer is None)
        assert len(angles) > 4 and np.diff(angles).max() < 0.1  # no jumps
        assert (np.diff(angles) >= 0).all()
        np.testing.assert_allclose(view.rot_matrix, rotation_matrix(0, 0.2, 0) @ start, atol=1e-9)

        # Zooming in and out again ends where it began, also for the export's framing.
        await pilot.press("K")
        await _until(pilot, lambda: view._glide_timer is None)
        assert view.camera_distance == pytest.approx(distance - 0.5)
        await pilot.press("J")
        await _until(pilot, lambda: view._glide_timer is None)
        fitted = _export_camera(view, view.molecule, None, False, (400, 300))
        view.camera_distance = view.fit_distance
        assert _export_camera(view, view.molecule, None, False, (400, 300)) == fitted

        await pilot.press("l", "r")  # reset stops the motion
        assert view._glide_timer is None
        np.testing.assert_allclose(view.rot_matrix, rotation_matrix(0.2, 0.5, 0.0))


@pytest.mark.asyncio
async def test_slow_images_do_not_glide(sent):
    app = MoltuiApp(_molecule(), use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        view = app.query_one(MoleculeView)
        start = view.rot_matrix
        app.action_rotate_right()
        np.testing.assert_allclose(view.rot_matrix, rotation_matrix(0, 0.1, 0) @ start)


_H2_MOLDEN = """[Molden Format]
[Atoms] AU
H 1 1 0.0 0.0 0.0
H 2 1 0.0 0.0 1.4
[GTO]
1 0
s 1 1.0
1.24 1.0

2 0
s 1 1.0
1.24 1.0

[MO]
Ene= -0.5
Spin= Alpha
Occup= 2.0
1 0.7071
2 0.7071
Ene= 0.3
Spin= Alpha
Occup= 0.0
1  0.7071
2 -0.7071
"""


def _triangles(app: MoltuiApp) -> int:
    return sum(len(mesh.faces) for mesh in app.query_one(MoleculeView).isosurfaces)


@pytest.mark.asyncio
async def test_images_get_finer_orbitals(sent, tmp_path):
    path = tmp_path / "h2.molden"
    path.write_text(_H2_MOLDEN)
    data = load_molden_data(path)
    coarse = [
        sum(len(mesh.faces) for mesh in _compute_mo_isosurfaces(data, mo, 0.05)) for mo in (0, 1)
    ]
    app = MoltuiApp(data.molecule, str(path), orbital_data=data, use_kitty=True)
    async with app.run_test(size=(100, 30)) as pilot:
        app.action_next_mo()
        # The rough version is never shown on the way.
        await _until(pilot, lambda: _triangles(app) > 0)
        assert _triangles(app) > 3 * coarse[1]

        # Braille can't show the difference, so it keeps the quick version.
        app.action_toggle_renderer()
        await _until(pilot, lambda: _triangles(app) == coarse[1])
        app.action_toggle_renderer()
        await _until(pilot, lambda: _triangles(app) > 3 * coarse[1])


def test_first_image_has_a_fine_orbital(monkeypatch, tmp_path):
    path = tmp_path / "h2.molden"
    path.write_text(_H2_MOLDEN)
    shown = {}
    monkeypatch.setattr("sys.argv", ["moltui", str(path), "--renderer", "kitty"])
    monkeypatch.setattr("moltui.app.kitty.is_supported", lambda: True)
    monkeypatch.setattr(MoltuiApp, "run", lambda self: shown.update(meshes=self._isosurfaces))
    run()
    coarse = _compute_mo_isosurfaces(load_molden_data(path), 0, 0.05)
    assert len(shown["meshes"][0].faces) > 3 * len(coarse[0].faces)

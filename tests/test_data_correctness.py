#!/usr/bin/env python3
"""Regression tests for inputs that were displayed wrongly or failed without explanation."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest

import moltui.app as app_module
from moltui.app import MoltuiApp, TrajectoryData, VisualPanel
from moltui.elements import Atom, Molecule, get_element
from moltui.gto import parse_molden
from moltui.isosurface import IsosurfaceMesh, extract_isosurfaces
from moltui.parsers import (
    BOHR_TO_ANGSTROM,
    parse_cif,
    parse_cube_data,
    parse_xyz_trajectory,
)

N = 30


def _write_cube(
    tmp_path: Path,
    axes: np.ndarray,
    values: np.ndarray,
    *,
    n_atoms: int = 1,
    mo_line: str = "",
    negative_counts: bool = False,
    scale: float = 1.0,
    header_extra: str = "",
) -> Path:
    origin = -axes.sum(axis=0) * (N - 1) / 2 * scale
    count = -N if negative_counts else N
    lines = ["title", "comment", f"{n_atoms} {origin[0]} {origin[1]} {origin[2]}{header_extra}"]
    lines += [f"{count} {a[0]} {a[1]} {a[2]}" for a in axes * scale]
    lines.append(f"8 8.0 {1.0 * scale} 0.0 0.0")
    if mo_line:
        lines.append(mo_line)
    lines += [" ".join(f"{v:.6e}" for v in values[i : i + 6]) for i in range(0, len(values), 6)]
    path = tmp_path / "test.cube"
    path.write_text("\n".join(lines) + "\n")
    return path


def _grid_points(axes: np.ndarray) -> np.ndarray:
    return (np.indices((N, N, N)).reshape(3, -1).T - (N - 1) / 2) @ axes


# --- cube files ---

SKEWED = np.array([[0.3, 0.0, 0.0], [0.15, 0.26, 0.0], [0.0, 0.05, 0.4]])
LEFT_HANDED = np.array([[0.0, 0.3, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.3]])


@pytest.mark.parametrize("sign", [1, -1])  # positive and negative lobe
@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("axes", [SKEWED, LEFT_HANDED])
def test_isosurface_follows_grid_axes(tmp_path, axes, smooth, sign):
    center = np.array([1.0, 0.5, -0.4])
    values = sign * np.exp(-((_grid_points(axes) - center) ** 2).sum(axis=1))
    cube = parse_cube_data(_write_cube(tmp_path, axes, values))
    (mesh,) = extract_isosurfaces(cube, isovalue=0.3, smooth_normals=smooth)

    offsets = mesh.vertices / BOHR_TO_ANGSTROM - center
    np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), np.sqrt(-np.log(0.3)), atol=0.03)
    radial = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
    assert (mesh.normals * radial).sum(axis=1).min() > 0.97  # normals point out of the lobe
    a, b, c = (offsets[mesh.faces[:, k]] for k in range(3))
    winding = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c)
    assert (winding >= -1e-9).all()  # so do the triangles, or they get culled


def test_cube_with_several_orbitals_reads_the_first(tmp_path):
    axes = np.eye(3) * 0.3
    first = np.exp(-(_grid_points(axes) ** 2).sum(axis=1))
    values = np.column_stack([first, -2 * first]).ravel()
    path = _write_cube(tmp_path, axes, values, n_atoms=-1, mo_line="2 5\n6")
    cube = parse_cube_data(path)
    np.testing.assert_allclose(cube.data.ravel(), first, atol=1e-6)
    assert cube.n_datasets == 2


def test_cube_with_several_values_per_point_reads_the_first(tmp_path):
    axes = np.eye(3) * 0.3
    first = np.exp(-(_grid_points(axes) ** 2).sum(axis=1))
    values = np.column_stack([first, first * 3]).ravel()
    cube = parse_cube_data(_write_cube(tmp_path, axes, values, header_extra=" 2"))
    np.testing.assert_allclose(cube.data.ravel(), first, atol=1e-6)


def test_cube_negative_counts_mean_angstrom(tmp_path):
    axes = np.eye(3) * 0.3
    values = np.exp(-(_grid_points(axes) ** 2).sum(axis=1))
    bohr = parse_cube_data(_write_cube(tmp_path, axes, values))
    angstrom = parse_cube_data(
        _write_cube(tmp_path, axes, values, negative_counts=True, scale=BOHR_TO_ANGSTROM)
    )
    assert angstrom.n_points == (N, N, N)
    np.testing.assert_allclose(angstrom.axes, bohr.axes)
    np.testing.assert_allclose(angstrom.origin, bohr.origin)
    np.testing.assert_allclose(angstrom.molecule.atoms[0].position, bohr.molecule.atoms[0].position)


def test_truncated_cube_reports_what_is_missing(tmp_path):
    path = _write_cube(tmp_path, np.eye(3) * 0.3, np.ones(100))
    with pytest.raises(ValueError, match="expected 27000 values, found 100"):
        parse_cube_data(path)


# --- Molden files ---


def test_molden_omitted_zero_coefficients(tmp_path):
    path = tmp_path / "sparse.molden"
    path.write_text(
        "[Molden Format]\n[Atoms] AU\nH 1 1 0 0 0\nH 2 1 0 0 1.4\n"
        "[GTO]\n1 0\ns 1 1.0\n1.0 1.0\np 1 1.0\n1.0 1.0\n\n2 0\ns 1 1.0\n1.0 1.0\n\n"
        "[MO]\n"
        "Sym= A\nEne= -1\nSpin= Alpha\nOccup= 2\n5 1.0\n"
        "Sym= A\nEne= 1\nSpin= Alpha\nOccup= 0\n1 0.7\n3 0.2\n"
    )
    expected = [[0, 0, 0, 0, 1.0], [0.7, 0, 0.2, 0, 0]]
    np.testing.assert_allclose(parse_molden(path).mo_coefficients.T, expected)


# --- geometry ---


@pytest.mark.parametrize("angle", [60.0, -60.0, 180.0, 0.0])
def test_dihedrals_are_signed(angle):
    # Looking down -z from atom 1 to atom 2, a positive dihedral turns clockwise.
    a = np.radians(angle)
    positions = [(0, 1, 0), (0, 0, 0), (0, 0, -1.4), (np.sin(a), np.cos(a), -1.4)]
    carbon = get_element("C")
    mol = Molecule(
        atoms=[Atom(carbon, np.array(p, dtype=float)) for p in positions],
        bonds=[(0, 1), (1, 2), (2, 3)],
    )
    ((*_, measured),) = mol.get_dihedrals()
    assert measured == pytest.approx(angle)


@pytest.mark.parametrize(
    ("label", "symbol"),
    [("CL1", "Cl"), ("BR2", "Br"), ("FE1", "Fe"), ("Cl1", "Cl"), ("C1", "C"), ("CA1", "C")]
    + [("HO1", "H"), ("CB", "C"), ("Ca1", "Ca")],
)
def test_cif_element_from_label(tmp_path, label, symbol):
    path = tmp_path / "a.cif"
    cell = "".join(f"_cell_length_{k} 9\n" for k in "abc")
    cell += "".join(f"_cell_angle_{k} 90\n" for k in ("alpha", "beta", "gamma"))
    headers = "".join(f"_atom_site_{k}\n" for k in ("label", "fract_x", "fract_y", "fract_z"))
    path.write_text(f"data_x\n{cell}loop_\n{headers}{label} 0.1 0.1 0.1\n")
    assert parse_cif(path).atoms[0].element.symbol == symbol


# --- app behavior ---


def _argon_trajectory(tmp_path):
    path = tmp_path / "npt.xyz"
    path.write_text(
        "".join(
            f'1\nLattice="{a} 0 0 0 {a} 0 0 0 {a}"\nAr 1 1 1\n'  # one cell per frame
            for a in (5.0, 9.0)
        )
    )
    return path, parse_xyz_trajectory(path)


@pytest.mark.asyncio
async def test_trajectory_uses_each_frames_cell(tmp_path):
    path, traj = _argon_trajectory(tmp_path)
    app = MoltuiApp(
        molecule=traj.molecule,
        filepath=str(path),
        trajectory_data=TrajectoryData(frames=traj.frames, lattices=traj.lattices),
    )
    async with app.run_test() as pilot:
        await pilot.pause()
        app._stop_playback()
        app.trajectory_data.frame_index = 0
        app.action_next_animation_step()
        assert app.molecule.lattice[0, 0] == 9.0
        app.action_next_animation_step()
        assert app.molecule.lattice[0, 0] == 5.0


@pytest.mark.asyncio
async def test_failed_export_is_reported(tmp_path, monkeypatch):
    app = MoltuiApp(
        molecule=Molecule([Atom(get_element("O"), np.zeros(3))], []),
        filepath=str(tmp_path / "missing_folder" / "o.xyz"),
    )
    messages = []
    async with app.run_test() as pilot:
        await pilot.pause()
        monkeypatch.setattr(app, "notify", lambda text, **kwargs: messages.append(text))
        await pilot.press("e", "enter")
        for _ in range(100):
            if len(messages) > 1:
                break
            await pilot.pause(0.05)
    assert messages[-1].startswith("Export failed: ")


@pytest.mark.asyncio
async def test_fast_isovalue_changes_end_on_the_latest_surface(monkeypatch):
    class Orbitals:
        molecule = Molecule([Atom(get_element("O"), np.zeros(3))], [])
        n_mos = 1
        mo_energies = np.zeros(1)
        mo_occupations = np.full(1, 2.0)
        mo_symmetries = ["A"]
        mo_spins = ["Alpha"]
        has_mo_energies = has_mo_occupations = True

    def slow_first_surface(orbital_data, mo_idx, isovalue, **kwargs):
        time.sleep(0.3 if isovalue < 0.052 else 0.01)
        shade = int(round(isovalue * 1000))
        return [
            IsosurfaceMesh(np.zeros((3, 3)), np.array([[0, 1, 2]]), np.zeros((3, 3)), (shade, 0, 0))
        ]

    monkeypatch.setattr(app_module, "_compute_mo_isosurfaces", slow_first_surface)
    app = MoltuiApp(molecule=Orbitals.molecule, filepath="o.molden", orbital_data=Orbitals())
    async with app.run_test() as pilot:
        await pilot.pause()
        for isovalue in (0.05, 0.055):
            app.on_visual_panel_isovalue_changed(VisualPanel.IsovalueChanged(isovalue))
            await asyncio.sleep(0.05)
        await asyncio.sleep(1.0)
        assert app._isosurfaces[0].color == (55, 0, 0)

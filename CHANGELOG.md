# Changelog

## Unreleased

- Add an Atoms tab to the geometry sidebar as requested in #24.

## [0.7.0](https://github.com/kszenes/moltui/compare/v0.6.1...v0.7.0) (2026-12-26)


### Features

* add publication-quality PNG export ([#32](https://github.com/kszenes/moltui/issues/32)) ([663e170](https://github.com/kszenes/moltui/commit/663e17047b80b02879aff38806397ffb7bc53583))

## [0.6.1](https://github.com/kszenes/moltui/compare/v0.6.0...v0.6.1) (2026-07-29)


### Bug Fixes

* allow publishing an existing release tag ([317c58d](https://github.com/kszenes/moltui/commit/317c58d57f2089959369e2f5ef3908cf6e0e004f))
* improve atom highlighting ([#28](https://github.com/kszenes/moltui/issues/28)) ([163a38a](https://github.com/kszenes/moltui/commit/163a38ad5a94155eb5b8ed6ce9e708aa81bf402c))
* make release please push to pypi ([0e8347f](https://github.com/kszenes/moltui/commit/0e8347f71273467c9fdca3690b0993095d132ce2))

## [0.6.0](https://github.com/kszenes/moltui/compare/v0.5.2...v0.6.0) (2026-07-27)


### Features

* implement atom tab in geom view ([#25](https://github.com/kszenes/moltui/issues/25)) ([c0c9124](https://github.com/kszenes/moltui/commit/c0c91248a258f7f3f9db6b912d51f945d17eb651))

## [0.5.2](https://github.com/kszenes/moltui/compare/v0.5.1...v0.5.2) (2026-05-03)

### Bug Fixes

- bugfixes in fchk parsing ([#20](https://github.com/kszenes/moltui/issues/20)) ([2d6becd](https://github.com/kszenes/moltui/commit/2d6becd1fecae204edb1e221b7d34e95ff236a34))

## [v0.5.1] 2025-05-02

- Add geometry-only parsing for QC input files from Orca, Q-Chem, Gaussian, NWChem, Turbomole, Molcas, Molpro, MRCC, CFOUR, Psi4, GAMESS, and Jaguar (as suggested by [scohenjanes5](https://github.com/scohenjanes5) in [#9](https://github.com/kszenes/moltui/issues/9) and implemented for Gaussian in [#15](https://github.com/kszenes/moltui/pull/15))

## [v0.5.0] - 2026-05-01

- Add support for periodic lattices via extended XYZ and CIF formats

## [v0.4.2] - 2026-04-28

- Fix Windows spurious line break characters (contributed by [scohenjanes5](https://github.com/scohenjanes5) in [#14](https://github.com/kszenes/moltui/pull/14))

## [v0.4.1] - 2026-04-26

- Adds Gaussian `.fchk` support for geometries, MOs and normal modes

## [v0.4.0] - 2026-04-26

- Add support for TREXIO files (geometry and MOs) (closed [#10](https://github.com/kszenes/moltui/issues/10))
- Improve AO construction caching for faster rendering
- Add integration tests for parsing

## [v0.3.7] - 2026-04-23

- Add animation speed slider (contributed by [@Dpgibney](https://github.com/Dpgibney) in [#11](https://github.com/kszenes/moltui/pull/11))

## [v0.3.6] - 2026-04-21

- Fix Molcas Molden format issue (contributed by [@fra-mazz](https://github.com/fra-mazza) in [#8](https://github.com/kszenes/moltui/pull/8))

## [v0.3.5] - 2026-04-21

- Revert to fast rendering for export

## [v0.3.4] - 2026-04-21

- Fix accidental removed cube visualization
- Fix small rendering gaps in bonds

## [v0.3.3] - 2026-04-21

- Fix broken navigation in visual panel

## [v0.3.2] - 2026-04-21

- Add more vim keys for datatable navigation
- Fix debounce for repeated key presses
- Fix buggy navigation with `n` and `p`

## [v0.3.1] - 2026-04-21

- Recompute bonds on each trajectory frame

## [v0.3.0] - 2026-04-20

- Add multi-XYZ trajectory cycling with geometry panel updates (suggested by [@jonmarks12](https://github.com/jonmarks12) in [#1](https://github.com/kszenes/moltui/pull/1))
- Add normal mode visualizer for Molden files
- Add normal mode support for ORCA `.hess` files
- Update keybindings layout
- Fix geometry panel highlight bug when sorting
- Fix molecule not highlighted when quantity is absent
- Fix descriptive error message for Molden normal-modes

## [v0.2.3] - 2026-04-20

- Add proper support for g shells in Molden files

## [v0.2.2] - 2026-04-20

- Fix support for both spherical and Cartesian MOLDEN formats

## [v0.2.1] - 2026-04-18

- Fix highlighted element lost when sorting tables
- Switch to `hatch-vcs` for automatic versioning

## [v0.2.0] - 2026-04-18

- Add isovalue slider and adjustable isovalue setting
- Add VDW (van der Waals) rendering style
- Add PNG export functionality
- Add visual settings dialog
- Add atom number toggle
- Add visualization side panel
- Add support for ORCA `.gbw` files
- Add support for Z-matrix (`.zmat`) format
- Fix rotation direction

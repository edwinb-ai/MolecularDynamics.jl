# Changelog

Notable changes between versions of MolecularDynamics.jl. Versions follow semantic
versioning; while the version is below 1.0, a minor version (0.x) may break the API.

## [0.12.0] - 2026-12-07

### Upgrading from 0.11

- `fire_minimize!`, and `minimize!` with `method=:FIRE`, now run FIRE 2.0. Every FIRE
  trajectory changes, so minimized configurations can differ from those of 0.11, even with
  the old parameters.
- Passing only `dt_initial` now also sets `dt_max` to ten times `dt_initial`. Pass
  `dt_max` explicitly to keep another ratio. With the default `dt_initial = 0.01`, nothing
  changes.

### Changed

- FIRE is now FIRE 2.0 (Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020)). FIRE
  until 0.11 measured the power `P = F ⋅ v` after the velocity kick, which hid every
  overshoot. FIRE then never reset, kept growing its time step, and diverged on steep
  potentials at its default time steps (#7). Now:
  - `P` is measured with the velocity that brought the system to its position, before
    the kick.
  - When `P ≤ 0`, the system moves back half a step (`halfstepback=true`). The reset step
    also moves, instead of spending a force evaluation without moving.
  - The time step can shrink down to `dt_min` (default `0.02dt_initial`) instead of
    stopping at `dt_initial`.
  - Before step `Nmin`, `P ≤ 0` leaves the time step and the mixing parameter unchanged
    (`initialdelay=true`).
  - FIRE stops with a warning after more than `max_uphill` (default 2000) consecutive
    steps with `P ≤ 0`.
- The FIRE defaults are those of FIRE 2.0 in LAMMPS:
  - `alpha0=0.25` (was 0.1), `f_inc=1.1` (was 1.2), `f_dec=0.5` (was 0.2) and
    `Nmin=20` (was 5);
  - `dt_max=10dt_initial` (was a fixed 0.1);
  - new keywords `dt_min`, `f_alpha`, `initialdelay`, `halfstepback` and `max_uphill`.

## [0.11.2] - 2026-12-07

No changes to the package. The repository now ignores a local `references/` directory.

## [0.11.1] - 2026-12-07

### Fixed

- `fire_minimize!`, and `minimize!` with `method=:FIRE`, no longer throw an `InexactError`
  when FIRE diverges. They stop before a step that would move a particle farther than the
  box height, or as soon as the energy or a force is not finite, and return
  `(energy, false)` with a warning, as when they run out of steps. The warning now also
  gives the reason and reports `F_rms`, like the CG and SD warnings.

## [0.11.0] - 2026-12-07

### Changed

- The core-softened potential in `examples/vibrational_modes.jl` computes its force from
  `tanh` alone, writing sech² as `(1 - tanh)(1 + tanh)`: one transcendental call per pair
  instead of two, about a third less time per MD step, with the same forces to rounding.
  The package source is unchanged from 0.10.0.

## [0.10.0] - 2026-12-04

### Added

- Polak–Ribière conjugate gradient and steepest descent minimizers: `minimize!(...;
  method=:CG)` and `method=:SD`, or `cg_minimize!` and `sd_minimize!` directly, with the
  same contract as `fire_minimize!`. Each iteration searches along one direction for a
  step that satisfies the strong Wolfe conditions; where energy differences are below
  rounding noise, near convergence, the slope alone decides. No particle moves farther
  than `max_displacement` (default `0.1`) in one iteration. Unlike FIRE they have no
  inertia: only a step within that reach can cross a barrier into another basin.
- `fire_minimize!`, `cg_minimize!` and `sd_minimize!` are declared `public`.

## [0.9.0] - 2026-10-01

### Upgrading from 0.8

- `LennardJonesXPLOR(ϵ, σ, r_on, r_cut, tail_correction)` has been removed. Use
  `Smoothed(LennardJones(; epsilon=ϵ, sigma=σ, r_cut, tail_correction); r_on, r_cut,
  switch=:xplor)`, which gives the same energies, forces and tail corrections, or the
  default quintic switch, which also keeps the second derivative continuous.
- `LennardJones` tail corrections now include the factor `ε σ³`: energies and pressures
  with `tail_correction=true` change when `epsilon` or `sigma` differ from 1.
- To compute Hessians, user-defined `evaluate` methods must accept `r::Real` rather than
  only `r::Float64`.

### Added

- `hessian(state, params)`: exact sparse Hessian of the potential energy. ForwardDiff
  computes the radial derivatives of each pair energy through `evaluate`, so user-defined
  potentials need no extra code beyond accepting `r::Real`.
- `normal_modes(H)` (dense, all modes), `lowest_modes(H, k)` (shift-invert Lanczos, for
  large systems) and `participation_ratio(modes, dimension)`.
- `Smoothed(potential; r_on, r_cut, switch=:quintic)` switches any potential off smoothly
  between `r_on` and `r_cut`. The quintic switch keeps the energy, force and second
  derivative continuous; `switch=:xplor` keeps only the energy and force continuous. The
  tail corrections of the wrapped potential, if any, are applied. `initialize_state`
  rejects a cutoff shorter than `r_cut`.
- `examples/vibrational_modes.jl` for the 2D core-softened potential.

### Removed

- `LennardJonesXPLOR`, replaced by `Smoothed` (see above).

### Fixed

- The `LennardJones` tail corrections were missing the factor `ε σ³`, so they were only
  right for `epsilon = sigma = 1`.

### Changed

- The built-in potentials accept any `r::Real` in `evaluate`.
- New dependencies: ForwardDiff, KrylovKit and SparseArrays.

## [0.8.2] - 2026-10-01

### Changed

- The upgrade notes moved from the README to this changelog.

## [0.8.1] - 2026-10-01

### Fixed

- 2D configurations (`init.xyz`, `final.xyz`, `minimized.xyz`) are written in standard
  extended XYZ: a 3×3 `Lattice`, three coordinates with `z = 0` and `pbc="T T F"`. 3D files
  also get `pbc="T T T"`. ASE could not read the previous 2D files. `read_file` still
  reads the old 2D layout, and now accepts any whitespace between columns.
- The README examples run with the current API.

## [0.8.0] - 2026-10-01

### Upgrading from 0.7

- `state.system` (the CellListMap particle system) has been replaced by `state.positions`,
  `state.velocities`, `state.forces`, `state.energy` and `state.virial`. Reading
  `state.system` still works but is deprecated.
- Positions, velocities and forces are vectors of `SVector`s: update an element with
  `x[i] = ...` instead of `x[i] .= ...`.
- During a run positions are only wrapped into the box when the neighbor list is rebuilt;
  they are wrapped again at the end of `run_simulation!` and `minimize!`, and
  `wrapped_positions(state)` returns wrapped copies at any time.
- `LennardJones(; shift=true)` and `LennardJones(; force_shift=true)` now shift the
  potential (they were ignored before).
- LAMMPS trajectories use the LAMMPS box format: orthogonal, restricted triclinic (correct
  tilt factors and bounds), or general triclinic (`abc origin`) for boxes that are not
  upper triangular.

### Added

- `state.system` returns the positions, forces, energy and virial with a deprecation
  warning, so scripts written for 0.7 that read it keep working.
- `fire_minimize!` accepts the `dimension` keyword again (it is ignored).

### Fixed

- `LennardJones` applies `shift` and `force_shift`, computed for the mixed σ of each pair.
  The force-shifted energy had the wrong sign in its linear term.
- LAMMPS dumps of triclinic boxes had swapped `xz` and `yz` tilts and used the lengths of
  the box vectors as bounds. 2D dumps now use the LAMMPS header and span z from -0.5
  to 0.5.

## [0.7.1] - 2026-10-01

### Changed

- Forces are computed with a Verlet neighbor list built from cell lists, rebuilt only
  when a particle has moved more than half the skin (`skin` keyword of
  `initialize_state`, default `0.3`), instead of rebuilding CellListMap cell lists every
  step. It supports 2D and 3D, triclinic boxes, and any box size relative to the cutoff,
  and runs in parallel with Julia threads. On a Lennard-Jones melt this is about 4 times
  faster on one core and matches or beats LAMMPS on 1 and 8 cores.
- Positions, velocities and forces are stored as `SVector`s, and `state.system` was
  removed (read access restored in 0.8.0). CellListMap is no longer a dependency.
- Potentials may overload `evaluate_r2(pot, r2, sigma1, sigma2)` to skip the square
  root; `LennardJones` does.

### Added

- A test suite (`Pkg.test()`), and a benchmark against LAMMPS in `benchmark/`.
- `wrapped_positions(state)`.

### Fixed

- Forces were multiplied by the number of threads in multithreaded runs.
- The first velocity Verlet steps used zero forces.
- Brownian dynamics called undefined functions and shared noise between threads.
- FIRE made all velocities the same object after a reset; `minimize!` now returns
  `(energy, converged)`.
- `LennardJonesXPLOR` could not be evaluated, and its force was wrong.
- `PseudoHS` force and cutoff for diameters other than 1.
- Starting from a configuration file (`from_file`) crashed.

## Earlier versions

See the git history.

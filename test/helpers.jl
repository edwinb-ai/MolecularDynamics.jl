using MolecularDynamics
using StaticArrays
using LinearAlgebra
using Random
using DelimitedFiles: readdlm
using Logging: with_logger, NullLogger
using ForwardDiff: ForwardDiff
import MolecularDynamics: Potential, evaluate

const MD = MolecularDynamics

# Smooth, bounded potential; defines only `evaluate`, so it exercises the `evaluate_r2` fallback
struct Gaussian <: Potential end
evaluate(::Gaussian, r::Real, s1::Real, s2::Real) = (exp(-r^2), 2r * exp(-r^2))

# Non-interacting particles
struct Ideal <: Potential end
evaluate(::Ideal, r::Real, s1::Real, s2::Real) = (0.0, 0.0)

# Pair potential of the 2D quasicrystal forming system, written with `r::Real`
struct CoreSoftened <: Potential end
function evaluate(::CoreSoftened, r::Real, s1::Real, s2::Real)
    (k, δ) = (10.0, 1.35)
    s14 = (s1 / r)^14
    t = tanh(k * (r - δ))
    u = s14 + 0.5 * (1 - t)
    f = 14 * s14 / r + 0.5 * k * (1 - t) * (1 + t)
    return u, f
end

"FCC lattice with `ncell^3` unit cells at number density `rho`; returns positions and box length."
function fcc_positions(ncell, rho)
    a = (4 / rho)^(1 / 3)
    basis = (
        SVector(0.0, 0.0, 0.0),
        SVector(0.5, 0.5, 0.0),
        SVector(0.5, 0.0, 0.5),
        SVector(0.0, 0.5, 0.5),
    )
    positions = [
        a * (SVector{3,Float64}(i, j, k) + b + SVector(0.25, 0.25, 0.25)) for
        i in 0:(ncell - 1) for j in 0:(ncell - 1) for k in 0:(ncell - 1) for b in basis
    ]
    return positions, a * ncell
end

"Triangular lattice of `nx × 2ny` sites with spacing `a`; returns positions and box matrix."
function triangular_positions(nx, ny; a=1.12)
    positions = [
        SVector(a * (i + 0.5 * (j % 2)), a * sqrt(3) / 2 * j) for i in 0:(nx - 1) for
        j in 0:(2ny - 1)
    ]
    return positions, SMatrix{2,2}([nx * a 0.0; 0.0 2ny * a * sqrt(3) / 2])
end

"Energy, virial and forces summed over every periodic image within `cutoff` (O(N² Kᴰ))."
function brute_force(positions, diameters, unitcell, potential, cutoff; K=2)
    D = length(first(positions))
    N = length(positions)
    forces = zeros(SVector{D,Float64}, N)
    energy = 0.0
    virial = 0.0
    shifts = [
        unitcell * SVector{D,Float64}(Tuple(t)) for
        t in CartesianIndices(ntuple(_ -> (-K):K, D))
    ]
    for i in 1:N, j in i:N, shift in shifts
        (i == j && iszero(shift)) && continue
        r = positions[i] - positions[j] - shift
        d = norm(r)
        d < cutoff || continue
        (u, f) = evaluate(potential, d, diameters[i], diameters[j])
        # A particle and its own images: shifts ±t are the same pair
        weight = i == j ? 0.5 : 1.0
        energy += weight * u
        virial += weight * f * d
        forces[i] += f * r / d
        forces[j] -= f * r / d
    end
    return energy, virial, forces
end

"Run the package force routine on fresh copies and return (energy, virial, forces)."
function package_forces(
    positions, diameters, unitcell, potential, cutoff; skin=0.3, nchunks=1, ntasks=1
)
    x = copy(positions)
    images = zeros(SVector{length(first(x)),Int32}, length(x))
    nl = MD.NeighborList(x, unitcell, cutoff; skin=skin, nchunks=nchunks, ntasks=ntasks)
    MD.build!(nl, x, images)
    forces = similar(x)
    (energy, virial) = MD.compute_forces!(forces, x, diameters, potential, nl)
    return energy, virial, forces
end

max_force_error(F, G) = maximum(norm(F[i] - G[i]) for i in eachindex(F, G))

"LJ state on an FCC lattice (optionally jittered) with unit diameters."
function lj_state(
    ncell;
    rho=0.8442,
    jitter=0.0,
    cutoff=2.5,
    skin=0.3,
    seed=1,
    potential=LennardJones(; r_cut=cutoff),
)
    rng = Xoshiro(seed)
    (positions, L) = fcc_positions(ncell, rho)
    positions = [x + jitter * (rand(rng, SVector{3,Float64}) .- 0.5) for x in positions]
    N = length(positions)
    params = Parameters(rho, N, 0.005, potential)
    state = quiet() do
        return initialize_state(
            params,
            mktempdir();
            dimension=3,
            cutoff=cutoff,
            skin=skin,
            rng=rng,
            unitcell=[L, L, L],
            positions=positions,
            diameters=ones(N),
        )
    end
    return state, params, L
end

"State with unit density and time step 0.005 for the given configuration and potential."
function make_state(
    positions, unitcell, potential, cutoff; diameters=ones(length(positions))
)
    D = size(unitcell, 1)
    params = Parameters(1.0, length(positions), 0.005, potential)
    state = quiet() do
        return initialize_state(
            params,
            mktempdir();
            dimension=D,
            cutoff=cutoff,
            unitcell=unitcell,
            positions=positions,
            diameters=diameters,
        )
    end
    return state, params
end

"Positions with the periodic images added back, so they are continuous along a trajectory."
function unwrapped_positions(state)
    return [x + state.unitcell * n for (x, n) in zip(state.positions, state.images)]
end

"Run `f` with logging disabled."
quiet(f) = with_logger(f, NullLogger())

"Read a thermo file written by `run_simulation!` as a matrix (step, energy, temperature, pressure)."
read_thermo(path) = readdlm(path; comments=true)

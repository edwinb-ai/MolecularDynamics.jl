"""
    flat_norm(x) -> Real

Euclidean norm of a vector of `SVector`s, taken over all their components.
"""
flat_norm(x) = sqrt(sum(xi -> sum(abs2, xi), x))

"""
    fire_minimize!(state, params; kwargs...) -> (energy, converged)

Minimize the potential energy in place with FIRE 2.0, the fast inertial relaxation engine
of Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020), a revision of Bitzek et al.,
Phys. Rev. Lett. 97, 170201 (2006). Converges when the root mean square force per degree
of freedom drops below `tol`.

Each step first takes the power `P = F ⋅ v` of the velocity that brought the system to its
current position. While `P > 0` the system moves downhill: after more than `Nmin` such
steps in a row, every step makes the time step `f_inc` times longer, up to `dt_max`, and
the mixing parameter `α` `f_alpha` times smaller. When `P ≤ 0` the system has gone uphill:
the time step becomes `f_dec` times shorter (unless that would take it below `dt_min`),
`α` returns to `alpha0`, the system moves back half a step (with `halfstepback`) and the
velocities are set to zero. Then comes a semi-implicit Euler step with mixing:
`v += dt F`, then `v = (1 - α) v + α |v| F̂`, then `x += dt v`.

Returns `converged = false` with a warning when it runs out of steps, when `P ≤ 0` for
more than `max_uphill` steps in a row, or when it diverges: when the energy or a force is
not finite, or when the next step would move a particle farther than the box height (the
shortest distance between opposite faces). It then stops before that step, so the
positions stay finite. If it diverges, shorten `dt_initial` and `dt_max`.

# Keyword arguments
The defaults are those of FIRE 2.0 in LAMMPS.
- `max_steps=10000`: maximum number of FIRE steps.
- `tol=1e-6`: convergence tolerance for the root mean square force.
- `dt_initial=0.01`: initial time step; the time step of the molecular dynamics is a good
  choice.
- `dt_max=10dt_initial`, `dt_min=0.02dt_initial`: longest and shortest time step.
- `alpha0=0.25`: initial mixing parameter.
- `f_inc=1.1`, `f_dec=0.5`: time step increase and decrease factors.
- `f_alpha=0.99`: decrease factor of the mixing parameter.
- `Nmin=20`: number of downhill steps before the time step may grow.
- `initialdelay=true`: before step `Nmin`, `P ≤ 0` leaves the time step and the mixing
  parameter unchanged.
- `halfstepback=true`: when `P ≤ 0`, move back half a step before stopping.
- `max_uphill=2000`: stop after more than this many consecutive steps with `P ≤ 0`.
- `dimension`: ignored, kept for compatibility (the state knows its dimension).
"""
function fire_minimize!(
    state::SimulationState,
    params::Parameters;
    dimension::Int=state.dimension,
    max_steps::Int=10000,
    tol::Float64=1e-6,
    dt_initial::Float64=0.01,
    dt_max::Float64=10 * dt_initial,
    dt_min::Float64=0.02 * dt_initial,
    alpha0::Float64=0.25,
    f_inc::Float64=1.1,
    f_dec::Float64=0.5,
    f_alpha::Float64=0.99,
    Nmin::Int=20,
    initialdelay::Bool=true,
    halfstepback::Bool=true,
    max_uphill::Int=2000,
)
    (; positions, forces, images, neighbors) = state
    potential = params.potential
    N = length(positions)
    ndof = state.dimension * (N - 1.0)
    # Shortest distance between opposite faces of the box
    box_height = minimum(row -> 1 / norm(row), eachrow(inv(state.unitcell)))

    α = alpha0
    dt = dt_initial
    v = zero(forces)
    # Consecutive steps with P > 0 and with P ≤ 0
    downhill = 0
    uphill = 0
    steps_taken = max_steps
    reason = "step limit reached"

    build!(neighbors, positions, images)
    for step in 1:max_steps
        update!(neighbors, positions, images)
        compute_forces!(state, potential)
        energy = state.energy
        F_norm = flat_norm(forces)
        if !(isfinite(energy) && isfinite(F_norm))
            (steps_taken, reason) = (step - 1, "the energy or a force is not finite")
            break
        end

        if step % 100 == 0
            @info "Step $(step): F_rms = $(F_norm / sqrt(ndof)), energy = $(energy / N)"
        end
        if F_norm / sqrt(ndof) < tol
            build!(neighbors, positions, images)
            return energy, true
        end

        # Power of the velocity that brought the system here, before this step's kick
        P = sum(i -> dot(v[i], forces[i]), eachindex(v, forces))
        if P > 0
            downhill += 1
            uphill = 0
            if downhill > Nmin
                dt = min(dt * f_inc, dt_max)
                α *= f_alpha
            end
        else
            downhill = 0
            uphill += 1
            if uphill > max_uphill
                steps_taken = step - 1
                reason = "P ≤ 0 for more than $(max_uphill) consecutive steps"
                break
            end
            if !(initialdelay && step < Nmin)
                # A decrease below dt_min is skipped, not clamped
                if dt * f_dec >= dt_min
                    dt *= f_dec
                end
                α = alpha0
            end
            if halfstepback && any(!iszero, v)
                # Undo half of the uphill step, with the time step just set, and take the
                # forces there
                @inbounds for i in eachindex(positions, v)
                    positions[i] -= (dt / 2) * v[i]
                end
                update!(neighbors, positions, images)
                compute_forces!(state, potential)
                F_norm = flat_norm(forces)
            end
            fill!(v, zero(eltype(v)))
        end

        # Semi-implicit Euler step, mixing the velocity with the force before the move
        @inbounds for i in eachindex(v, forces)
            v[i] += dt * forces[i]
        end
        v_norm = flat_norm(v)
        if v_norm > 0 && F_norm > 0
            scale = α * (v_norm / F_norm)
            @inbounds for i in eachindex(v, forces)
                v[i] = (1 - α) * v[i] + scale * forces[i]
            end
        end

        # Only a diverging run moves a particle across the box in one step. Stop before
        # it, while wrapping the positions cannot overflow the Int32 image counters.
        Δx_max = dt * sqrt(maximum(vi -> sum(abs2, vi), v))
        if !(Δx_max <= box_height)
            steps_taken = step - 1
            reason =
                "diverging: the next step would move a particle by $(Δx_max), " *
                "more than the box height $(box_height)"
            break
        end

        @inbounds for i in eachindex(positions, v)
            positions[i] += dt * v[i]
        end
    end

    update!(neighbors, positions, images)
    compute_forces!(state, potential)
    build!(neighbors, positions, images)
    F_rms = flat_norm(forces) / sqrt(ndof)

    @warn "FIRE did not converge after $(steps_taken) steps ($(reason)); final F_rms = $(F_rms)"

    return state.energy, false
end

"""
    cg_minimize!(state, params; kwargs...) -> (energy, converged)

Minimize the potential energy in place with the Polak–Ribière conjugate gradient method,
its mixing coefficient clipped at zero. Each iteration searches along one direction for a
step that satisfies the strong Wolfe conditions (see [`line_search!`](@ref)). Converges
when the root mean square force per degree of freedom drops below `tol`.

# Keyword arguments
- `max_steps=10000`: maximum number of search directions.
- `tol=1e-6`: convergence tolerance for the root mean square force.
- `max_displacement=0.1`: largest distance any particle may move in one iteration, in the
  length units of the positions. Lower it to keep long steps from crossing narrow
  barriers into another basin.
"""
function cg_minimize!(state::SimulationState, params::Parameters; kwargs...)
    return line_minimize!(PolakRibiere(), state, params; kwargs...)
end

"""
    sd_minimize!(state, params; kwargs...) -> (energy, converged)

Minimize the potential energy in place by steepest descent: [`cg_minimize!`](@ref) with
every search direction along the force. Slower than conjugate gradient, but with a small
`max_displacement` its steps stay close to the path of steepest descent, which makes it
the reference for the basin a configuration drains into. Takes the same keyword arguments.
"""
function sd_minimize!(state::SimulationState, params::Parameters; kwargs...)
    return line_minimize!(SteepestDescent(), state, params; kwargs...)
end

"""
    PolakRibiere

Conjugate gradient directions, `β = max(0, F ⋅ (F - F_old) / (F_old ⋅ F_old))`.
"""
struct PolakRibiere end

"""
    SteepestDescent

Steepest descent directions, `β = 0`: every search direction is the force.
"""
struct SteepestDescent end

"""
    mixing(rule, F, F_old) -> β

Weight of the previous search direction in the next one, `d = F + β d_prev`.
"""
mixing(::SteepestDescent, F, F_old) = zero(eltype(eltype(F)))

function mixing(::PolakRibiere, F, F_old)
    y = sum(i -> dot(F[i], F[i] - F_old[i]), eachindex(F, F_old))
    return max(zero(y), y / dot(F_old, F_old))
end

label(::PolakRibiere) = "CG"
label(::SteepestDescent) = "SD"

"""
    line_minimize!(rule, state, params; max_steps=10000, tol=1e-6, max_displacement=0.1)

Minimizer behind [`cg_minimize!`](@ref) and [`sd_minimize!`](@ref). Searches along
`d = F + β d_prev`, with `β` from [`mixing`](@ref), and restarts along the force when `d`
does not point downhill or a line search fails. Gives up if a line search along the force
fails.
"""
function line_minimize!(
    rule,
    state::SimulationState{D,T},
    params::Parameters;
    max_steps::Int=10000,
    tol::Real=1e-6,
    max_displacement::Real=0.1,
) where {D,T}
    (; positions, forces, images, neighbors) = state
    potential = params.potential
    N = length(positions)
    ndof = T(D * (N - 1))
    max_move = T(max_displacement)

    build!(neighbors, positions, images)
    compute_forces!(state, potential)
    d = copy(forces)
    F_old = similar(forces)
    curvature = zero(T)
    steepest = true
    stalled = false
    F_rms = flat_norm(forces) / sqrt(ndof)
    step = 0
    while F_rms >= tol && step < max_steps && !stalled
        step += 1
        copyto!(F_old, forces)
        (curvature, found) = line_search!(state, potential, d, max_move, curvature)
        stalled = !found && steepest
        β = found ? mixing(rule, forces, F_old) : zero(T)
        d .= forces .+ β .* d
        # Restart along the force if `d` does not point downhill
        steepest = iszero(β) || dot(d, forces) <= 0
        steepest && (d .= forces)

        F_rms = flat_norm(forces) / sqrt(ndof)
        if step % 100 == 0
            @info "Step $(step): F_rms = $(F_rms), energy = $(state.energy / N)"
        end
    end
    build!(neighbors, positions, images)

    converged = F_rms < tol
    if !converged
        reason = stalled ? "no acceptable step along the force" : "step limit reached"
        @warn "$(label(rule)) did not converge after $(step) steps ($(reason)); final F_rms = $(F_rms)"
    end
    return state.energy, converged
end

# Line search constants: the sufficient decrease and curvature parameters of the strong
# Wolfe conditions, the trials per search, and the energy change, in units of `eps(E)`,
# below which the energy is rounding noise (measured: a few units, at any system size)
const WOLFE_C1 = 1e-4
const WOLFE_C2 = 0.1
const MAX_TRIALS = 20
const ENERGY_NOISE = 1000

"""
    line_search!(state, potential, d, max_move, curvature) -> (curvature, found)

Move `state` along `d` to a step `α` that satisfies the strong Wolfe conditions on
`φ(α) = E(x + α d)`, whose slope is `φ'(α) = -F(x + α d) ⋅ d`, and leave the energy and
forces evaluated there:
- sufficient decrease, `φ(α) <= φ(0) + c₁ α φ'(0)`;
- curvature, `|φ'(α)| <= c₂ |φ'(0)|`.
Energy differences below the rounding noise of the energy pass the first test, so near
convergence the slope alone decides.

No particle moves farther than `max_move`; a step at that cap that still descends is
accepted. The first trial is the Newton step for the `curvature` (`d̂ᵀ H d̂`) found along the
previous direction; secant steps on the slope refine it. Returns the curvature along `d`
and whether a step was found within `MAX_TRIALS` trials. If none was, it returns the
`curvature` given and leaves `state` at the longest step known to satisfy the sufficient
decrease condition, possibly zero.
"""
function line_search!(
    state::SimulationState{D,T}, potential, d, max_move, curvature
) where {D,T}
    E0 = state.energy
    g0 = -dot(state.forces, d)
    dd = dot(d, d)
    α_max = max_move / maximum(norm, d)
    α = curvature > 0 ? min(-g0 / (curvature * dd), α_max) : α_max
    noise = ENERGY_NOISE * eps(T) * abs(E0)
    # The last two steps known to be too short, and the shortest one known to be too long
    (a_prev, g_prev, a, ga) = (zero(T), g0, zero(T), g0)
    (b, gb) = (T(Inf), zero(T))
    x = zero(T)
    for _ in 1:MAX_TRIALS
        (E, g) = move!(state, potential, d, α - x)
        x = α
        decrease = E - E0 <= WOLFE_C1 * α * g0 + noise
        if decrease && (abs(g) <= -WOLFE_C2 * g0 || (g < 0 && α == α_max))
            return (g - g0) / (α * dd), true
        elseif decrease && g < 0
            (a_prev, g_prev, a, ga) = (a, ga, α, g)
        else
            (b, gb) = (α, g)
        end
        α = if isfinite(b)
            interpolate(a, ga, b, gb)
        else
            min(extrapolate(a_prev, g_prev, a, ga), α_max)
        end
    end
    x == a || move!(state, potential, d, a - x)
    return curvature, false
end

# Trial step inside the bracket (a, b): the zero of the secant on the slope when the
# slope changes sign, else the midpoint; at least a tenth of the bracket from either end
function interpolate(a, ga, b, gb)
    α = gb > 0 ? a - ga * (b - a) / (gb - ga) : (a + b) / 2
    return clamp(α, a + (b - a) / 10, b - (b - a) / 10)
end

# Trial step beyond the short step `a`: the zero of the secant on the slope through the
# last two short steps, at most four times `a`
function extrapolate(a_prev, g_prev, a, ga)
    return ga > g_prev ? min(a - ga * (a - a_prev) / (ga - g_prev), 4a) : 4a
end

"""
    move!(state, potential, d, Δα) -> (energy, slope)

Move every particle by `Δα d` and evaluate the forces there. Returns the energy and its
slope `-F ⋅ d` along `d`. Moving by differences of step lengths, rather than restoring
saved positions, stays correct when [`update!`](@ref) wraps the positions into the box.
"""
function move!(state::SimulationState, potential, d, Δα)
    (; positions, forces, images, neighbors) = state
    positions .+= Δα .* d
    update!(neighbors, positions, images)
    compute_forces!(state, potential)
    return state.energy, -dot(forces, d)
end

const MINIMIZERS = (FIRE=fire_minimize!, CG=cg_minimize!, SD=sd_minimize!)

"""
    minimize!(state, params, pathname, dimension; method=:FIRE, save_config="minimized.xyz", kwargs...)

Minimize the energy of `state` in place and append the result to `pathname/save_config`.
`method` is `:FIRE` ([`fire_minimize!`](@ref)), `:CG` (conjugate gradient,
[`cg_minimize!`](@ref)) or `:SD` (steepest descent, [`sd_minimize!`](@ref)); `kwargs` are
forwarded to that function. Returns `(energy, converged)`.
"""
function minimize!(
    state::SimulationState,
    params::Parameters,
    pathname::String,
    dimension::Int;
    method::Symbol=:FIRE,
    save_config::String="minimized.xyz",
    kwargs...,
)
    haskey(MINIMIZERS, method) || error("Unknown minimization method: $method")
    result = MINIMIZERS[method](state, params; kwargs...)

    # Unpack some variables and save the final configuration to file
    unitcell = state.unitcell
    positions = state.positions
    diameters = state.diameters
    n_particles = params.n_particles
    write_to_file(
        joinpath(pathname, save_config),
        0,
        unitcell,
        n_particles,
        positions,
        diameters,
        dimension,
    )

    return result
end

# Root mean square force per degree of freedom, the convergence criterion of the minimizers
function rms_force(state)
    return sqrt(
        sum(f -> sum(abs2, f), state.forces) /
        (state.dimension * (length(state.forces) - 1)),
    )
end

"2D Lennard-Jones state on a jittered triangular lattice."
function triangular_lj_state(; jitter=0.1, seed=1)
    rng = Xoshiro(seed)
    (lattice, unitcell) = triangular_positions(8, 5)
    positions = [x + jitter * (rand(rng, SVector{2,Float64}) .- 0.5) for x in lattice]
    return make_state(positions, unitcell, LennardJones(; r_cut=2.5, force_shift=true), 2.5)
end

"""
Thermal 2D configuration of the steep core-softened potential: a triangular lattice of 80
particles after 2000 NVT steps at T = 0.16, with seeded random numbers.
"""
function thermal_core_softened_state(seed)
    (lattice, unitcell) = triangular_positions(8, 5; a=1.1)
    potential = Smoothed(CoreSoftened(); r_on=1.8, r_cut=2.0)
    (state, params) = make_state(lattice, unitcell, potential, 2.0)
    params = Parameters(params.ρ, params.n_particles, 0.005, potential)
    state.rng = Xoshiro(seed)
    state.velocities = initialize_velocities(0.16, Xoshiro(seed), params.n_particles, 2)
    quiet() do
        redirect_stdout(devnull) do
            run_simulation!(state, params, NVT(0.16, 0.1), 2000, 10^9, mktempdir())
        end
    end
    return state, params
end

const LINE_MINIMIZERS = (MD.cg_minimize!, MD.sd_minimize!)

@testset "Energy minimization" begin
    # A jittered FCC crystal relaxes back to the perfect lattice
    @testset "$method relaxes a jittered FCC crystal" for method in (:FIRE, :CG, :SD)
        (state, params, L) = lj_state(3; jitter=0.1, seed=7)
        (lattice, _) = fcc_positions(3, 0.8442)
        N = params.n_particles
        (E_lattice, _, _) = brute_force(
            lattice, ones(N), state.unitcell, params.potential, 2.5
        )
        dir = mktempdir()
        (energy, converged) = quiet() do
            minimize!(state, params, dir, 3; method=method, tol=1e-8, max_steps=20_000)
        end
        @test converged
        @test energy / N ≈ E_lattice / N rtol = 1e-8
        @test rms_force(state) < 1e-8
        @test isfile(joinpath(dir, "minimized.xyz"))
    end

    @testset "FIRE, CG and SD reach the same minimum" begin
        results = map((MD.fire_minimize!, LINE_MINIMIZERS...)) do minimize
            (state, params, _) = lj_state(3; jitter=0.02, seed=3)
            (energy, converged) = quiet() do
                minimize(state, params; tol=1e-10, max_steps=100_000)
            end
            @test converged
            return energy, unwrapped_positions(state)
        end
        (E_fire, x_fire) = first(results)
        for (energy, x) in results[2:end]
            @test energy ≈ E_fire rtol = 1e-10
            # Equal up to a uniform translation
            Δ = x .- x_fire
            @test maximum(norm, Δ .- Ref(sum(Δ) / length(Δ))) < 1e-8
        end
    end

    @testset "$minimize reaches tol = 1e-10 in 2D and 3D" for minimize in LINE_MINIMIZERS
        for (state, params) in (triangular_lj_state(), lj_state(3; jitter=0.1, seed=7))
            (energy, converged) = quiet() do
                minimize(state, params; tol=1e-10, max_steps=100_000)
            end
            @test converged
            @test rms_force(state) < 1e-10
        end
    end

    @testset "$minimize never raises the energy" for minimize in LINE_MINIMIZERS
        # Each run is the start of the next, longer one; the last ones end converged
        energies = map(1:80) do max_steps
            (state, params, _) = lj_state(3; jitter=0.1, seed=7)
            return first(quiet(() -> minimize(state, params; max_steps, tol=1e-10)))
        end
        # Up to the rounding noise of the energy, which near the minimum decides nothing
        @test all(diff(energies) .<= 1e-12 * abs(energies[1]))
        @test energies[end] < energies[1]
    end

    @testset "$minimize respects max_displacement" for minimize in LINE_MINIMIZERS
        for cap in (0.1, 0.01)
            (state, params, _) = lj_state(3; jitter=0.1, seed=7)
            x0 = unwrapped_positions(state)
            quiet(() -> minimize(state, params; max_steps=1, max_displacement=cap))
            @test maximum(norm, unwrapped_positions(state) .- x0) <= cap * (1 + 1e-12)
        end
    end

    @testset "$minimize reports stopping early" for minimize in LINE_MINIMIZERS
        (state, params, _) = lj_state(3; jitter=0.1, seed=7)
        (energy, converged) = @test_logs (:warn, r"did not converge after 5 steps") minimize(
            state, params; max_steps=5
        )
        @test !converged
        @test isfinite(energy)

        # Below the rounding noise of the forces no step along the force is acceptable
        (state, params, _) = lj_state(3; jitter=1e-3, seed=7)
        (energy, converged) = @test_logs (:warn, r"no acceptable step") match_mode = :any minimize(
            state, params; tol=1e-16, max_steps=10_000
        )
        @test !converged
        @test isfinite(energy)
    end

    @testset "$minimize allocates nothing per iteration" for minimize in (
        MD.fire_minimize!, LINE_MINIMIZERS...
    )
        # Nearly minimized, so the neighbor list is not rebuilt, and tol is out of reach
        function allocations(max_steps)
            (state, params, _) = lj_state(3; jitter=1e-3, seed=7)
            bytes = quiet(() -> @allocated minimize(state, params; max_steps, tol=1e-14))
            return bytes, state.energy
        end
        allocations(2)
        ((bytes_2, E_2), (bytes_20, E_20)) = (allocations(2), allocations(20))
        @test bytes_20 == bytes_2
        @test E_20 < E_2
    end

    @testset "FIRE reports stopping early" begin
        (state, params, L) = lj_state(3; jitter=0.1, seed=7)
        (energy, converged) = quiet() do
            # `dimension` is still accepted for compatibility
            MD.fire_minimize!(state, params; max_steps=5, dimension=3)
        end
        @test !converged
        @test isfinite(energy)

        @test_throws ErrorException quiet() do
            minimize!(state, params, mktempdir(), 3; method=:steepest)
        end
    end

    @testset "FIRE stops when it diverges" begin
        # The first step, dt² F, would carry particles across ~10¹¹ boxes: the image
        # counters would overflow Int32 if the step were taken
        (state, params, _) = lj_state(3; jitter=0.1, seed=7)
        x0 = copy(state.positions)
        (energy, converged) = @test_logs (:warn, r"after 0 steps \(diverging") MD.fire_minimize!(
            state, params; dt_initial=1e5, dt_max=1e5
        )
        @test !converged
        @test isfinite(energy)
        # Stopped before the step, so the configuration is the starting one, wrapped
        @test unwrapped_positions(state) ≈ x0

        # Two particles on top of each other: the energy and forces are not finite
        (positions, unitcell) = triangular_positions(8, 5)
        positions[2] = positions[1]
        (state, params) = make_state(positions, unitcell, LennardJones(; r_cut=2.5), 2.5)
        (energy, converged) = @test_logs (:warn, r"not finite") MD.fire_minimize!(
            state, params
        )
        @test !converged
        @test all(x -> all(isfinite, x), state.positions)
    end

    @testset "FIRE converges on a steep potential at its default time steps" begin
        # FIRE before 2.0 measured the power after the velocity kick, missed every
        # overshoot and diverged on all three configurations (issue #7)
        for seed in 1:3
            (state, params) = thermal_core_softened_state(seed)
            (E_cg, _) = quiet(() -> MD.cg_minimize!(deepcopy(state), params; tol=1e-10))
            (energy, converged) = quiet(() -> MD.fire_minimize!(state, params; tol=1e-10))
            @test converged
            @test rms_force(state) < 1e-10
            @test energy ≈ E_cg rtol = 1e-10
        end
    end

    @testset "FIRE with halfstepback = $back" for back in (true, false)
        @testset "and initialdelay = $delay" for delay in (true, false)
            (state, params, _) = lj_state(3; jitter=0.1, seed=7)
            (E_cg, _) = quiet(() -> MD.cg_minimize!(deepcopy(state), params; tol=1e-10))
            (energy, converged) = quiet() do
                MD.fire_minimize!(
                    state, params; tol=1e-10, halfstepback=back, initialdelay=delay
                )
            end
            @test converged
            @test energy ≈ E_cg rtol = 1e-10
        end
    end

    @testset "FIRE stops after max_uphill steps with P ≤ 0" begin
        # The first step starts at rest, so its power is zero
        (state, params, _) = lj_state(3; jitter=0.1, seed=7)
        (energy, converged) = @test_logs (:warn, r"after 0 steps \(P ≤ 0 for more than 0") MD.fire_minimize!(
            state, params; max_uphill=0
        )
        @test !converged
        @test isfinite(energy)
    end
end

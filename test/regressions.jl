@testitem "Regressions" begin
    using Test
    using JuMP: JuMP
    using NonconvexCore:
        Model,
        Solution,
        ConvergenceState,
        getresiduals,
        assess_convergence!,
        correctsolution!,
        set_objective_multiple!,
        ScaledKKTCriteria,
        KKTCriteria,
        IpoptCriteria,
        GenericCriteria,
        Tolerance,
        DictModel,
        tovecmodel,
        getinit,
        getdim,
        addvar!,
        getineqconstraints,
        value_jacobian,
        VectorOfFunctions,
        @params

    # Regression tests for bugs found in the static audit.

    @testset "Regression tests" begin
        @testset "Constraint-free models" begin
            m = Model(x -> sum(x .^ 2))
            addvar!(m, [1.0, 1.0], [2.0, 2.0])
            vm, x0, _ = tovecmodel(m)
            # Empty VectorOfFunctions calls return a typed empty vector.
            g = getineqconstraints(vm)(x0)
            @test g isa Vector{Float64}
            @test isempty(g)
            # getresiduals does not crash on empty g (previously threw
            # ArgumentError: cannot construct a value of type Union{}).
            convstate = ConvergenceState{Float64}()
            s = Solution(
                x0 .+ 1, x0, Float64[], 2.0, 3.0, [2.0, 2.0], g, zeros(0, 2), convstate
            )
            for criteria in (GenericCriteria(), KKTCriteria(), IpoptCriteria())
                Δx, Δf, infeas, f = getresiduals(s, vm, criteria)
                @test infeas == 0.0
            end
        end

        @testset "Fixed-variable KKT normal cone" begin
            m = Model(x -> -x[1])
            addvar!(m, [0.0], [0.0])
            vm, x0, _ = tovecmodel(m)
            convstate = ConvergenceState{Float64}()
            s = Solution(
                x0,
                x0,
                Float64[],
                0.0,
                0.0,
                [-1.0],
                Float64[],
                zeros(0, 1),
                convstate,
            )
            _, residual, _, _ = getresiduals(s, vm, KKTCriteria())
            @test residual == 0.0
            _, residual_ipopt, _, _ = getresiduals(s, vm, IpoptCriteria())
            @test residual_ipopt == 0.0
        end

        @testset "VectorOfFunctions constructor" begin
            vof = VectorOfFunctions(())
            @test isempty(vof([1.0, 2.0]))
            @test getdim(vof) == 0
        end

        @testset "ScaledKKTCriteria with negative objective multiple" begin
            m = Model(x -> x[1]^2 + x[2]^2)
            addvar!(m, [-1.0, -1.0], [1.0, 1.0])
            vm, x0, _ = tovecmodel(m)
            set_objective_multiple!(vm, -1.0)
            convstate = ConvergenceState{Float64}()
            g = getineqconstraints(vm)(x0)
            s = Solution(
                [0.5, 0.5],
                [0.0, 0.0],
                Float64[],
                2.0,
                3.0,
                [100.0, 100.0],
                g,
                zeros(0, 2),
                convstate,
            )
            # A solution far from optimal must not be flagged as converged when
            # the objective multiple is negative (maximization).
            assess_convergence!(s, vm, Tolerance(kkt=1e-10), ScaledKKTCriteria(), false, 1)
            @test !s.convstate.converged
            @test s.convstate.kkt_residual >= 0
        end

        @testset "One-sided bounds in JuMP conversion" begin
            jm = JuMP.Model()
            JuMP.@variable(jm, -Inf <= y <= 5)
            JuMP.@objective(jm, Min, 1.0 * y)
            dm = DictModel(jm)
            # Initial value should be ub - 1 = 4, not lb - 1 = -Inf.
            @test getinit(dm)[:y] == 4.0
        end

        @testset "value_jacobian with plain functions" begin
            val, jac = value_jacobian(x -> [x[1]^2, x[2]], [3.0, 4.0])
            @test val == [9.0, 4.0]
            @test jac == [6.0 0.0; 0.0 1.0]
        end

        @testset "@params with no fields" begin
            @eval @params struct EmptyParamsTest end
            @test EmptyParamsTest() isa EmptyParamsTest
        end

        @testset "correctsolution! fallback" begin
            m = Model(x -> x[1]^2)
            addvar!(m, [1.0], [2.0])
            vm, x0, _ = tovecmodel(m)
            g = getineqconstraints(vm)(x0)
            convstate = ConvergenceState{Float64}()
            s = Solution(x0 .+ 1, x0, 1.0, 2.0, 3.0, nothing, g, nothing, convstate)
            @test correctsolution!(s, vm, nothing) === s
        end
    end
end

@testitem "Feasibility includes integer and legacy semidefinite domains" begin
    using NonconvexCore, Test

    integer_model = Model(x -> sum(abs2, x))
    addvar!(integer_model, [0.0, 0.0], [1.0, 3.0]; integer=[true, true])
    integer_vm, _, _ = NonconvexCore.tovecmodel(integer_model)
    @test isfeasible(integer_vm, [1.0, 2.0])
    @test !isfeasible(integer_vm, [0.5, 2.0])
    @test !isfeasible(integer_vm, [0.5, 2.0]; ctol=1.0)
    @test !isfeasible(integer_vm, [1.0, 2.5])
    @test !isfeasible(integer_vm, [NaN, 2.0])
    @test !isfeasible(integer_vm, [1.0])
    @test_throws ArgumentError isfeasible(integer_vm, [1.0, 2.0]; ctol=-1.0)
    @test_throws ArgumentError isfeasible(integer_vm, [1.0, 2.0]; itol=-1.0)

    psd_model = Model(x -> x[1]^2)
    addvar!(psd_model, [-2.0], [2.0])
    add_sd_constraint!(psd_model, x -> [x[1] - 1.0;;])
    psd_vm, _, _ = NonconvexCore.tovecmodel(psd_model)
    @test isfeasible(psd_vm, [1.0])
    @test !isfeasible(psd_vm, [0.0])

    set_model = Model(x -> sum(abs2, x))
    add_set_variable!(set_model, Simplex(2); init=[0.5, 0.5])
    set_vm, _, _ = NonconvexCore.tovecmodel(set_model)
    @test isfeasible(set_vm, [0.25, 0.75])
    @test !isfeasible(set_vm, [0.25, 0.5])
end

@testitem "Regression: multi-scalar chunks and integer flags (#48)" begin
    using NonconvexCore, Test
    # addvar! with multi-scalar chunks used to default the integer flags to
    # one per chunk while the bounds flatten to one per scalar, breaking
    # checksubproblem! with a broadcast dimension mismatch.
    model = Model(x -> 0.0)
    addvar!(model, [fill(-Inf, 1), zeros(2)], [fill(Inf, 1), fill(Inf, 2)])
    add_sd_constraint!(model, x -> [x[1]^2 + 1.0 0.0; 0.0 x[2] + 1.0], 2)
    vm, x0, _ = NonconvexCore.tovecmodel(model)
    @test length(vm.integer) == 3
    struct ChunkSolver <: NonconvexCore.AbstractOptimizer end
    NonconvexCore.solver_capabilities(::ChunkSolver) = ConstraintCapabilities(
        linear_eq=true,
        nonlinear_eq=true,
        linear_ineq=true,
        nonlinear_ineq=true,
        linear_sd=true,
        nonlinear_sd=true,
        box=true,
        continuous=true,
        binary=true,
        integer=true,
        infinite_bounds=true,
    )
    @test NonconvexCore.checksubproblem!(vm, ChunkSolver()) === nothing
end

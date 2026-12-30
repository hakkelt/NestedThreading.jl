@testitem "@budgeted computes the budget from the trip count" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    const NT = NestedThreading
    Probe.reset!()

    n = NT.capacity()

    seen = zeros(Int, 2n)
    @budgeted Threads.@threads for j in 1:(2n)
        seen[j] = Probe.VALUE[]
    end
    @test all(==(1), seen)                    # the loop already saturates the machine
    @test Probe.VALUE[] == 16

    seen2 = zeros(Int, 1)
    @budgeted Threads.@threads for j in 1:1
        seen2[j] = Probe.VALUE[]
    end
    @test seen2[1] == n                       # single item: the body may use everything
end

@testitem "the range expression is evaluated exactly once" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    Probe.reset!()

    evals = Ref(0)
    mkrange() = (evals[] += 1; 1:4)

    out = zeros(Int, 4)
    @budgeted_threads for j in mkrange()
        out[j] = j
    end
    @test evals[] == 1
    @test out == 1:4

    evals[] = 0
    out2 = zeros(Int, 4)
    @budgeted_threads threads = false for j in mkrange()
        out2[j] = j
    end
    @test evals[] == 1                        # also once on the sequential branch
    @test out2 == 1:4
end

@testitem "@budgeted_threads switch" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    const NT = NestedThreading
    Probe.reset!()

    n = NT.capacity()

    budgets = zeros(Int, 2)
    @budgeted_threads for j in 1:2
        budgets[j] = Probe.VALUE[]
    end
    @test all(==(max(1, n ÷ 2)), budgets)

    # threads = false runs sequentially *and* restricts inner libraries to one thread.
    budgets2 = zeros(Int, 2)
    tids = zeros(Int, 2)
    @budgeted_threads threads = false for j in 1:2
        budgets2[j] = Probe.VALUE[]
        tids[j] = Threads.threadid()
    end
    @test all(==(1), budgets2)
    @test length(unique(tids)) == 1
    @test Probe.VALUE[] == 16

    # The switch is a runtime expression, not a literal.
    flag = false
    tids2 = zeros(Int, 4)
    @budgeted_threads threads = flag for j in 1:4
        tids2[j] = Threads.threadid()
    end
    @test length(unique(tids2)) == 1
end

@testitem "@budgeted accepts macro chains" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    const NT = NestedThreading
    Probe.reset!()

    out = zeros(Int, 4)
    @budgeted Threads.@threads :static for j in 1:4
        @inbounds out[j] = Probe.VALUE[]
    end
    @test all(==(max(1, NT.capacity() ÷ 4)), out)

    # A runtime (non-literal) range works, since the budget is computed at runtime.
    len = 2
    out2 = zeros(Int, len)
    @budgeted Threads.@threads for j in 1:len
        out2[j] = Probe.VALUE[]
    end
    @test all(==(max(1, NT.capacity() ÷ 2)), out2)
end

@testitem "malformed input is rejected at expansion" tags = [:macros] begin
    using NestedThreading

    expand(str) = macroexpand(@__MODULE__, Meta.parse(str))

    @test_throws "expected a `for` loop, optionally wrapped in macros, got" expand(
        "@budgeted Threads.@threads 1 + 1"
    )
    @test_throws "`@budgeted_threads` expected a `for` loop" expand(
        "@budgeted_threads while true; break; end"
    )
    # Multiple iteration specs have an ambiguous trip count.
    @test_throws "only a single `for x in range` iteration spec is supported" expand(
        "@budgeted_threads for i in 1:2, j in 1:2; nothing; end"
    )
    # `@budgeted` needs a loop *construct*; a bare `for` would silently be sequential.
    @test_throws "`@budgeted` expects a parallel loop construct" expand(
        "@budgeted for i in 1:2; nothing; end"
    )
    # An unrecognised keyword argument is an error, not silently ignored.
    @test_throws "the switch is `threads = <Bool>`" expand(
        "@budgeted_threads thread = true for i in 1:2; nothing; end"
    )

    # ...and the well-formed shapes do expand.
    @test expand("@budgeted Threads.@threads for i in 1:2; nothing; end") isa Expr
    @test expand("@budgeted_threads threads = f() for i in 1:2; nothing; end") isa Expr
end

@testitem "loop macros forward the options of the macro they emit" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    import Polyester
    Probe.reset!()

    expand(str) = macroexpand(@__MODULE__, Meta.parse(str); recursive = false)
    contains_arg(ex, arg) = ex == arg || (ex isa Expr && any(a -> contains_arg(a, arg), ex.args))

    # The schedule reaches `Threads.@threads`, the options reach `@batch`, in either order
    # relative to the `threads =` switch, and the switch itself is not forwarded.
    ex = expand("@budgeted_threads :static threads = flag for i in 1:2; nothing; end")
    @test contains_arg(ex, QuoteNode(:static))
    @test !contains_arg(ex, :(threads = flag))
    ex = expand("@budgeted_batch threads = flag minbatch = 64 per = core for i in 1:2; nothing; end")
    @test contains_arg(ex, :(minbatch = 64)) && contains_arg(ex, :(per = core))
    @test !contains_arg(ex, :(threads = flag))

    for flag in (true, false)
        out = zeros(Int, 8)
        tids = zeros(Int, 8)
        @budgeted_threads :static threads = flag for i in 1:8
            out[i] = Probe.VALUE[]
            tids[i] = Threads.threadid()
        end
        @test all(==(flag ? max(1, NestedThreading.capacity() ÷ 8) : 1), out)
        flag || @test length(unique(tids)) == 1

        # `minbatch` above the trip count keeps `@batch` on the calling thread.
        out = zeros(Int, 8)
        tids = zeros(Int, 8)
        @budgeted_batch minbatch = 1000 threads = flag for i in 1:8
            out[i] = i
            tids[i] = Threads.threadid()
        end
        @test out == 1:8
        @test length(unique(tids)) == 1
    end
    if NestedThreading.capacity() > 1
        tids = zeros(Int, 64 * NestedThreading.capacity())
        @budgeted_batch per = thread for i in eachindex(tids)
            tids[i] = Threads.threadid()
        end
        @test length(unique(tids)) > 1
    end
    @test Probe.VALUE[] == 16

    # An option the emitted macro does not know is rejected by it, at expansion.
    full(str) = macroexpand(@__MODULE__, Meta.parse(str))
    @test_throws "unsupported schedule argument" full(
        "@budgeted_threads :nonsense for i in 1:2; nothing; end"
    )
    @test_throws "the switch is `threads = <Bool>`" full(
        "@budgeted_threads thread = true for i in 1:2; nothing; end"
    )
    # The loop comes last.
    @test_throws "expects the loop last" expand(
        "@budgeted_threads for i in 1:2; nothing; end :static"
    )
end

@testitem "a chain that already parallelizes is rejected" tags = [:macros] begin
    using NestedThreading
    import Polyester

    # A user macro whose name merely *contains* a listed one, to pin down that the check
    # matches the macro's own name rather than a substring.
    macro my_batch(ex)
        esc(ex)
    end

    expand(str) = macroexpand(@__MODULE__, Meta.parse(str))

    # `@budgeted_threads` emits `Threads.@threads` itself, so a chain containing another
    # parallel loop macro would parallelize the same loop twice — `@budgeted_threads
    # Polyester.@batch for ...` expands to `Polyester.@batch Threads.@threads for ...`.
    for str in (
            "@budgeted_threads Threads.@threads for i in 1:2; nothing; end",
            "@budgeted_threads Polyester.@batch for i in 1:2; nothing; end",
            "@budgeted_threads @inbounds Threads.@threads for i in 1:2; nothing; end",
            "@budgeted_batch Polyester.@batch for i in 1:2; nothing; end",
            "@budgeted_batch Threads.@threads for i in 1:2; nothing; end",
            "@budgeted_threads threads = false @distributed for i in 1:2; nothing; end",
        )
        # The message points at the fix rather than just failing.
        @test_throws r"emits `[^`]+` itself, but the loop is already wrapped in .*Use `@budgeted " expand(
            str
        )
    end

    # Body-level macros distribute no iterations and are still accepted. (`@simd` is not
    # among them in practice: the chain is rebuilt *around* the emitted parallel loop, and
    # `@simd` insists on being handed a bare `for`. Use `@budgeted` for that combination.)
    @test expand("@budgeted_threads @inbounds for i in 1:2; nothing; end") isa Expr
    @test expand("@budgeted_batch @inbounds for i in 1:2; nothing; end") isa Expr
    # A user macro whose name merely contains a listed one is not caught: the match is on
    # the macro's own name with any module path stripped, not a substring search.
    @test expand("@budgeted_threads @my_batch for i in 1:2; nothing; end") isa Expr

    # `@budgeted` is the escape hatch, and it still accepts exactly these constructs.
    @test expand("@budgeted Polyester.@batch minbatch = 64 for i in 1:2; nothing; end") isa Expr
end

@testitem "@budgeted_batch does not disable its own loop" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    import Polyester
    const NT = NestedThreading
    Probe.reset!()

    n = NT.capacity()
    tids = zeros(Int, 64 * n)
    @budgeted_batch for i in eachindex(tids)
        tids[i] = Threads.threadid()
    end
    @test Probe.VALUE[] == 16
    if n > 1
        @test length(unique(tids)) > 1        # the batch loop really ran in parallel
    end

    # A nested Polyester loop is switched off inside any restricted scope, regardless of how
    # much headroom the budget nominally leaves. Limiting it proportionally instead was
    # measured 320x worse in the saturated regime; see the PolyesterWeave extension.
    nested_threads(trip) = begin
        distinct = zeros(Int, trip)
        @budgeted_threads for j in 1:trip
            acc = zeros(Int, 64 * n)
            Polyester.@batch for k in eachindex(acc)
                acc[k] = Threads.threadid()
            end
            distinct[j] = length(unique(acc))
        end
        distinct
    end

    # Outer loop saturates the machine (budget 1).
    @test all(==(1), nested_threads(n))
    # Outer loop uses 2 of n threads (budget n ÷ 2) — still off, deliberately.
    n >= 4 && @test all(==(1), nested_threads(2))
end

@testitem "@budgeted_batch switch and chains" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    import Polyester
    Probe.reset!()

    out = zeros(Int, 8)
    @budgeted_batch threads = false for i in 1:8
        out[i] = Probe.VALUE[]
    end
    @test all(==(1), out)

    acc = zeros(Int, 8)
    @budgeted @inbounds Polyester.@batch for i in 1:8
        acc[i] = i
    end
    @test acc == 1:8

    # `@budgeted` over a chain containing `@batch` must auto-exclude the :polyester pool:
    # the loop being budgeted *is* the Polyester consumer, so guarding it would serialize
    # the very loop the macro was asked to parallelize. The trip count here is well above
    # capacity(), so the budget is 1 and the guard would fire if it were not excluded.
    n = NestedThreading.capacity()
    tids = zeros(Int, 64 * n)
    @budgeted @inbounds Polyester.@batch for i in eachindex(tids)
        tids[i] = Threads.threadid()
    end
    n > 1 && @test length(unique(tids)) > 1
    @test Probe.VALUE[] == 16                 # ...while counted pools were still budgeted
end

@testitem "the loop macros quiesce foreign pools, and never Polyester around @batch" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    import Polyester
    Probe.reset!()

    # A `Threads.@threads` region must not open while another library's workers are still
    # spinning on Julia's threads, so the macros that emit one ask them to let go first.
    out = zeros(Int, 8)
    @budgeted_threads for i in 1:8
        out[i] = i
    end
    @test out == 1:8
    @test Probe.quiesce_count() == 1

    @budgeted Threads.@threads for i in 1:8
        out[i] = 2i
    end
    @test Probe.quiesce_count() == 2

    # `@budgeted_batch`, and `@budgeted` over a `@batch`, run on Julia's threads too, so other
    # pools are quiesced around them. Polyester is not: they are its own regions, and asking
    # it to park the workers it is about to use again would be pure overhead. The same
    # `exclude = (:polyester,)` that keeps its guard off keeps its quiesce off.
    @budgeted_batch for i in 1:8
        out[i] = 3i
    end
    @test Probe.quiesce_count() == 3

    @budgeted @inbounds Polyester.@batch for i in 1:8
        out[i] = 4i
    end
    @test Probe.quiesce_count() == 4
    @test out == 4 .* (1:8)

    for ex in (
            :(
                @budgeted_batch for i in 1:8
                end
            ),
            :(
                @budgeted Polyester.@batch for i in 1:8
                end
            ),
        )
        expansion = string(macroexpand(@__MODULE__, ex))
        @test occursin("_quiesce_foreign_pools((:polyester,))", expansion)
    end
    NestedThreading._quiesce_foreign_pools((:probe_quiesce,))
    @test Probe.quiesce_count() == 4

    # The sequential branch opens no parallel region at all.
    @budgeted_threads threads = false for i in 1:8
        out[i] = 5i
    end
    @test Probe.quiesce_count() == 4
end

@testitem "generic axes: loop macros over offset and view ranges" tags = [:macros] begin
    using NestedThreading, OffsetArrays, Polyester
    const NT = NestedThreading

    x = collect(1.0:10.0)
    @testset "$name" for (name, a) in
        (("offset", OffsetArray(x, -3)), ("view", view(x, 2:9)))
        @test NT.budget_for(a) == NT.budget_for(collect(a))

        # Every index is visited exactly once, keyed by the array's own indices.
        for mk in (:threads, :batch)
            hits = OffsetArray(zeros(Int, length(a)), axes(a))
            if mk === :threads
                @budgeted_threads for i in eachindex(a)
                    hits[i] += 1
                end
            else
                @budgeted_batch for i in eachindex(a)
                    hits[i] += 1
                end
            end
            @test all(==(1), hits)
        end

        # Iterating the values directly sees every element.
        s = Threads.Atomic{Float64}(0.0)
        @budgeted_threads for v in a
            Threads.atomic_add!(s, v)
        end
        @test s[] == sum(a)
        s[] = 0.0
        @budgeted_batch for v in a
            Threads.atomic_add!(s, v)
        end
        @test s[] == sum(a)
    end
end

@testitem "@budgeted_team budgets, quiesces and restores" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    import ThreadTeams
    Probe.reset!()
    n = NestedThreading.capacity()

    evals = Ref(0)
    mkrange(r) = (evals[] += 1; r)
    for trip in (1, 2, 2n)
        evals[] = 0
        seen = zeros(Int, trip)
        result = @budgeted_team for i in mkrange(1:trip)
            seen[i] = Probe.VALUE[]
        end
        @test result === nothing
        @test all(==(max(1, n ÷ trip)), seen)
        @test evals[] == 1
        @test Probe.VALUE[] == 16
    end
    @test Probe.quiesce_count() == 3

    @budgeted_team for i in 1:0
        error("the body of an empty loop ran")
    end
    @test_throws "body failed" @budgeted_team for i in 1:n
        error("body failed")
    end
    @test Probe.VALUE[] == 16
end

@testitem "@budgeted_team switch, options and chains" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    import ThreadTeams
    Probe.reset!()
    n = NestedThreading.capacity()

    # Without a switch the static schedule gives every worker a block.
    if n > 1
        workers = zeros(Int, n)
        @budgeted_team for i in 1:n
            workers[i] = Threads.threadid()
            t = time_ns()
            while time_ns() - t < 5_000_000
            end
        end
        @test length(unique(workers)) > 1
    end

    for flag in (true, false)
        hits, budgets, tids = zeros(Int, 100), zeros(Int, 100), zeros(Int, 100)
        @budgeted_team schedule = :steal threads = flag grain = 3 for i in eachindex(hits)
            hits[i] += 1
            budgets[i] = Probe.VALUE[]
            tids[i] = Threads.threadid()
        end
        @test all(==(1), hits)
        @test all(==(flag ? max(1, n ÷ 100) : 1), budgets)
        flag || @test length(unique(tids)) == 1

        # Macros in the chain wrap a plain `for` loop, which `@simd` insists on.
        out = zeros(Int, 100)
        @budgeted_team threads = flag @inbounds @simd for i in eachindex(out)
            out[i] = 2i
        end
        @test out == 2:2:200
    end
    @test Probe.VALUE[] == 16

    # Nested in a `Threads.@threads` loop, the team is not used and the loop still completes.
    totals = zeros(Int, 2n)
    @budgeted_threads for j in eachindex(totals)
        out = zeros(Int, 50)
        @budgeted_team for i in eachindex(out)
            out[i] = i
        end
        totals[j] = sum(out)
    end
    @test all(==(1275), totals)
end

@testitem "@budgeted_team over generic ranges" tags = [:macros] begin
    using NestedThreading, OffsetArrays
    import ThreadTeams

    x = collect(1.0:60.0)
    @testset "$name" for (name, a) in (
            ("offset", OffsetArray(x, -3)), ("view", view(x, 2:59)),
            ("offset matrix", OffsetArray(reshape(x, 6, 10), -2, 4)),
            ("permuted matrix", PermutedDimsArray(reshape(x, 6, 10), (2, 1))),
        )
        for indices in (eachindex(a), CartesianIndices(a))
            hits = fill!(similar(a, Int), 0)
            @budgeted_team for i in indices
                hits[i] += 1
            end
            @test all(==(1), hits)
        end
        s = Threads.Atomic{Float64}(0.0)
        @budgeted_team for v in a
            Threads.atomic_add!(s, v)
        end
        @test s[] == sum(a)
    end
    steps = Threads.Atomic{Int}(0)
    @budgeted_team for i in 10:-3:1
        Threads.atomic_add!(steps, i)
    end
    @test steps[] == 10 + 7 + 4 + 1

    @test_throws "needs an `AbstractArray`" @budgeted_team for i in (k for k in 1:3)
    end
end

@testitem "@budgeted_team rejects malformed input" tags = [:macros] begin
    using NestedThreading

    expand(str) = macroexpand(@__MODULE__, Meta.parse(str); recursive = false)

    @test_throws "are keywords, such as" expand("@budgeted_team :steal for i in 1:2; end")
    @test_throws "emits `ThreadTeams.foreach_range` itself" expand(
        "@budgeted_team Threads.@threads for i in 1:2; end"
    )
    @test_throws "already wrapped in `@tasks`" expand(
        "@budgeted_threads OhMyThreads.@tasks for i in 1:2; end"
    )
    @test_throws "only a single `for x in range`" expand(
        "@budgeted_team for i in 1:2, j in 1:2; end"
    )
end

@testitem "@budgeted hands back the value of the loop" tags = [:macros] setup = [Probe] begin
    using NestedThreading
    import OhMyThreads
    Probe.reset!()

    total = @budgeted OhMyThreads.@tasks for i in 1:10
        @set reducer = +
        i
    end
    @test total == 55
    @test Probe.quiesce_count() == 1
    @test Probe.VALUE[] == 16
end

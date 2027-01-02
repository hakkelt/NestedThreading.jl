# Precompile threaded code

Julia precompiles a package in a process with one thread. Code behind `Threads.nthreads() > 1` is
therefore never compiled by a precompile workload, and the first threaded call in a session has to
compile it.

Ask [`NestedThreading.planned_nthreads`](@ref) for the count instead:

```julia
using NestedThreading: @budgeted_threads, planned_nthreads

function scale!(y, x)
    if planned_nthreads() > 1 && length(x) >= 2^16
        @budgeted_threads for i in eachindex(y, x)
            y[i] = 2 * x[i]
        end
    else
        y .= 2 .* x
    end
    return y
end
```

and run the workload twice, the second time as if there were several threads:

```julia
using NestedThreading: with_planned_nthreads
using PrecompileTools: @compile_workload

@compile_workload begin
    workload()
    with_planned_nthreads(workload, 4)
end
```

Outside of precompilation `planned_nthreads()` is `Threads.nthreads()`, and
[`NestedThreading.with_planned_nthreads`](@ref) throws.

!!! note "Sizes still count"
    The workload must also pass the size thresholds of the threaded code, here `2^16` elements.

!!! warning "Do not let Julia infer the workload as a whole"
    Julia skips calls with unknown argument types in top-level code, but not in a function such as
    `workload`. Where the types of its variables cannot be inferred, it compiles the calls for
    abstract types too, which can make the package image several times larger and very slow to
    load. Call the functions of the workload with `Base.invokelatest` if that happens.

!!! warning "Keep the count out of constants"
    A count stored in a `const`, or used by a `@generated` function or a macro, is stored in the
    package image. Call `planned_nthreads()` when the code runs.

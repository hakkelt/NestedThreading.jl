# Loop macros.
#
# Design note: every macro here wraps *the loop*, not the loop body. One budget scope per
# loop, entered before the parallel region opens — which is both the cheap thing (a lock
# acquire and a `set_num_threads` per `mul!`, not per iteration) and the correct thing
# (entering a scope concurrently from every worker of the loop it is supposed to be
# budgeting is exactly the interleaving the refcounted registry exists to avoid).

const _MACRO_ERROR = "expected a `for` loop, optionally wrapped in macros"

# Split a macro chain (`@inbounds @simd for ...`) into the chain and the innermost `for`.
function _peel_macros(ex)
    chain = Any[]
    while ex isa Expr && ex.head === :macrocall
        idx = findlast(a -> a isa Expr && (a.head === :for || a.head === :macrocall), ex.args)
        idx === nothing && error("NestedThreading: $_MACRO_ERROR, got `$ex`")
        push!(chain, (ex, idx))
        ex = ex.args[idx]
    end
    (ex isa Expr && ex.head === :for) || error("NestedThreading: $_MACRO_ERROR, got `$ex`")
    return chain, ex
end

# Rebuild a chain returned by `_peel_macros` around `inner`.
function _rewrap(chain, inner)
    for (call, idx) in Iterators.reverse(chain)
        new = copy(call)
        new.args[idx] = inner
        inner = new
    end
    return inner
end

# Destructure `for var in range` (rejecting multi-spec loops, whose trip count is ambiguous).
function _split_for(loop::Expr)
    spec = loop.args[1]
    if !(spec isa Expr && spec.head === :(=))
        error(
            "NestedThreading: only a single `for x in range` iteration spec is supported, " *
                "got `$spec`. Split nested iterations into an inner loop inside the body."
        )
    end
    return spec.args[1], spec.args[2], loop.args[2]
end

# The macro's own name with any module path stripped: `Threads.@threads` and
# `Base.Threads.@threads` both give `Symbol("@threads")`. Compared by symbol rather than by
# `occursin` on the stringified head, which is both fragile (a qualified call stringifies as
# `Polyester.var"@batch"`) and too loose (a user macro `@my_batch` would match `@batch`).
function _macro_name(ex)
    (ex isa Expr && ex.head === :macrocall) || return Symbol("")
    name = ex.args[1]
    while name isa Expr && name.head === :.
        name = name.args[2]
    end
    name isa QuoteNode && (name = name.value)
    return name isa Symbol ? name : Symbol("")
end

# Polyester's `@batch` must not be disabled by the very scope that budgets it.
function _auto_exclude(chain)
    for (call, _) in chain
        _macro_name(call) === Symbol("@batch") && return (:polyester,)
    end
    return ()
end

# Loop macros that pick a parallel execution strategy themselves. `@budgeted_threads`,
# `@budgeted_batch` and `@budgeted_team` emit a parallel loop of their own, so finding one of
# these in the chain means the loop would be parallelized twice — `@budgeted_threads
# Polyester.@batch for ...` expands to `Polyester.@batch Threads.@threads for ...`, which is
# not what anyone means. `@budgeted` exists precisely for a construct the caller has already
# chosen, so the fix is to use it.
#
# Deliberately not listed: `@turbo`, `@simd`, `@inbounds` and friends, which change how a
# single worker runs the body rather than how the iterations are distributed, and compose
# fine with an emitted parallel loop.
const _PARALLEL_MACROS =
    map(Symbol, ("@threads", "@batch", "@tasks", "@distributed", "@floop", "@tturbo"))

function _reject_parallel_chain(chain, macroname, emitted)
    for (call, _) in chain
        name = _macro_name(call)
        name in _PARALLEL_MACROS && error(
            "NestedThreading: `$macroname` emits `$emitted` itself, but the loop is " *
                "already wrapped in `$name`. Use `@budgeted $name for ...` to budget a " *
                "parallel loop you have written yourself, or drop the inner macro."
        )
    end
    return nothing
end

# Every loop here runs on Julia's threads (a `Polyester.@batch` loop's workers too) and must not
# open while a foreign pool is still spinning on them; see `register_pool!`. The pools in
# `exclude` are not quiesced: around a `@batch` loop that is Polyester, whose region the loop
# is, so quiescing it would only make it re-acquire its workers a line later.
_quiesce_expr(exclude::Tuple) =
    :($(GlobalRef(NestedThreading, :_quiesce_foreign_pools))($exclude))

function _budgeted_expr(loop::Expr, chain, exclude::Tuple, mkparallel = identity)
    var, range, body = _split_for(loop)
    rangevar, budgetvar = gensym("range"), gensym("budget")
    parallel = _rewrap(chain, mkparallel(Expr(:for, Expr(:(=), var, rangevar), body)))
    quiesce = _quiesce_expr(exclude)
    return quote
        let $rangevar = $range,
                $budgetvar = $(GlobalRef(NestedThreading, :budget_for))($rangevar)
            $(GlobalRef(NestedThreading, :with_thread_limit))(
                $budgetvar; exclude = $exclude
            ) do
                $quiesce
                $parallel
            end
        end
    end
end

# `mkparallel` turns the `for` loop into the parallel one, and `chain` is rebuilt around the
# result; with `wrap_parallel = false`, `mkparallel` has placed the chain itself.
function _switched_expr(
        cond, loop::Expr, chain, mkparallel, exclude::Tuple; wrap_parallel::Bool = true
    )
    var, range, body = _split_for(loop)
    rangevar, budgetvar = gensym("range"), gensym("budget")
    sequential = _rewrap(chain, Expr(:for, Expr(:(=), var, rangevar), body))
    parallel_chain = wrap_parallel ? chain : ()
    parallel = _rewrap(parallel_chain, mkparallel(Expr(:for, Expr(:(=), var, rangevar), body)))
    # `threads` omitted (or a literal `true`) is the common case; emit only the parallel
    # branch so the body is not lowered twice.
    if cond === true
        return _budgeted_expr(
            Expr(:for, Expr(:(=), var, range), body), parallel_chain, exclude, mkparallel
        )
    end
    quiesce = _quiesce_expr(exclude)
    return quote
        let $rangevar = $range
            if $cond
                let $budgetvar = $(GlobalRef(NestedThreading, :budget_for))($rangevar)
                    $(GlobalRef(NestedThreading, :with_thread_limit))(
                        $budgetvar; exclude = $exclude
                    ) do
                        $quiesce
                        $parallel
                    end
                end
            else
                $(GlobalRef(NestedThreading, :with_threads_disabled))() do
                    $sequential
                end
            end
        end
    end
end

# `@budgeted_threads [options...] [threads = expr] for ... end`: `threads = expr` is this
# package's switch; every other argument before the loop is an option of the emitted parallel
# macro and is handed to it unchanged, in order. Neither `Threads.@threads` nor
# `Polyester.@batch` has an option named `threads`, so the two cannot collide.
function _parse_switched(args, macroname)
    cond = true
    options = Any[]
    loop = nothing
    for arg in args
        arg isa LineNumberNode && continue
        loop === nothing ||
            error("NestedThreading: `$macroname` expects the loop last, got `$arg` after it")
        if arg isa Expr && arg.head === :(=) && arg.args[1] === :threads
            cond = arg.args[2]
        elseif arg isa Expr && (arg.head === :for || arg.head === :macrocall)
            loop = arg
        else
            push!(options, arg)
        end
    end
    loop === nothing && error("NestedThreading: `$macroname` $_MACRO_ERROR")
    return cond, options, loop
end

"""
    @budgeted <parallel-loop>

Wrap an already-chosen parallel loop so that its body runs with inner threaded libraries
limited to `max(1, capacity() ÷ length(range))` threads, or 1 for an iterator of unknown
length (see [`NestedThreading.capacity`](@ref)). The loop construct is emitted unchanged — this
macro never decides *whether* to parallelize, only what budget the workers get.

```julia
@budgeted Threads.@threads for j in 1:num_threads
    mul!(view(out, :, j), op, view(inp, :, j))
end
```

Accepts any chain of macros ending in a single `for x in range` loop, so
`Threads.@threads :static for`, `@inbounds Polyester.@batch for`, and
`@batch minbatch=64 for` all work. The range expression is hoisted into a temporary and
evaluated exactly once. A chain containing `@batch` automatically excludes the `:polyester`
pool, since there the loop being budgeted is itself the Polyester consumer. The expression
evaluates to whatever the wrapped loop does: `nothing` for most loop macros, the result for an
`OhMyThreads.@tasks` loop that reduces or collects.

See also [`@budgeted_threads`](@ref), [`@budgeted_batch`](@ref), [`@budgeted_team`](@ref).
"""
macro budgeted(ex)
    chain, loop = _peel_macros(ex)
    isempty(chain) && error(
        "NestedThreading: `@budgeted` expects a parallel loop construct " *
            "(e.g. `@budgeted Threads.@threads for ...`); use `@budgeted_threads`, " *
            "`@budgeted_batch` or `@budgeted_team` for a bare `for` loop."
    )
    return esc(_budgeted_expr(loop, chain, _auto_exclude(chain)))
end

"""
    @budgeted_threads [schedule] [threads = <bool>] for x in range ... end

`Threads.@threads` over `range` with an automatic inner thread budget, plus a runtime
switch for whether to parallelize at all.

Every argument before the loop other than `threads = ...` is passed to `Threads.@threads`
unchanged and in order; in practice that is the schedule (`:dynamic`, `:static` or
`:greedy`): `@budgeted_threads :static threads = flag for ...`. Any other `name = value`
option is an error at expansion, since `Threads.@threads` takes no keyword options.

* `threads = true` (the default when omitted) runs `Threads.@threads` with the body's
  inner libraries limited to `max(1, capacity() ÷ length(range))` threads, or 1 for an
  iterator of unknown length.
* `threads = false` runs a plain sequential loop with inner libraries limited to a single
  thread, on the assumption that a caller who switched threading off did so because
  concurrency is happening somewhere else. The schedule does not apply to it.

Body-level macros such as `@inbounds` may wrap the loop; they are rebuilt around the
emitted `Threads.@threads`. A macro that parallelizes the loop itself (`Threads.@threads`,
`Polyester.@batch`, `@distributed`, …) is rejected at expansion, since this macro emits one
already — use [`@budgeted`](@ref) to budget a parallel loop you have written yourself.
`@budgeted` is also the way to combine this with a macro that insists on being handed a
bare `for` loop, such as `@simd`. The expression evaluates to `nothing`.

```jldoctest
julia> squares = zeros(Int, 4);

julia> @budgeted_threads :static for i in 1:4
           squares[i] = i^2
       end

julia> squares
4-element Vector{Int64}:
  1
  4
  9
 16

julia> parallel = false;

julia> limits = zeros(Int, 4);

julia> @budgeted_threads threads = parallel for i in 1:4
           limits[i] = NestedThreading.thread_limit(:blas)   # the inner budget
       end

julia> limits
4-element Vector{Int64}:
 1
 1
 1
 1
```
"""
macro budgeted_threads(args...)
    cond, options, ex = _parse_switched(args, "@budgeted_threads")
    for option in options
        option isa Expr && option.head === :(=) && error(
            "NestedThreading: `@budgeted_threads` got the option `$option`, but " *
                "`Threads.@threads` takes no keyword options; the switch is " *
                "`threads = <Bool>`."
        )
    end
    chain, loop = _peel_macros(ex)
    _reject_parallel_chain(chain, "@budgeted_threads", "Threads.@threads")
    mk = body -> Expr(
        :macrocall,
        Expr(:., Expr(:., :Base, QuoteNode(:Threads)), QuoteNode(Symbol("@threads"))),
        __source__,
        options...,
        body,
    )
    return esc(_switched_expr(cond, loop, chain, mk, ()))
end

"""
    @budgeted_batch [options...] [threads = <bool>] for x in range ... end

Polyester `@batch` over `range` with an automatic inner thread budget and the same
`threads =` switch as [`@budgeted_threads`](@ref).

Every other argument before the loop is passed to `@batch` unchanged and in order, so its
options combine with the switch: `@budgeted_batch minbatch = 64 threads = flag for ...`. The
sequential `threads = false` loop ignores them.

The calling module must have `Polyester` available (`import Polyester`), since the
expansion emits `Polyester.@batch`. The `:polyester` pool is excluded from the budget scope
so that the generated `@batch` loop is not disabled by its own restriction.

As with [`@budgeted_threads`](@ref), a chain that already parallelizes the loop is rejected
at expansion. The expression evaluates to `nothing`.

```jldoctest
julia> import Polyester

julia> total = Threads.Atomic{Int}(0);

julia> parallel = true;

julia> @budgeted_batch minbatch = 2 threads = parallel for i in 1:8
           Threads.atomic_add!(total, i)
       end

julia> total[]
36
```
"""
macro budgeted_batch(args...)
    cond, options, ex = _parse_switched(args, "@budgeted_batch")
    chain, loop = _peel_macros(ex)
    _reject_parallel_chain(chain, "@budgeted_batch", "Polyester.@batch")
    mk = body -> Expr(
        :macrocall,
        Expr(:., :Polyester, QuoteNode(Symbol("@batch"))),
        __source__,
        options...,
        body,
    )
    return esc(_switched_expr(cond, loop, chain, mk, (:polyester,)))
end

# The part of `range` a ThreadTeams worker runs: elements `lo` to `hi`, counted from 1
# whatever the axes of `range`.
@inline function _team_block(range::AbstractArray, lo::Int, hi::Int)
    offset = firstindex(range) - 1
    return view(range, (offset + lo):(offset + hi))
end

_team_length(range::AbstractArray) = length(range)
_team_length(range) = throw(
    ArgumentError(
        "NestedThreading: `@budgeted_team` splits its range into blocks, so it needs an " *
            "`AbstractArray` such as `1:n` or `eachindex(x)`, got a `$(typeof(range))`. " *
            "`collect` it first, or use `@budgeted_threads`."
    )
)

"""
    @budgeted_team [options...] [threads = <bool>] for x in range ... end

A loop over `range` on the persistent worker team of ThreadTeams, with an automatic inner
thread budget and the same `threads =` switch as [`@budgeted_threads`](@ref).

The loop runs through `ThreadTeams.foreach_range`, which gives each worker one contiguous
block of `range`. Every other argument before the loop is passed to it as a keyword, so its
options combine with the switch: `@budgeted_team schedule = :steal threads = flag for ...`.
Its own `threads` keyword, the number of participants, cannot be set, since here `threads` is
the switch. The sequential `threads = false` loop ignores the options.

`range` must be an `AbstractArray`, such as `1:n` or `eachindex(x)`. The calling module must
have `ThreadTeams` available (`import ThreadTeams`), since the expansion emits
`ThreadTeams.foreach_range`.

Body-level macros such as `@inbounds` and `@simd` apply to the loop over each block. As with
[`@budgeted_threads`](@ref), a chain that already parallelizes the loop is rejected at
expansion. The expression evaluates to `nothing`.

ThreadTeams runs the loop serially on the calling task when its team is busy, and inside a
`Threads.@threads` loop. The inner budget is still computed from the length of `range` then.

```jldoctest
julia> import ThreadTeams

julia> squares = zeros(Int, 4);

julia> parallel = true;

julia> @budgeted_team schedule = :steal threads = parallel for i in 1:4
           squares[i] = i^2
       end

julia> squares
4-element Vector{Int64}:
  1
  4
  9
 16
```
"""
macro budgeted_team(args...)
    cond, options, ex = _parse_switched(args, "@budgeted_team")
    keywords = map(options) do option
        option isa Expr && option.head === :(=) || error(
            "NestedThreading: `@budgeted_team` got the option `$option`, but the options of " *
                "`ThreadTeams.foreach_range` are keywords, such as `schedule = :steal`."
        )
        Expr(:kw, option.args...)
    end
    chain, loop = _peel_macros(ex)
    _reject_parallel_chain(chain, "@budgeted_team", "ThreadTeams.foreach_range")
    mk = function (loop)
        var, range, body = _split_for(loop)
        lo, hi = gensym("lo"), gensym("hi")
        block = :($(GlobalRef(NestedThreading, :_team_block))($range, $lo, $hi))
        # The chain goes around the loop over a block: `@simd` needs a bare `for`, and
        # `@inbounds` does not reach into the function the workers call.
        serial = _rewrap(chain, Expr(:for, Expr(:(=), var, block), body))
        return Expr(
            :call,
            Expr(:., :ThreadTeams, QuoteNode(:foreach_range)),
            Expr(:parameters, keywords...),
            Expr(:->, Expr(:tuple, lo, hi), Expr(:block, __source__, serial)),
            :($(GlobalRef(NestedThreading, :_team_length))($range)),
        )
    end
    return esc(_switched_expr(cond, loop, chain, mk, (); wrap_parallel = false))
end

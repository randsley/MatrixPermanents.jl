# `permanent_estimate`: the result type and the choice of method (Gurvits' estimator,
# Mann's walk estimator, the Bethe approximation with its certified bracket, or an exact
# value), per fully indecomposable block under `method = :auto`.

"""
    PermanentEstimate

The result of [`permanent_estimate`](@ref). Fields:

* `method`: how the value was obtained: `:gurvits`, `:walk`, `:bethe` or `:exact`; for
  `method = :auto` on a matrix that splits into several blocks, the blocks' common
  method, or `:mixed`.
* `regime`: `:exact` (computed exactly), `:dominant` (permutationally dominant, the
  walk applies) or `:general`. For several blocks, the hardest of theirs.
* `mu`: the dominance factor μ of the walk estimator (the smallest over the blocks that
  used it); `NaN` where not computed.
* `logvalue`, `phase`: the estimate is `phase * exp(logvalue)`; `logvalue` estimates
  ``\\log|\\operatorname{per}(A)|`` and does not overflow.
* `loglower`, `logupper`: certified bounds ``\\text{loglower} \\le
  \\log|\\operatorname{per}(A)| \\le \\text{logupper}`` (up to floating-point rounding);
  `-Inf` and `Inf` when there are none. They come from exact values and from
  [`permanent_bounds`](@ref), never from sampling.
* `logstderr`: the standard error of `logvalue` from sampling (for the walk, the
  standard error of the mean of the samples, which estimate the log-permanent; for
  Gurvits' estimator, `stderr / |estimate|`). `0.0` for exact values, `NaN` for the
  Bethe approximation, whose error is a bias, bracketed by `loglower` and `logupper`.
* `nsamples`, `seed`: the sampling provenance; `0` and `nothing` when nothing was
  sampled.
* `status`: `:ok`; `:not_converged` (belief propagation for the Bethe approximation did
  not converge); `:below_certified_lower_bound` or `:above_certified_upper_bound` (a
  sampled estimate outside the certified bracket: the bracket holds, the estimate is
  off).
* `estimate`, `stderr`, `bound`, `conf`: the linear-scale values of earlier versions.
  `estimate` is the value (it overflows to `Inf` where `logvalue` does not); `stderr`
  its standard error (for the walk, `|estimate| * logstderr`); `bound` a half-width
  with ``|\\operatorname{per}(A) - \\text{estimate}| \\le \\text{bound}`` with
  probability at least `conf` (`conf = 1` for a certified bracket or an exact value).
* `blocks`: for `method = :auto`, one `PermanentEstimate` per fully indecomposable
  block, in the order of the decomposition; `nothing` otherwise.
"""
struct PermanentEstimate{T <: Number}
    method::Symbol
    regime::Symbol
    mu::Float64
    logvalue::Float64
    phase::T
    loglower::Float64
    logupper::Float64
    logstderr::Float64
    nsamples::Int
    seed::Union{Nothing, UInt64}
    status::Symbol
    estimate::T
    stderr::Float64
    bound::Float64
    conf::Float64
    blocks::Union{Nothing, Vector{PermanentEstimate{T}}}
end

const _ESTIMATE_METHODS = (:auto, :gurvits, :walk, :bethe, :exact)

# log|x| and the phase of x.
_log_phase(x::Real) = (log(abs(Float64(x))), Float64(sign(x)))
_log_phase(z::Complex) = (log(abs(ComplexF64(z))), _phase_of(z))

# A certified bracket's half-width around a value, on the linear scale.
_bracket_halfwidth(v::Float64, lo::Float64, hi::Float64) =
    max(exp(hi) - exp(v), exp(v) - exp(lo))

# The status of a sampled estimate against a certified bracket.
_bracket_status(v::Float64, lo::Float64, hi::Float64) =
    v < lo ? :below_certified_lower_bound : v > hi ? :above_certified_upper_bound : :ok

# An exact value (log|per|, phase).
function _exact_estimate(::Type{T}, l::Real, s::Number, method::Symbol = :exact) where {T}
    l = Float64(l)
    p = convert(T, s)
    return PermanentEstimate{T}(method, :exact, NaN, l, p, l, l, 0.0, 0, nothing, :ok,
                                p * exp(l), 0.0, 0.0, 1.0, nothing)
end

# ------------------------------------------------------------------ the methods

function _gurvits_result(A, nsamples, atol, conf, seed64, threads)
    r = _gurvits_estimate(A, nsamples, atol, conf, seed64, threads)
    T = typeof(r.estimate)
    l, p = _log_phase(r.estimate)
    exact = r.stderr == 0 && r.bound == 0
    lstd = exact ? 0.0 : r.stderr / abs(r.estimate)
    return PermanentEstimate{T}(:gurvits, exact ? :exact : :general, NaN, l, p,
                                exact ? l : -Inf, exact ? l : Inf, lstd, r.nsamples, r.seed,
                                :ok, r.estimate, r.stderr, r.bound, r.conf, nothing)
end

# Mann's walk estimator for the Float64 or ComplexF64 matrix B (no zero row or column).
function _walk_result(B::Matrix{T}, nsamples, rtol, conf::Float64, seed64::UInt64,
                      threads::Bool, mumin::Float64, what::String) where {T}
    n = size(B, 1)
    μ, π, Bd = _best_dominance(B)
    if π === nothing
        throw(ArgumentError(
            "the walk estimator needs a permutationally dominant matrix, and $what is not: " *
            "the largest entries of its rows (and of its columns) do not form a " *
            "permutation. Use method = :auto, or :bethe for a non-negative matrix"))
    end
    if μ < mumin
        throw(ArgumentError(
            "$what is permutationally dominant only with factor μ = $(_sig(μ, 4)), below " *
            "mumin = $mumin; the walk estimator's variance grows as 1/(μ - 1)², and it " *
            "needs μ > 1. Pass a smaller mumin (above 1) to run it anyway, or use " *
            "method = :auto, or :bethe for a non-negative matrix"))
    end
    δ = 1.0 - conf
    M2 = _walk_second_moment(n, μ)
    N = rtol !== nothing ? _walk_samples(n, μ, rtol, δ) :
        nsamples === nothing ? 10^6 : Int(nsamples)
    l, p, lstd, _, _ = _walk_estimate(Bd, π, N, seed64, threads)
    t = _walk_deviation(M2, N, δ)
    est = p * exp(l)
    bound = (exp(t) - 1) * exp(t) * abs(est)
    return PermanentEstimate{T}(:walk, :dominant, μ, l, p, -Inf, Inf, lstd, N, seed64, :ok,
                                est, abs(est) * lstd, bound, conf, nothing)
end

# The Bethe approximation and the certified bracket of a non-negative real matrix.
function _bethe_result(s::_Support)
    b = _bethe(s, 1e-10, 10_000, 0.5)
    lo, hi = _bounds(s, 1e-12, 10_000, false)
    lo = max(lo, b.loglower)
    hi = min(hi, b.logupper)
    lo == hi && return _exact_estimate(Float64, lo, 1.0, :bethe)
    # The Bethe permanent is itself a lower bound, which van der Waerden's can exceed on
    # dense matrices: the value is raised to the certified lower bound there.
    l = clamp(b.logbethe, lo, hi)
    v = exp(l)
    return PermanentEstimate{Float64}(:bethe, :general, NaN, l, 1.0, lo, hi, NaN, 0, nothing,
                                      b.converged ? :ok : :not_converged, v, NaN,
                                      _bracket_halfwidth(l, lo, hi), 1.0, nothing)
end

# Add a certified bracket to a walk result for a non-negative real block.
function _with_bracket(r::PermanentEstimate{T}, lo::Float64, hi::Float64) where {T}
    return PermanentEstimate{T}(r.method, r.regime, r.mu, r.logvalue, r.phase, lo, hi,
                                r.logstderr, r.nsamples, r.seed,
                                _bracket_status(r.logvalue, lo, hi), r.estimate, r.stderr,
                                r.bound, r.conf, nothing)
end

_nonnegative_real(A::AbstractMatrix) = eltype(A) <: Real && all(x -> x >= 0, A)

# ------------------------------------------------------------------ :auto

# The exact computation's estimated cost, as `plan` reports it (NaN: not modelled).
function _exact_cost(A::Matrix)
    c = _plan_block(A).cost
    return isnan(c) ? Inf : c
end

# One fully indecomposable block under :auto.
function _auto_block(::Type{T}, A::Matrix, k::Int, nblocks::Int, rtol, nsamples,
                     conf::Float64, seed64::UInt64, threads::Bool, mumin::Float64,
                     maxwork::Float64, allow_random::Bool) where {T}
    n = size(A, 1)
    what = nblocks == 1 ? "the matrix" : "block $k ($n×$n)"
    if n == 1 || _exact_cost(A) <= maxwork
        l, s = logpermanent(A; threads)
        return _exact_estimate(T, l, s)
    end
    B = _estimate_input(A)
    μ, π, _ = _best_dominance(B)
    nonneg = _nonnegative_real(B)
    if allow_random && π !== nothing && μ >= mumin
        bseed = nblocks == 1 ? seed64 : last(_splitmix64(seed64 + UInt64(k)))
        r = _walk_result(B, nsamples, rtol, conf, bseed, threads, mumin, what)
        if nonneg
            s = _nonnegative_support(B, "permanent_estimate")
            lo, hi = _bounds(s, 1e-12, 10_000, true)
            r = _with_bracket(r, lo, hi)
        end
        return r
    end
    nonneg && return _bethe_result(_nonnegative_support(B, "permanent_estimate"))
    why = π === nothing ? "it is not permutationally dominant" :
          "its dominance factor μ = $(_sig(μ, 4)) is below mumin = $mumin"
    allow_random || (why *= " (and allow_random = false rules out the walk)")
    throw(ArgumentError(
        "permanent_estimate(method = :auto) has no method for $what: an exact value is " *
        "estimated at $(_fmt_cost(_exact_cost(A))) units of work, above maxwork = " *
        "$(_fmt_cost(maxwork)); the walk estimator does not apply because $why; and the " *
        "Bethe approximation needs non-negative real entries. Raise maxwork, lower mumin, " *
        "or use method = :gurvits for an additive-error estimate"))
end

function _auto_estimate(A::AbstractMatrix, nsamples, rtol, conf::Float64, seed64::UInt64,
                        threads::Bool, mumin::Float64, maxwork::Float64, allow_random::Bool)
    S = _concrete_eltype(A)
    S <: Union{Real, Complex} || throw(ArgumentError(
        "permanent_estimate needs real or complex entries; element type $S is not supported"))
    T = S <: Complex ? ComplexF64 : Float64
    D = Matrix(A)
    m, n = size(D)
    m == n || throw(ArgumentError("permanent_estimate needs a square matrix; got $m×$n " *
                                  "(rectangular matrices are not supported yet)"))
    for j in 1:n, i in 1:n
        isfinite(D[i, j]) || throw(ArgumentError("permanent_estimate needs finite entries; " *
                                                 "A[$i, $j] = $(D[i, j])"))
    end
    n == 0 && return _exact_estimate(T, 0.0, 1)
    blocks = [(collect(1:n), collect(1:n))]
    if n >= 2 && any(iszero, D)
        dm = _fine_decomposition(D)
        dm.matched || return _exact_estimate(T, -Inf, 0)
        blocks = dm.blocks
    end
    nb = length(blocks)
    parts = PermanentEstimate{T}[_auto_block(T, D[r, c], k, nb, rtol, nsamples, conf, seed64,
                                             threads, mumin, maxwork, allow_random)
                                 for (k, (r, c)) in enumerate(blocks)]
    return _combine_estimates(parts, conf, seed64)
end

# The permanent is the product of the blocks': logs and bounds add, standard errors
# combine as a root sum of squares (the blocks are sampled independently).
function _combine_estimates(parts::Vector{PermanentEstimate{T}}, conf::Float64,
                            seed64::UInt64) where {T}
    methods = unique(p.method for p in parts)
    method = length(methods) == 1 ? methods[1] : :mixed
    regime = any(p -> p.regime === :general, parts) ? :general :
             any(p -> p.regime === :dominant, parts) ? :dominant : :exact
    mus = [p.mu for p in parts if !isnan(p.mu)]
    mu = isempty(mus) ? NaN : minimum(mus)
    l = sum(p.logvalue for p in parts)
    phase = prod(p.phase for p in parts)
    phase = iszero(phase) ? phase : _unit(phase)
    lo = sum(p.loglower for p in parts)
    hi = sum(p.logupper for p in parts)
    lstds = [p.logstderr for p in parts if !isnan(p.logstderr)]
    lstd = isempty(lstds) ? NaN : sqrt(sum(abs2, lstds))
    N = sum(p.nsamples for p in parts)
    sampled = any(p -> p.seed !== nothing, parts)
    status = something(findfirst(p -> p.status !== :ok, parts), 0)
    status = status > 0 ? parts[status].status :
             method === :exact ? :ok : _bracket_status(l, lo, hi)
    est = phase * exp(l)
    stderr = isnan(lstd) ? NaN : abs(est) * lstd
    # A half-width: the certified bracket when no block was sampled; the sampled block's
    # relative half-width when it is the only block that is not exact; else none.
    inexact = [p for p in parts if p.method !== :exact]
    bound, bconf = if all(p -> p.seed === nothing, parts)
        (isfinite(lo) && isfinite(hi) ? _bracket_halfwidth(l, lo, hi) : 0.0, 1.0)
    elseif length(inexact) == 1
        r = inexact[1]
        (r.bound / abs(r.estimate) * abs(est), r.conf)
    else
        (NaN, conf)
    end
    length(parts) == 1 && return PermanentEstimate{T}(parts[1].method, parts[1].regime,
        parts[1].mu, parts[1].logvalue, parts[1].phase, parts[1].loglower,
        parts[1].logupper, parts[1].logstderr, parts[1].nsamples, parts[1].seed,
        parts[1].status, parts[1].estimate, parts[1].stderr, parts[1].bound,
        parts[1].conf, parts)
    return PermanentEstimate{T}(method, regime, mu, l, phase, lo, hi, lstd, N,
                                sampled ? seed64 : nothing, status, est, stderr, bound,
                                bconf, parts)
end

# ------------------------------------------------------------------ public

"""
    permanent_estimate(A; method = :gurvits, nsamples = nothing, atol = nothing,
                       rtol = nothing, conf = 0.99, seed = nothing, threads = true,
                       mumin = 1.25, maxwork = 1e10, allow_random = true)
        -> PermanentEstimate

An estimate of the permanent of the square matrix `A`, for matrices too large for
[`permanent`](@ref), with its error: a standard error, a half-width at confidence
`conf`, and certified bounds where they exist. See
[`PermanentEstimate`](@ref MatrixPermanents.PermanentEstimate) for the fields.

**Methods.**

* `:gurvits` (default): Gurvits' estimator. For x uniform on ``\\{\\pm 1\\}^n``,
  ``X = \\prod_i x_i \\prod_j (Ax)_j`` has mean ``\\operatorname{per}(A)`` (Glynn's
  formula with its sum over sign vectors sampled), and ``|X| \\le \\|A\\|_2^n``. Any
  real or complex matrix. The error is **additive**, of order
  ``\\|A\\|_2^n / \\sqrt{N}``, not relative to the permanent: `bound` is a Hoeffding
  half-width that holds with probability at least `conf` for every matrix, from
  ``|X| \\le R`` with ``R`` the smaller of ``\\|A\\|_2^n`` (bounded from above
  rigorously) and ``\\prod_j \\|a_{j,:}\\|_1``. `atol` chooses `nsamples` so that
  `bound ≤ atol`.
* `:walk`: Mann's walk estimator, for **permutationally dominant** matrices: with
  ``\\pi(u)`` the column of the largest entry of row ``u``,
  ``\\mu \\sum_{v \\ne \\pi(u)} |a_{uv}| \\le |a_{u\\pi(u)}|`` for every row, with
  ``\\mu > 1`` (the better of ``A`` and ``A^{\\mathsf T}`` is used). Each sample is a
  random closed walk whose mean is ``\\log \\operatorname{per}(A) - \\sum_u \\log
  a_{u\\pi(u)}``, so the error is **relative**, of order
  ``n / ((\\mu - 1)\\sqrt{N})``. Real or complex. `rtol` chooses `nsamples` so that
  ``|\\operatorname{per}(A) - \\text{estimate}| \\le \\text{rtol}\\,
  |\\operatorname{per}(A)|`` with probability at least `conf` (Chebyshev's inequality
  with Mann's bound on the second moment; at `conf = 5/6` the number is that of Mann's
  Theorem 5). The cost per sample grows as ``1/(\\mu - 1)`` and the samples needed as
  ``1/(\\mu - 1)^2``, so a matrix with ``\\mu`` below `mumin` is refused.
* `:bethe`: the Bethe approximation ([`bethe_permanent`](@ref)), with the certified
  bracket of [`permanent_bounds`](@ref). Non-negative real matrices; deterministic. The
  Bethe permanent is a lower bound; where another certified lower bound (van der
  Waerden's, on dense matrices) is larger, the value is raised to it.
* `:exact`: [`logpermanent`](@ref), as a `PermanentEstimate`.
* `:auto`: splits `A` into fully indecomposable blocks (fine Dulmage–Mendelsohn) and,
  for each, computes it exactly if `MatrixPermanents.plan` estimates at most `maxwork`
  units of work (`1e10` is about a second on one core); else uses the walk if
  `allow_random` and its ``\\mu \\ge`` `mumin`, adding the certified bracket of
  `permanent_bounds` for a non-negative real block; else the Bethe approximation for
  a non-negative real block; else throws an `ArgumentError` naming the block. The
  blocks' logarithms and bounds add and their standard errors combine as a root sum of
  squares; `blocks` holds each block's result. `rtol` and `nsamples` apply to each
  walk block.

**Reproducibility.** `seed` seeds the built-in generator (xoshiro256++). A result
depends only on `A`, the keywords and `seed`: it is the same for any number of threads
and any Julia version. Without a seed, one is drawn from the clock and returned, so a
run can be repeated.

Integer and rational matrices are converted to `Float64` for sampling (`:exact`, and
the exact blocks of `:auto`, compute in their own type). Square matrices only.

# Examples

```jldoctest
julia> r = permanent_estimate(ones(10, 10) ./ 10; nsamples = 10^6, seed = 1);

julia> abs(r.estimate - permanent(ones(10, 10) ./ 10)) < 5r.stderr
true

julia> A = [i == j ? 1.0 : 0.02 for i in 1:20, j in 1:20];   # μ = 1/(19 · 0.02)

julia> r = permanent_estimate(A; method = :walk, rtol = 0.05, conf = 5/6, seed = 1);

julia> r.method, round(r.mu, digits = 2), r.nsamples
(:walk, 2.63, 216708)

julia> abs(r.logvalue - logpermanent(A)[1]) < 4r.logstderr
true

julia> W = [i == j ? 1.0 : 0.01 for i in 1:40, j in 1:40];   # too large to compute

julia> a = permanent_estimate(W; method = :auto, seed = 1);

julia> a.method, a.loglower <= a.logvalue <= a.logupper      # with a certified bracket
(:walk, true)
```
"""
function permanent_estimate(A::AbstractMatrix; method::Symbol = :gurvits,
                            nsamples::Union{Nothing, Integer} = nothing,
                            atol::Union{Nothing, Real} = nothing,
                            rtol::Union{Nothing, Real} = nothing, conf::Real = 0.99,
                            seed::Union{Nothing, Integer} = nothing, threads::Bool = true,
                            mumin::Real = WALK_MU_MIN, maxwork::Real = ESTIMATE_MAX_WORK,
                            allow_random::Bool = true)
    method in _ESTIMATE_METHODS || throw(ArgumentError(
        "unknown method $(repr(method)) for permanent_estimate; use one of " *
        join(repr.(_ESTIMATE_METHODS), ", ")))
    0 < conf < 1 || throw(ArgumentError("conf must lie strictly between 0 and 1; got $conf"))
    nsamples !== nothing && atol !== nothing &&
        throw(ArgumentError("give nsamples or atol, not both"))
    nsamples !== nothing && rtol !== nothing &&
        throw(ArgumentError("give nsamples or rtol, not both"))
    atol !== nothing && !(atol > 0) && throw(ArgumentError("atol must be positive; got $atol"))
    rtol !== nothing && !(0 < rtol <= 1) &&
        throw(ArgumentError("rtol must lie in (0, 1]; got $rtol"))
    nsamples !== nothing && nsamples < 2 &&
        throw(ArgumentError("nsamples must be at least 2 (for a standard error); got $nsamples"))
    mumin > 1 || throw(ArgumentError(
        "mumin must exceed 1: the walk estimator converges only for μ > 1; got $mumin"))
    atol !== nothing && method !== :gurvits && throw(ArgumentError(
        "atol (an additive error) applies to method = :gurvits only; the walk estimator " *
        "takes rtol, a relative error"))
    rtol !== nothing && !(method in (:walk, :auto)) && throw(ArgumentError(
        "rtol (a relative error) applies to method = :walk and :auto; Gurvits' error is " *
        "additive, use atol"))
    seed64 = seed === nothing ? last(_splitmix64(UInt64(time_ns()))) : seed % UInt64
    c = Float64(conf)
    method === :gurvits && return _gurvits_result(A, nsamples, atol, conf, seed64, threads)
    # :exact and :auto reach the exact pipelines; the inference barrier keeps a first call
    # of the sampling methods from compiling all of them.
    T = _concrete_eltype(A) <: Complex ? ComplexF64 : Float64
    if method === :exact
        m, n = size(A)
        m == n || throw(ArgumentError("permanent_estimate needs a square matrix; got $m×$n"))
        return Base.inferencebarrier(_exact_whole)(T, A, threads)::PermanentEstimate{T}
    end
    method === :bethe &&
        return Base.inferencebarrier(_bethe_whole)(A)::PermanentEstimate{T}   # real only
    if method === :walk
        B = _estimate_input(A)
        T = eltype(B)
        n = size(B, 1)
        n == 0 && return _exact_estimate(T, 0.0, 1, :walk)
        if any(i -> all(iszero, view(B, i, :)), 1:n) || any(j -> all(iszero, view(B, :, j)), 1:n)
            return _exact_estimate(T, -Inf, 0, :walk)
        end
        n == 1 && return _exact_estimate(T, _log_phase(B[1, 1])..., :walk)
        return _walk_result(B, nsamples, rtol, c, seed64, threads, Float64(mumin), "the matrix")
    end
    return Base.inferencebarrier(_auto_estimate)(A, nsamples, rtol, c, seed64, threads,
                                                 Float64(mumin), Float64(maxwork),
                                                 allow_random)::PermanentEstimate{T}
end

_bethe_whole(A) = _bethe_result(_nonnegative_support(A, "permanent_estimate(method = :bethe)"))

function _exact_whole(::Type{T}, A::AbstractMatrix, threads::Bool) where {T}
    l, s = logpermanent(A; threads)
    return _exact_estimate(T, l, s)
end

# ------------------------------------------------------------------ show

function _estimate_lines!(lines::Vector{String}, r::PermanentEstimate, indent::String,
                          head::String)
    push!(lines, string(indent, head, "PermanentEstimate (method ", repr(r.method),
                        ", regime ", r.regime, isnan(r.mu) ? "" : ", μ = $(_sig(r.mu, 4))", ")"))
    field(name, value) = push!(lines, string(indent, "  ", rpad(name, 12), value))
    val = string("log|per| = ", _sig(r.logvalue, 10))
    r.logstderr > 0 && (val *= string(" ± ", _sig(r.logstderr, 2), " (standard error)"))
    isone(r.phase) || (val *= string(", phase ", r.phase))
    field("estimate", val)
    if isfinite(r.loglower) || isfinite(r.logupper)
        field("certified", r.loglower == r.logupper ? "exact" :
              string(_sig(r.loglower, 8), " ≤ log|per| ≤ ", _sig(r.logupper, 8)))
    end
    r.seed === nothing || field("samples", string(r.nsamples, ", seed ", r.seed))
    r.status === :ok || field("status", string(r.status))
    if r.blocks !== nothing && length(r.blocks) > 1
        for (k, b) in enumerate(r.blocks)
            _estimate_lines!(lines, b, indent * "  ", "block $k: ")
        end
    end
    return lines
end

Base.show(io::IO, ::MIME"text/plain", r::PermanentEstimate) =
    print(io, join(_estimate_lines!(String[], r, "", ""), '\n'))

Base.show(io::IO, r::PermanentEstimate) =
    print(io, "PermanentEstimate(", repr(r.method), ", logvalue = ", r.logvalue, ")")

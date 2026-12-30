# `permanent_estimate`: the result type and the choice of method (Gurvits' estimator,
# Mann's walk estimator, the Bethe approximation with its certified bracket, or an exact
# value), per fully indecomposable block under `method = :auto`.

"""
    PermanentEstimate

The result of [`permanent_estimate`](@ref). Fields:

* `method`: how the value was obtained: `:gurvits`, `:walk`, `:sis`, `:bethe` or
  `:exact`; for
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
  not converge); `:no_completed_trajectory` (`:sis` completed no matching);
  `:degenerate_samples` (every walk sample was the same, usually 0 because no walk
  closed a cycle: `logstderr` is then Mann's bound ``\\sqrt{E|X|^2/N}`` rather than the
  sample's zero spread; draw more samples); `:below_certified_lower_bound` or
  `:above_certified_upper_bound` (a sampled estimate outside the certified bracket: the
  bracket holds, the estimate is off).
* `estimate`, `stderr`, `bound`, `conf`: the linear-scale values of earlier versions.
  `estimate` is the value (it overflows to `Inf` where `logvalue` does not); `stderr`
  its standard error (for the walk, `|estimate| * logstderr`); `bound` a half-width
  with ``|\\operatorname{per}(A) - \\text{estimate}| \\le \\text{bound}`` with
  probability at least `conf` (`conf = 1` for a certified bracket or an exact value).
* `blocks`: for `method = :auto` and `:sis`, one `PermanentEstimate` per fully
  indecomposable block, in the order of the decomposition; `nothing` otherwise.
* `ess`: for `:sis`, the effective sample size ``(\\sum w)^2 / \\sum w^2`` of the
  trajectory weights (the smallest over the blocks); `NaN` otherwise.
* `marginals`: with `marginals = true`, the estimated edge marginals
  ``a_{ij}\\operatorname{per}(A_{ij})/\\operatorname{per}(A)`` (rows and columns sum to
  1): self-normalised from the trajectories for `:sis` blocks, exact for exact blocks;
  `nothing` otherwise.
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
    ess::Float64
    marginals::Union{Nothing, AbstractMatrix{Float64}}
end

const _ESTIMATE_METHODS = (:auto, :gurvits, :walk, :sis, :bethe, :exact)

# log|x| and the phase of x.
_log_phase(x::Real) = (log(abs(Float64(x))), Float64(sign(x)))
_log_phase(z::Complex) = (log(abs(ComplexF64(z))), _phase_of(z))

# A certified bracket's half-width around a value, on the linear scale.
_bracket_halfwidth(v::Float64, lo::Float64, hi::Float64) =
    max(exp(hi) - exp(v), exp(v) - exp(lo))

# The status of a sampled estimate against a certified bracket. The bounds hold up to
# floating-point rounding, and an exactly computed block can sit on a tight bound, so
# only a departure beyond a few ulps is flagged.
_bracket_tol(x::Float64) = isfinite(x) ? 8 * eps(abs(x)) + 8 * eps() : 0.0
_bracket_status(v::Float64, lo::Float64, hi::Float64) =
    v < lo - _bracket_tol(lo) ? :below_certified_lower_bound :
    v > hi + _bracket_tol(hi) ? :above_certified_upper_bound : :ok

# An exact value (log|per|, phase).
function _exact_estimate(::Type{T}, l::Real, s::Number, method::Symbol = :exact) where {T}
    l = Float64(l)
    p = convert(T, s)
    return PermanentEstimate{T}(method, :exact, NaN, l, p, l, l, 0.0, 0, nothing, :ok,
                                p * exp(l), 0.0, 0.0, 1.0, nothing, NaN, nothing)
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
                                :ok, r.estimate, r.stderr, r.bound, r.conf, nothing, NaN,
                                nothing)
end

# Mann's walk estimator for the Float64 or ComplexF64 matrix B (no zero row or column).
function _walk_result(B::Union{Matrix{T}, _CSRMatrix{T}}, nsamples, rtol, conf::Float64,
                      seed64::UInt64, threads::Bool, mumin::Float64, what::String) where {T}
    n = _order(B)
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
    # Identical samples (typically all 0: no walk closed a cycle) have no spread, which
    # says nothing about the error unless the value is exact (μ = Inf: one nonzero per
    # row, every sample 0 and log Z_P = 0). Report the bound √(E|X|²/N) instead.
    status = :ok
    if lstd == 0 && isfinite(μ)
        lstd = sqrt(M2 / N)
        status = :degenerate_samples
    end
    t = _walk_deviation(M2, N, δ)
    est = p * exp(l)
    bound = (exp(t) - 1) * exp(t) * abs(est)
    return PermanentEstimate{T}(:walk, :dominant, μ, l, p, -Inf, Inf, lstd, N, seed64,
                                status, est, abs(est) * lstd, bound, conf, nothing, NaN,
                                nothing)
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
                                      _bracket_halfwidth(l, lo, hi), 1.0, nothing, NaN,
                                      nothing)
end

# Add a certified bracket to a walk result for a non-negative real block.
function _with_bracket(r::PermanentEstimate{T}, lo::Float64, hi::Float64) where {T}
    # A bracket violation outranks degenerate samples.
    st = _bracket_status(r.logvalue, lo, hi)
    st === :ok && (st = r.status)
    return PermanentEstimate{T}(r.method, r.regime, r.mu, r.logvalue, r.phase, lo, hi,
                                r.logstderr, r.nsamples, r.seed, st, r.estimate, r.stderr,
                                r.bound, r.conf, nothing, r.ess, r.marginals)
end

# Sequential importance sampling for a fully indecomposable non-negative block (n ≥ 2),
# with the certified bracket of `permanent_bounds`.
_sis_result(B::Matrix{Float64}, nsamples, conf::Float64, seed64::UInt64, threads::Bool,
            marginals::Bool, proposal::Symbol = :sinkhorn) =
    _sis_result(_nonnegative_support(B, "permanent_estimate"), nsamples, conf, seed64,
                threads, marginals, proposal)

function _sis_result(sb::_Support, nsamples, conf::Float64, seed64::UInt64,
                     threads::Bool, marginals::Bool, proposal::Symbol = :sinkhorn)
    g = _sis_graph(sb; bp = proposal === :bp)
    N = nsamples === nothing ? SIS_DEFAULT_SAMPLES : Int(nsamples)
    r = _sis_estimate(g, N, seed64, threads, marginals)
    lo, hi = _bounds(sb, 1e-12, 10_000, true)
    M = nothing
    rm = r.marginals              # read once: Julia 1.10 does not narrow a field's type
    rm === nothing || (M = _result_matrix(sb.sparse, g.n, g.erow, g.ecol, rm))
    if r.logmean == -Inf
        return PermanentEstimate{Float64}(:sis, :general, NaN, -Inf, 0.0, lo, hi, NaN, N,
                                          seed64, :no_completed_trajectory, 0.0, NaN, NaN,
                                          conf, nothing, 0.0, M)
    end
    l = r.logmean + g.offset
    est = exp(l)
    return PermanentEstimate{Float64}(:sis, :general, NaN, l, 1.0, lo, hi, r.relstderr, N,
                                      seed64, _bracket_status(l, lo, hi), est,
                                      est * r.relstderr, NaN, conf, nothing, r.ess, M)
end

# Self-normalised edge marginals of a non-negative block computed exactly:
# a_ij per(A without row i, column j) / per(A).
function _exact_marginals(B::Matrix{Float64})
    size(B, 1) == 1 && return ones(1, 1)
    D = permanent_minors(B)
    p = permanent(B)
    return B .* D ./ p
end

# The marginals of the whole matrix from those of its blocks; `nothing` unless every
# block has them.
function _assemble_marginals(n::Int, blocks, parts::Vector{PermanentEstimate{Float64}})
    M = zeros(n, n)
    for ((r, c), p) in zip(blocks, parts)
        pm = p.marginals
        pm === nothing && return nothing
        M[r, c] = pm::Matrix{Float64}          # dense input: every block's is dense
    end
    return M
end
_assemble_marginals(n::Int, blocks, parts) = nothing

# The same for sparse input, as a SparseMatrixCSC (blocks' marginals dense or sparse).
function _assemble_marginals_sparse(n::Int, blocks, parts::Vector{PermanentEstimate{Float64}})
    I = Int[]; J = Int[]; V = Float64[]
    for ((r, c), p) in zip(blocks, parts)
        pm = p.marginals
        pm === nothing && return nothing
        _foreach_stored(pm) do i, j, x
            if !iszero(x)
                push!(I, r[i]); push!(J, c[j]); push!(V, x)
            end
        end
    end
    return _result_matrix(true, n, I, J, V)
end
_assemble_marginals_sparse(n::Int, blocks, parts) = nothing

# An exact block, with its marginals if asked (non-negative real blocks only).
function _exact_block(::Type{T}, A::Matrix, threads::Bool, marginals::Bool) where {T}
    l, s = logpermanent(A; threads)
    r = _exact_estimate(T, l, s)
    (marginals && T === Float64 && _nonnegative_real(A) && isfinite(l)) || return r
    return PermanentEstimate{T}(r.method, r.regime, r.mu, r.logvalue, r.phase, r.loglower,
                                r.logupper, r.logstderr, r.nsamples, r.seed, r.status,
                                r.estimate, r.stderr, r.bound, r.conf, nothing, r.ess,
                                _exact_marginals(Matrix{Float64}(A)))
end

# method = :sis on the whole matrix: by blocks of the fine decomposition.
function _sis_whole(A::AbstractMatrix, nsamples, conf::Float64, seed64::UInt64,
                    threads::Bool, marginals::Bool, proposal::Symbol = :sinkhorn)
    fname = "permanent_estimate(method = :sis)"
    n, I, J, X = _nonnegative_entries(A, fname)
    s = _support_from_entries(n, I, J, Float64[_logpos(x) for x in X], _is_sparse(A))
    n == 0 && return _exact_estimate(Float64, 0.0, 1.0)
    s.matched || return _exact_estimate(Float64, -Inf, 0.0)
    parts = PermanentEstimate{Float64}[]
    for (sb, x, bseed) in _sis_blocks(s, n, I, J, X, seed64)
        push!(parts, sb === nothing ? _exact_block(Float64, fill(x, 1, 1), threads, marginals) :
                     _sis_result(sb, nsamples, conf, bseed, threads, marginals, proposal))
    end
    M = !marginals ? nothing : s.sparse ? _assemble_marginals_sparse(n, s.blocks, parts) :
        _assemble_marginals(n, s.blocks, parts)
    return _combine_estimates(parts, conf, seed64, M)
end

# The blocks of the support `s` of the entries (I, J, X), as they are sampled: for each, its
# own support from the entries converted to Float64 (`nothing` for a single entry), the
# entry itself if single, and the seed of its random streams.
function _sis_blocks(s::_Support, n::Int, I, J, X, seed64::UInt64)
    ptr, perm = _csr_order(n, I, J)
    nb = length(s.blocks)
    out = Tuple{Union{Nothing, _Support}, Float64, UInt64}[]
    loc = zeros(Int, n)
    for (k, (r, c)) in enumerate(s.blocks)
        for (q, j) in enumerate(c)
            loc[j] = q
        end
        bI = Int[]; bJ = Int[]; bV = Float64[]
        for (p, i) in enumerate(r), t in ptr[i]:(ptr[i + 1] - 1)
            j = J[perm[t]]
            s.colblock[j] == k || continue
            push!(bI, p); push!(bJ, loc[j]); push!(bV, Float64(X[perm[t]]))
        end
        if length(r) == 1
            push!(out, (nothing, bV[1], seed64))
        else
            bseed = nb == 1 ? seed64 : last(_splitmix64(seed64 + UInt64(k)))
            sb = _support_from_entries(length(r), bI, bJ, Float64[_logpos(x) for x in bV],
                                       s.sparse)
            push!(out, (sb, NaN, bseed))
        end
    end
    return out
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
                     maxwork::Float64, allow_random::Bool, marginals::Bool,
                     proposal::Symbol = :sinkhorn) where {T}
    n = size(A, 1)
    what = nblocks == 1 ? "the matrix" : "block $k ($n×$n)"
    (n == 1 || _exact_cost(A) <= maxwork) && return _exact_block(T, A, threads, marginals)
    B = _estimate_input(A)
    μ, π, _ = _best_dominance(B)
    nonneg = _nonnegative_real(B)
    bseed = nblocks == 1 ? seed64 : last(_splitmix64(seed64 + UInt64(k)))
    if allow_random && π !== nothing && μ >= mumin
        r = _walk_result(B, nsamples, rtol, conf, bseed, threads, mumin, what)
        if nonneg
            s = _nonnegative_support(B, "permanent_estimate")
            lo, hi = _bounds(s, 1e-12, 10_000, true)
            r = _with_bracket(r, lo, hi)
        end
        return r
    end
    if nonneg
        allow_random && return _sis_result(Matrix{Float64}(B), nsamples, conf, bseed, threads,
                                           marginals, proposal)
        return _bethe_result(_nonnegative_support(B, "permanent_estimate"))
    end
    why = π === nothing ? "it is not permutationally dominant" :
          "its dominance factor μ = $(_sig(μ, 4)) is below mumin = $mumin"
    allow_random || (why *= " (and allow_random = false rules out the walk)")
    throw(ArgumentError(
        "permanent_estimate(method = :auto) has no method for $what: an exact value is " *
        "estimated at $(_fmt_cost(_exact_cost(A))) units of work, above maxwork = " *
        "$(_fmt_cost(maxwork)); the walk estimator does not apply because $why; and the " *
        "sampling and Bethe methods need non-negative real entries. Raise maxwork, lower mumin, " *
        "or use method = :gurvits for an additive-error estimate"))
end

function _auto_estimate(A::AbstractMatrix, nsamples, rtol, conf::Float64, seed64::UInt64,
                        threads::Bool, mumin::Float64, maxwork::Float64, allow_random::Bool,
                        marginals::Bool, proposal::Symbol = :sinkhorn)
    S = _concrete_eltype(A)
    S <: Union{Real, Complex} || throw(ArgumentError(
        "permanent_estimate needs real or complex entries; element type $S is not supported"))
    T = S <: Complex ? ComplexF64 : Float64
    _is_sparse(A) && return _auto_sparse(T, A, nsamples, rtol, conf, seed64, threads, mumin,
                                         maxwork, allow_random, marginals, proposal)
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
                                             threads, mumin, maxwork, allow_random, marginals,
                                             proposal)
                                 for (k, (r, c)) in enumerate(blocks)]
    M = marginals ? _assemble_marginals(n, blocks, parts) : nothing
    return _combine_estimates(parts, conf, seed64, M)
end

# :auto for sparse input. The fine blocks come from the stored entries; a block of at most
# SPARSE_PLAN_MAX rows is made dense and handled exactly as for dense input, a larger one
# by `_auto_block_sparse`, which never computes it exactly (the cost model and the exact
# methods need a dense matrix).
function _auto_sparse(::Type{T}, A::AbstractMatrix, nsamples, rtol, conf::Float64,
                      seed64::UInt64, threads::Bool, mumin::Float64, maxwork::Float64,
                      allow_random::Bool, marginals::Bool, proposal::Symbol) where {T}
    m, n = size(A)
    m == n || throw(ArgumentError("permanent_estimate needs a square matrix; got $m×$n " *
                                  "(rectangular matrices are not supported yet)"))
    C = _csr_matrix(A, identity, "permanent_estimate")
    n == 0 && return _exact_estimate(T, 0.0, 1)
    blocks = [(collect(1:n), collect(1:n))]
    if n >= 2 && length(C.col) < n * n
        dm = _fine_decomposition(C.ptr, C.col, n)
        dm.matched || return _exact_estimate(T, -Inf, 0)
        blocks = dm.blocks
    end
    nb = length(blocks)
    E = eltype(A)
    loc = zeros(Int, n)
    parts = PermanentEstimate{T}[]
    for (k, (r, c)) in enumerate(blocks)
        for (q, j) in enumerate(c)
            loc[j] = q
        end
        bI = Int[]; bJ = Int[]; bV = eltype(C.val)[]
        for (p, i) in enumerate(r), t in C.ptr[i]:(C.ptr[i + 1] - 1)
            q = loc[C.col[t]]
            q == 0 && continue
            push!(bI, p); push!(bJ, q); push!(bV, C.val[t])
        end
        for j in c
            loc[j] = 0
        end
        mb = length(r)
        if mb <= SPARSE_PLAN_MAX
            D = Matrix{E}(undef, mb, mb)
            fill!(D, zero(E))
            for t in eachindex(bI)
                D[bI[t], bJ[t]] = bV[t]
            end
            push!(parts, _auto_block(T, D, k, nb, rtol, nsamples, conf, seed64, threads,
                                     mumin, maxwork, allow_random, marginals, proposal))
        else
            push!(parts, _auto_block_sparse(T, mb, bI, bJ, bV, k, nb, rtol, nsamples, conf,
                                            seed64, threads, mumin, allow_random,
                                            marginals, proposal))
        end
    end
    M = marginals ? _assemble_marginals_sparse(n, blocks, parts) : nothing
    return _combine_estimates(parts, conf, seed64, M)
end

# A fully indecomposable block of more than SPARSE_PLAN_MAX rows (entries bV at (bI, bJ)),
# as `_auto_block` without the exact value.
function _auto_block_sparse(::Type{T}, mb::Int, bI::Vector{Int}, bJ::Vector{Int}, bV,
                            k::Int, nblocks::Int, rtol, nsamples, conf::Float64,
                            seed64::UInt64, threads::Bool, mumin::Float64,
                            allow_random::Bool, marginals::Bool,
                            proposal::Symbol) where {T}
    what = nblocks == 1 ? "the matrix" : "block $k ($mb×$mb)"
    F = T
    ptr, perm = _csr_order(mb, bI, bJ)
    B = _CSRMatrix(mb, ptr, bJ[perm], F[convert(F, x) for x in bV[perm]])
    μ, π, _ = _best_dominance(B)
    nonneg = all(x -> isreal(x) && real(x) >= 0, bV)
    bseed = nblocks == 1 ? seed64 : last(_splitmix64(seed64 + UInt64(k)))
    sb() = _support_from_entries(mb, bI, bJ, Float64[_logpos(Float64(real(x))) for x in bV],
                                 true)
    if allow_random && π !== nothing && μ >= mumin
        r = _walk_result(B, nsamples, rtol, conf, bseed, threads, mumin, what)
        if nonneg
            lo, hi = _bounds(sb(), 1e-12, 10_000, true)
            r = _with_bracket(r, lo, hi)
        end
        return r
    end
    if nonneg
        allow_random && return _sis_result(sb(), nsamples, conf, bseed, threads, marginals,
                                           proposal)
        return _bethe_result(sb())
    end
    why = π === nothing ? "it is not permutationally dominant" :
          "its dominance factor μ = $(_sig(μ, 4)) is below mumin = $mumin"
    allow_random || (why *= " (and allow_random = false rules out the walk)")
    throw(ArgumentError(
        "permanent_estimate(method = :auto) has no method for $what of a sparse matrix: " *
        "it has more than $SPARSE_PLAN_MAX rows, so it is not made dense for an exact " *
        "value; the walk estimator does not apply because $why; and the sampling and " *
        "Bethe methods need non-negative real entries. Lower mumin, or call permanent " *
        "on Matrix(A) for an exact value"))
end

# The permanent is the product of the blocks': logs and bounds add, standard errors
# combine as a root sum of squares (the blocks are sampled independently).
function _combine_estimates(parts::Vector{PermanentEstimate{T}}, conf::Float64,
                            seed64::UInt64, marg = nothing) where {T}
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
    esss = [p.ess for p in parts if !isnan(p.ess)]
    ess = isempty(esss) ? NaN : minimum(esss)
    if length(parts) == 1
        p = parts[1]
        return PermanentEstimate{T}(p.method, p.regime, p.mu, p.logvalue, p.phase, p.loglower,
                                    p.logupper, p.logstderr, p.nsamples, p.seed, p.status,
                                    p.estimate, p.stderr, p.bound, p.conf, parts, p.ess, marg)
    end
    return PermanentEstimate{T}(method, regime, mu, l, phase, lo, hi, lstd, N,
                                sampled ? seed64 : nothing, status, est, stderr, bound,
                                bconf, parts, ess, marg)
end

# ------------------------------------------------------------------ public

"""
    permanent_estimate(A; method = :gurvits, nsamples = nothing, atol = nothing,
                       rtol = nothing, conf = 0.99, seed = nothing, threads = true,
                       mumin = 1.25, maxwork = 1e10, allow_random = true,
                       marginals = false, proposal = nothing)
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
* `:sis`: sequential importance sampling for **non-negative** matrices (Rasmussen's
  unbiased estimator with minimum-degree ordering, Sinkhorn-scaled proposals repaired
  locally after each step, and Dulmage–Mendelsohn filtering, after Elbek et al.), per
  fine block, with the certified bracket of [`permanent_bounds`](@ref). The estimate
  is unbiased; `logstderr` is its relative standard error and `ess` the effective
  sample size. `nsamples` trajectories (default ``10^4``) per block. With
  `marginals = true`, it also estimates every edge marginal. With `proposal = :bp`
  the proposals come instead from fractional belief propagation carried along each
  trajectory and repaired around each removed pair, with a defensive mixture that
  keeps the estimator unbiased and an exact finish on the last 12 rows (after Chen &
  Liu). It costs more per trajectory but has a far larger effective sample size on
  sparse and weighted blocks (2× to 70× more per second in our benchmarks on banded,
  cyclic, 3-regular and grid matrices), where the Sinkhorn proposals can
  underestimate badly. `:sinkhorn` is the default for `:sis`; `:auto` uses `:bp`.
* `:bethe`: the Bethe approximation ([`bethe_permanent`](@ref)), with the certified
  bracket of [`permanent_bounds`](@ref). Non-negative real matrices; deterministic. The
  Bethe permanent is a lower bound; where another certified lower bound (van der
  Waerden's, on dense matrices) is larger, the value is raised to it.
* `:exact`: [`logpermanent`](@ref), as a `PermanentEstimate`.
* `:auto`: splits `A` into fully indecomposable blocks (fine Dulmage–Mendelsohn) and,
  for each, computes it exactly if `MatrixPermanents.plan` estimates at most `maxwork`
  units of work (`1e10` is about a second on one core); else uses the walk if
  `allow_random` and its ``\\mu \\ge`` `mumin`, adding the certified bracket of
  `permanent_bounds` for a non-negative real block; else, for a non-negative real
  block, `:sis` (or the Bethe approximation if not `allow_random`); else throws an
  `ArgumentError` naming the block. The blocks' logarithms and bounds add and their
  standard errors combine as a root sum of squares; `blocks` holds each block's result.
  `rtol` applies to each walk block, `nsamples` to each sampled block, and
  `marginals = true` assembles the marginals when every block has them. Its sampled
  blocks use `proposal = :bp` unless `proposal = :sinkhorn` is given. For a
  `SparseMatrixCSC`, a block of more than 2048 rows is never made dense, so it is not
  computed exactly: it goes to the walk or `:sis` (call `permanent` on `Matrix(A)` for
  an exact value).

Sparse input: with SparseArrays loaded, a `SparseMatrixCSC` is read through its stored
entries by `:walk`, `:sis`, `:bethe` and `:auto` (stored zeros are ignored), in memory
proportional to its nonzeros, and `marginals` is then a `SparseMatrixCSC`. The values
are those of `Matrix(A)`, bit for bit, except that the walk draws from per-row tables of
nonzeros (the same distribution, different samples) and `:auto` does not compute blocks
of more than 2048 rows exactly. `:gurvits` and `:exact` make the matrix dense.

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

julia> B = [1.0 2 0 1; 0 1 3 1; 2 0 1 1; 1 1 0 2];           # per = 45

julia> s = permanent_estimate(B; method = :sis, nsamples = 10^4, seed = 1);

julia> abs(s.estimate - 45) < 4s.stderr, s.loglower <= log(45) <= s.logupper
(true, true)
```
"""
function permanent_estimate(A::AbstractMatrix; method::Symbol = :gurvits,
                            nsamples::Union{Nothing, Integer} = nothing,
                            atol::Union{Nothing, Real} = nothing,
                            rtol::Union{Nothing, Real} = nothing, conf::Real = 0.99,
                            seed::Union{Nothing, Integer} = nothing, threads::Bool = true,
                            mumin::Real = WALK_MU_MIN, maxwork::Real = ESTIMATE_MAX_WORK,
                            allow_random::Bool = true, marginals::Bool = false,
                            proposal::Union{Nothing, Symbol} = nothing)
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
        "additive, use atol; :sis has no a-priori sample count, give nsamples"))
    marginals && !(method in (:sis, :auto)) && throw(ArgumentError(
        "marginals = true applies to method = :sis and :auto (non-negative matrices)"))
    proposal === nothing || proposal in (:sinkhorn, :bp) || throw(ArgumentError(
        "unknown proposal $(repr(proposal)); use :sinkhorn or :bp"))
    proposal === nothing || method in (:sis, :auto) || throw(ArgumentError(
        "proposal applies to the sequential importance sampling of method = :sis and :auto"))
    prop = proposal !== nothing ? proposal : method === :auto ? :bp : :sinkhorn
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
    method === :sis &&
        return Base.inferencebarrier(_sis_whole)(A, nsamples, c, seed64, threads,
                                                 marginals, prop)::PermanentEstimate{T}
    if method === :walk
        _is_sparse(A) && return Base.inferencebarrier(_walk_sparse)(
            A, nsamples, rtol, c, seed64, threads, Float64(mumin))::PermanentEstimate{T}
        B = _estimate_input(A)
        TB = eltype(B)
        n = size(B, 1)
        n == 0 && return _exact_estimate(TB, 0.0, 1, :walk)
        if any(i -> all(iszero, view(B, i, :)), 1:n) || any(j -> all(iszero, view(B, :, j)), 1:n)
            return _exact_estimate(TB, -Inf, 0, :walk)
        end
        n == 1 && return _exact_estimate(TB, _log_phase(B[1, 1])..., :walk)
        return _walk_result(B, nsamples, rtol, c, seed64, threads, Float64(mumin), "the matrix")
    end
    return Base.inferencebarrier(_auto_estimate)(A, nsamples, rtol, c, seed64, threads,
                                                 Float64(mumin), Float64(maxwork),
                                                 allow_random, marginals,
                                                 prop)::PermanentEstimate{T}
end

# method = :walk for sparse input: the same checks as `_estimate_input`, on the stored
# entries only.
function _sparse_estimate_input(A::AbstractMatrix)
    T = eltype(A)
    T <: Union{BigFloat, Complex{BigFloat}} && throw(ArgumentError(
        "permanent_estimate samples in Float64; a BigFloat matrix would lose its " *
        "precision. Use permanent for an exact or full-precision value"))
    T <: Union{Real, Complex} || throw(ArgumentError(
        "permanent_estimate needs real or complex entries; element type $T is not supported"))
    m, n = size(A)
    m == n || throw(ArgumentError("permanent_estimate needs a square matrix; got $m×$n " *
                                  "(rectangular matrices are not supported yet)"))
    F = _estimate_type(T)
    return _csr_matrix(A, x -> convert(F, x), "permanent_estimate")
end

function _walk_sparse(A::AbstractMatrix, nsamples, rtol, c::Float64, seed64::UInt64,
                      threads::Bool, mumin::Float64)
    B = _sparse_estimate_input(A)
    T = eltype(B.val)
    n = B.n
    n == 0 && return _exact_estimate(T, 0.0, 1, :walk)
    hascol = falses(n)
    for j in B.col
        hascol[j] = true
    end
    if any(i -> B.ptr[i + 1] == B.ptr[i], 1:n) || !all(hascol)
        return _exact_estimate(T, -Inf, 0, :walk)
    end
    n == 1 && return _exact_estimate(T, _log_phase(B.val[1])..., :walk)
    return _walk_result(B, nsamples, rtol, c, seed64, threads, mumin, "the matrix")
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
    isnan(r.ess) || field("ESS", _sig(r.ess, 4))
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

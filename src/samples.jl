# `sample_permutations`: the weighted permutations of sequential importance sampling
# (sis.jl), handed to a function of the caller's.

"""
    sample_permutations(f, A; nsamples = 10^4, proposal = :bp, seed = nothing,
                        threads = true) -> PermanentEstimate{Float64}

Draw weighted random permutations of a square non-negative matrix `A` and call
`f(σ, logw)` for each. Row `i` is matched to column `σ[i]`, and `exp(logw)` is the
importance weight ``\\prod_i a_{i,σ(i)} / q(σ)``, where ``q(σ)`` is the probability of
drawing ``σ``. So for any function ``h`` of a permutation,

```math
\\sum_σ h(σ) \\prod_i a_{i,σ(i)} = \\mathbb{E}\\big[h(σ)\\, e^{\\text{logw}}\\big],
```

and the weighted mean ``\\sum_s w_s h(σ_s) / \\sum_s w_s`` estimates the average of ``h``
over permutations drawn with probability proportional to their weight in ``\\operatorname{per}(A)``.
The permanent and the edge marginals are special cases, which [`permanent_estimate`](@ref)
computes with `method = :sis`.

* `σ` is a `Vector{Int}` that is **reused**: `copy` it to keep it.
* `f` is called for one sample at a time, always in the same order, on the task that called
  `sample_permutations`. It needs no locks. Only the sampling uses several threads.
* A trajectory that completes no permutation has weight 0. `f` is not called for it, but it
  counts in `nsamples`: divide a sum of weights by `nsamples`, not by the number of calls.
* `exp(logw)` can overflow. Subtract a constant first, such as `last(permanent_bounds(A))`,
  which cancels in a weighted mean.
* A weighted mean has a bias of order `1/nsamples`, and its error can be large while `ess` is
  small. Independent runs with different seeds show its spread.

The result describes the weights: `logvalue` is the log of their mean, an unbiased estimate of
``\\operatorname{per}(A)``, `logstderr` its relative standard error and `ess` the effective
sample size, with the certified bracket of [`permanent_bounds`](@ref). If no permutation has a
positive weight, `f` is never called and the value is 0.

A matrix that splits into several fully indecomposable blocks gets a permutation of each block,
drawn independently, and the weight is their product. The effective sample size therefore
falls with the number of blocks. To study one block, pass that block alone.

`proposal` is `:bp` (belief propagation, also what `method = :auto` uses) or `:sinkhorn`, as in
[`permanent_estimate`](@ref), whose default for `:sis` is `:sinkhorn`. With the same `proposal`,
`seed` and `nsamples`, both draw the same trajectories. The samples are the same for any number of
threads. A `SparseMatrixCSC` is read through its stored entries.

# Examples

The probability that a random permutation, weighted by `B`, has exactly one fixed point:

```jldoctest
julia> B = [1.0 2 0 1; 0 1 3 1; 2 0 1 1; 1 1 0 2];           # per = 45

julia> total = one_fixed = 0.0;

julia> r = sample_permutations(B; nsamples = 10^4, seed = 1) do σ, logw
           global total += exp(logw)
           count(i -> σ[i] == i, 1:4) == 1 && (global one_fixed += exp(logw))
       end;

julia> r.estimate ≈ 45, isapprox(one_fixed / total, 29/45; atol = 0.02)
(true, true)
```
"""
function sample_permutations(f::F, A::AbstractMatrix; nsamples::Integer = SIS_DEFAULT_SAMPLES,
                             proposal::Symbol = :bp, seed::Union{Nothing, Integer} = nothing,
                             threads::Bool = true) where {F}
    nsamples >= 2 || throw(ArgumentError(
        "nsamples must be at least 2 (for a standard error); got $nsamples"))
    proposal in (:sinkhorn, :bp) || throw(ArgumentError(
        "unknown proposal $(repr(proposal)); use :sinkhorn or :bp"))
    seed64 = seed === nothing ? last(_splitmix64(UInt64(time_ns()))) : seed % UInt64
    n, I, J, X = _nonnegative_entries(A, "sample_permutations")
    s = _support_from_entries(n, I, J, Float64[_logpos(x) for x in X], _is_sparse(A))
    s.matched || return _exact_estimate(Float64, -Inf, 0.0)
    fixed = zeros(Int, n)              # the columns of the rows with no choice
    lo = hi = 0.0                      # the certified bracket
    offset = 0.0                       # what the trajectories' own log weights leave out
    parts = _SamplePart[]
    for ((r, c), (sb, x, bseed)) in zip(s.blocks, _sis_blocks(s, n, I, J, X, seed64))
        if sb === nothing
            fixed[r[1]] = c[1]
            lo += log(x)
            hi += log(x)
            offset += log(x)
        else
            g = _sis_graph(sb; bp = proposal === :bp)
            l, h = _bounds(sb, 1e-12, 10_000, true)
            lo += l
            hi += h
            push!(parts, _SamplePart(g, collect(Int, r), collect(Int, c), bseed))
            offset += g.offset
        end
    end
    return _sample_permutations(f, parts, fixed, offset, lo, hi, Int(nsamples), seed64, threads)
end

# A block to sample: its graph, its rows and columns in the matrix, its seed.
struct _SamplePart
    g::_SISGraph
    rows::Vector{Int}
    cols::Vector{Int}
    seed::UInt64
end

# The trajectories of stream `b`, one per column of `perms`, with their log weights in
# `logw`: the trajectories of `_sis_block`, in the same order.
function _sample_block!(perms::Matrix{Int}, logw::Vector{Float64}, parts::Vector{_SamplePart},
                        b::Int, len::Int)
    fill!(logw, 0.0)
    for p in parts
        g = p.g
        W = _SISWork(g)
        st = _xoshiro_stream(p.seed, b)
        for s in 1:len
            l, st = _sis_trajectory!(W, g, st)
            logw[s] += l
            l == -Inf && continue
            for e in W.chosen
                perms[p.rows[g.erow[e]], s] = p.cols[g.ecol[e]]
            end
        end
    end
    return nothing
end

# Waves of one block of SIS_BLOCK samples per task; after each wave, `f` in sample order.
function _sample_permutations(f::F, parts::Vector{_SamplePart}, fixed::Vector{Int},
                              offset::Float64, lo::Float64, hi::Float64, N::Int,
                              seed64::UInt64, threads::Bool) where {F}
    L = SIS_BLOCK
    nb = cld(N, L)
    blocklen(b) = b < nb ? L : N - (nb - 1) * L
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    perms = [repeat(fixed, 1, min(L, N)) for _ in 1:ntasks]
    logws = [zeros(min(L, N)) for _ in 1:ntasks]
    σ = copy(fixed)
    m = -Inf                           # the largest log weight; sums are relative to it
    s1 = s2 = 0.0
    for wave in 1:ntasks:nb
        bs = wave:min(wave + ntasks - 1, nb)
        if length(bs) == 1
            _sample_block!(perms[1], logws[1], parts, wave, blocklen(wave))
        else
            tasks = Vector{Task}(undef, length(bs))
            for (k, b) in enumerate(bs)
                P, w = perms[k], logws[k]
                tasks[k] = Threads.@spawn _sample_block!(P, w, parts, b, blocklen(b))
            end
            foreach(wait, tasks)
        end
        for (k, b) in enumerate(bs), s in 1:blocklen(b)
            l = logws[k][s] + offset
            l == -Inf && continue
            if l > m
                q = exp(m - l)
                s1 *= q
                s2 *= q * q
                m = l
            end
            x = exp(l - m)
            s1 += x
            s2 += x * x
            copyto!(σ, view(perms[k], :, s))
            f(σ, l)
        end
    end
    m == -Inf && return PermanentEstimate{Float64}(:sis, :general, NaN, -Inf, 0.0, lo, hi, NaN,
                                                   N, seed64, :no_completed_trajectory, 0.0,
                                                   NaN, NaN, 0.99, nothing, 0.0, nothing)
    mean1 = s1 / N
    rel = sqrt(max(s2 / N - mean1^2, 0.0) / (N - 1)) / mean1
    l = m + log(mean1)
    return PermanentEstimate{Float64}(:sis, :general, NaN, l, 1.0, lo, hi, rel, N, seed64,
                                      _bracket_status(l, lo, hi), exp(l), exp(l) * rel, NaN,
                                      0.99, nothing, s1^2 / s2, nothing)
end

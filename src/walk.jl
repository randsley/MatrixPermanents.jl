# Mann's walk estimator for permutationally dominant matrices (R. L. Mann, "Fast
# algorithms for permanents of permutationally-dominant matrices", arXiv:2611.33485).
#
# With π the permutation that picks the largest entry of each row, per(A) =
# Π_u a_u,π(u) · Z_P, where Z_P is the partition function of the cycle polymer model
# with weights w_γ = Π_{u∈γ} a_u,π(γ(u)) / a_u,π(u) (Lemma 1). If A is μ-permutationally
# dominant, μ Σ_{v≠π(u)} |a_uv| ≤ |a_u,π(u)| with μ > 1, then log Z_P is an absolutely
# convergent sum over closed walks (Lemma 3, via Viennot's heaps of pieces), and one
# random walk gives an unbiased sample X of it (Definition 2, Lemma 4):
#
#   start at a uniform row u; from v, step to x ≠ v with probability
#   |a_v,π(x)| / |a_v,π(v)|, or stop with the remaining probability; erase loops as
#   they close (the loop-erased path ρ, the cycles erased so far Γ); whenever the walk
#   returns to u, add (-1)^(|Γ|-1) n / (|Γ| |γ|) · Π_{γ'∈Γ} w_γ'/|w_γ'| to X, where γ
#   is the cycle just closed.
#
# E[X] = log Z_P and E|X|² ≤ n²(μ² + 1)/(4(μ² - 1)²). The product of the unit phases
# w/|w| over the erased cycles is the product of the phases of the steps taken, since
# every step of a closed walk lies on exactly one erased cycle. Each step costs O(1)
# with one alias table per row (Walker 1977; Vose 1991), O(n²) to build.

# ------------------------------------------------------------------ dominance

# _dominance(A) -> (μ, π)
#
# The dominance factor of `A` for the permutation `π` that picks the largest |entry| of
# each row: `μ = 1 / max_u Σ_{v≠π(u)} |a_uv| / |a_u,π(u)|` (`Inf` when every row has a
# single nonzero), or `(0.0, nothing)` when those positions do not form a permutation (then
# `A` is not μ-dominant for any μ > 1).
function _dominance(A::AbstractMatrix)
    n = size(A, 1)
    π = zeros(Int, n)
    taken = falses(n)
    @inbounds for u in 1:n
        best = 0.0
        k = 0
        for v in 1:n
            a = Float64(abs(A[u, v]))
            if a > best
                best, k = a, v
            end
        end
        (k == 0 || taken[k]) && return 0.0, nothing
        taken[k] = true
        π[u] = k
    end
    ρ = 0.0
    @inbounds for u in 1:n
        s = 0.0
        for v in 1:n
            v == π[u] || (s += Float64(abs(A[u, v])))
        end
        ρ = max(ρ, s / Float64(abs(A[u, π[u]])))
    end
    return (iszero(ρ) ? Inf : 1 / ρ), π
end

"""
    MatrixPermanents.dominance(A) -> (; mu, perm, transposed)

The dominance factor ``\\mu`` that `permanent_estimate(A; method = :walk)` uses, without
the cost model and decomposition of [`MatrixPermanents.plan`](@ref). For a square
matrix ``B``, let ``\\pi`` pick the largest ``|b_{uv}|`` of each row ``u`` (the first, on
ties). When these positions form a permutation,

```math
\\mu(B) = \\Bigl(\\max_u \\sum_{v \\ne \\pi(u)} |b_{uv}| \\,/\\, |b_{u\\pi(u)}|\\Bigr)^{-1},
```

`Inf` when every row has a single nonzero; otherwise ``\\mu(B) = 0``. `mu` is the larger
of ``\\mu(A)`` and ``\\mu(A^T)`` (the permanent is the same), with `transposed` saying
whether it is ``A^T``'s, and `perm` its ``\\pi`` (for ``A^T``, `perm[j]` is the row of
column ``j``'s largest entry), or `nothing` when `mu` is 0. The walk estimator needs
``\\mu > 1``. `permanent_estimate` refuses ``\\mu`` below `mumin`, whose default is
1.25, and `:auto` uses the walk only above it.

# Examples
```jldoctest
julia> d = MatrixPermanents.dominance([4.0 1 1; 1 4 1; 0 1 4]);

julia> d.mu, d.perm, d.transposed
(2.0, [1, 2, 3], false)

julia> MatrixPermanents.dominance([1.0 2; 3 4]).mu        # row maxima share a column
0.0
```
"""
function dominance(A::AbstractMatrix)
    m, n = size(A)
    m == n || throw(ArgumentError("dominance needs a square matrix; got $m×$n"))
    S = _concrete_eltype(A)
    S <: Union{Real, Complex} || throw(ArgumentError(
        "dominance needs real or complex entries; element type $S is not supported"))
    for j in 1:n, i in 1:n
        isfinite(A[i, j]) || throw(ArgumentError("dominance needs finite entries; " *
                                                 "A[$i, $j] = $(A[i, j])"))
    end
    B = Matrix(A)
    μ, π = _dominance(B)
    μt, πt = _dominance(permutedims(B))
    μt > μ && return (; mu = μt, perm = πt, transposed = true)
    return (; mu = μ, perm = π, transposed = false)
end

# The larger of the dominance factors of A and Aᵀ (per(A) = per(Aᵀ)), with the matrix it
# belongs to.
function _best_dominance(B::Matrix)
    μ, π = _dominance(B)
    Bt = permutedims(B)
    μt, πt = _dominance(Bt)
    return μt > μ ? (μt, πt, Bt) : (μ, π, B)
end

# ------------------------------------------------------------------ tables

_phase_of(x::Real) = Float64(sign(x))
_phase_of(z::Complex) = iszero(z) ? zero(ComplexF64) : ComplexF64(z / abs(z))

# For each row v, one alias table over n outcomes: outcome x ≠ v moves to x with
# probability |a_v,π(x)| / |a_v,π(v)|, outcome v stops. `phase[x, v]` is the unit phase
# of a_v,π(x) / a_v,π(v). Columns of the tables belong to rows of A, so one walk step
# reads one column.
struct _WalkTables{P}
    n::Int
    prob::Matrix{Float64}
    alias::Matrix{Int32}
    phase::Matrix{P}
end

function _walk_tables(B::Matrix{T}, π::Vector{Int}) where {T}
    n = size(B, 1)
    P = T <: Complex ? ComplexF64 : Float64
    prob = Matrix{Float64}(undef, n, n)
    alias = Matrix{Int32}(undef, n, n)
    phase = Matrix{P}(undef, n, n)
    p = Vector{Float64}(undef, n)
    small = Int[]
    large = Int[]
    for v in 1:n
        d = B[v, π[v]]
        ad = Float64(abs(d))
        s = 0.0
        for x in 1:n
            x == v && continue
            p[x] = Float64(abs(B[v, π[x]])) / ad
            s += p[x]
            phase[x, v] = _phase_of(B[v, π[x]] / d)
        end
        p[v] = max(1 - s, 0.0)
        phase[v, v] = one(P)
        # Vose's alias method on n·p (which sums to n).
        empty!(small); empty!(large)
        for x in 1:n
            p[x] *= n
            p[x] < 1 ? push!(small, x) : push!(large, x)
        end
        while !isempty(small) && !isempty(large)
            l = pop!(small)
            g = pop!(large)
            prob[l, v] = p[l]
            alias[l, v] = g
            p[g] = (p[g] + p[l]) - 1
            p[g] < 1 ? push!(small, g) : push!(large, g)
        end
        for x in large
            prob[x, v] = 1.0
            alias[x, v] = x
        end
        for x in small                        # only rounding leaves these
            prob[x, v] = 1.0
            alias[x, v] = x
        end
    end
    return _WalkTables{P}(n, prob, alias, phase)
end

# Uniform integer in 1:n and uniform Float64 in [0, 1) from 64 random bits.
@inline _uniform_index(r::UInt64, n::Int) = Int((widemul(r, UInt64(n)) >> 64) % UInt64) + 1
@inline _uniform01(r::UInt64) = Float64(r >> 11) * 0x1.0p-53

# ------------------------------------------------------------------ sampling

# _walk_block(W, seed, b, len) -> (S, S2)
#
# Sum of `len` walk samples X and of |X|², from stream `b` of `seed`. `ρ` (the loop-erased
# path) and `pos` (each element's position in it, 0 if absent) are reused between walks.
function _walk_block(W::_WalkTables{P}, seed::UInt64, b::Int, len::Int) where {P}
    n = W.n
    st = _xoshiro_stream(seed, b)
    ρ = Vector{Int32}(undef, n)
    pos = zeros(Int32, n)
    S = zero(P)
    S2 = 0.0
    @inbounds for _ in 1:len
        r, st = _xoshiro_next(st)
        u = _uniform_index(r, n)
        ρ[1] = u
        pos[u] = 1
        len_ρ = 1
        v = u
        X = zero(P)
        ph = one(P)
        Γ = 0
        while true
            r1, st = _xoshiro_next(st)
            r2, st = _xoshiro_next(st)
            k = _uniform_index(r1, n)
            x = _uniform01(r2) < W.prob[k, v] ? k : Int(W.alias[k, v])
            x == v && break                      # stop
            ph *= W.phase[x, v]
            v = x
            if v == u                            # a closed walk from u: one term
                Γ += 1
                t = (n / (Γ * len_ρ)) * ph
                X = isodd(Γ) ? X + t : X - t     # (-1)^(|Γ|-1)
                for q in 2:len_ρ
                    pos[ρ[q]] = 0
                end
                len_ρ = 1
            elseif pos[v] != 0                   # erase the loop through v
                Γ += 1
                p = Int(pos[v])
                for q in (p + 1):len_ρ
                    pos[ρ[q]] = 0
                end
                len_ρ = p
            else
                len_ρ += 1
                ρ[len_ρ] = v
                pos[v] = len_ρ
            end
        end
        for q in 1:len_ρ
            pos[ρ[q]] = 0
        end
        S += X
        S2 += abs2(X)
    end
    return S, S2
end

# Mann's bound on the second moment of one sample (Lemma 4): E|X|² ≤ n²(μ² + 1)/(4(μ² - 1)²).
_walk_second_moment(n::Int, μ::Float64) = isinf(μ) ? 0.0 : n^2 * (μ^2 + 1) / (4 * (μ^2 - 1)^2)

# With N samples, Chebyshev's inequality and Lemma 4 give |X̂ - log Z| < t with
# probability at least 1 - δ for t = √(E|X|² / (N δ)). Then |per - Ẑ| ≤ (eᵗ - 1)|per|
# (|1 - eᶻ| ≤ e^|z| - 1, as in the proof of Theorem 5) and |per| ≤ eᵗ |Ẑ|.
_walk_deviation(M2::Float64, N::Int, δ::Float64) = sqrt(M2 / (N * δ))

# Samples for relative error rtol with probability at least 1 - δ: t = rtol/2 above,
# N = ⌈4 E|X|² / (δ rtol²)⌉ = ⌈n² (μ² + 1) / ((μ² - 1)² δ rtol²)⌉. At δ = 1/6 this is
# the N = ⌈6 n² ε⁻² (μ² + 1)/(μ² - 1)²⌉ of Mann's Theorem 5. (e^(ε/2) - 1 ≤ ε for ε ≤ 1.)
function _walk_samples(n::Int, μ::Float64, rtol::Real, δ::Float64)
    N = 4 * _walk_second_moment(n, μ) / (δ * Float64(rtol)^2)
    N > 2.0^62 && throw(ArgumentError(
        "rtol = $rtol needs about $(_sig(N, 2)) walk samples for this matrix (n = $n, " *
        "μ = $(_sig(μ, 3))), more than can be drawn; ask for a larger rtol"))
    return max(2, ceil(Int, N))
end

# _walk_estimate(B, π, N, seed, threads)
#
# `N` walk samples for the matrix `B` (dominant for the permutation `π`), in fixed blocks
# of ESTIMATE_BLOCK samples (stream `b` for block `b`, sums in block order). Returns
# `(logvalue, phase, logstderr, mean, second_moment)`: the estimate of log|per(B)|, its
# sign or phase, the standard error of the mean of X (which is the standard error of the
# log-permanent), and the sample mean and mean |X|².
function _walk_estimate(B::Matrix{T}, π::Vector{Int}, N::Int, seed::UInt64,
                        threads::Bool) where {T}
    n = size(B, 1)
    W = _walk_tables(B, π)
    P = T <: Complex ? ComplexF64 : Float64
    L = ESTIMATE_BLOCK
    nb = cld(N, L)
    S = Vector{P}(undef, nb)
    S2 = Vector{Float64}(undef, nb)
    blocklen(b) = b < nb ? L : N - (nb - 1) * L
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    if ntasks == 1
        for b in 1:nb
            S[b], S2[b] = _walk_block(W, seed, b, blocklen(b))
        end
    else
        tasks = Vector{Task}(undef, ntasks)
        for t in 1:ntasks
            tasks[t] = Threads.@spawn for b in t:ntasks:nb
                S[b], S2[b] = _walk_block(W, seed, b, blocklen(b))
            end
        end
        foreach(wait, tasks)
    end
    s, s2 = S[1], S2[1]
    for b in 2:nb
        s += S[b]
        s2 += S2[b]
    end
    m = s / N
    var = max(s2 / N - abs2(m), 0.0) * N / (N - 1)
    logd = 0.0
    phase = one(P)
    for u in 1:n
        d = B[u, π[u]]
        logd += log(Float64(abs(d)))
        phase *= _phase_of(d)
    end
    if P <: Complex
        phase *= cis(imag(m))
    end
    return logd + real(m), phase, sqrt(var / N), m, s2 / N
end

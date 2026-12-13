# Hafnian and loop hafnian of a symmetric matrix by the power-trace formula of Björklund,
# Gupt and Quesada ("A faster hafnian formula for complex matrices and its benchmarking
# on a supercomputer", ACM JEA 2019, arXiv:1805.12498), eqs. (3.24)–(3.26):
#
#   haf(A)  = Σ_{Z ⊆ [N]} (-1)^(N - |Z|) [λ^N] exp( Σ_k tr(B^k)/(2k) λ^k ),
#   lhaf(A) = Σ_{Z ⊆ [N]} (-1)^(N - |Z|) [λ^N] exp( Σ_k (tr(B^k)/(2k) + v B^(k-1) X vᵀ/2) λ^k ),
#
# with n = 2N, vertices paired as (1, 2), (3, 4), …, A_Z the rows and columns of the pairs
# in Z, X the swap within each pair, B = X A_Z, and v the diagonal of A_Z. The loop term
# counts the open alternating walks of §3.1: a loop at x, then k pair edges alternating
# with k - 1 edges of A, x → X(x) → y₁ → X(y₁) → … → X(y_{k-1}), then a loop there; a
# step X(y) → y' weighs (X A_Z)_{y,y'}, so the walks weigh v B^(k-1) X vᵀ, each counted
# in both directions. Eq. (3.26) as printed in arXiv v3 has v (XB)^(k-1) vᵀ, which
# gives lhaf([2 0; 0 1]) = 2.5 instead of 2. The form used here agrees with brute-force
# enumeration (test suite), The Walrus and Bulmer et al. (arXiv:2108.01622, eq. B3);
# see dev/notes/bgq-loop-hafnian.md.
# The paper computes the traces from a Schur decomposition, which is not exact; here they
# come from matrix powers (O(N m³) for |Z| = m/2), so the cost is O(n⁴ 2^(n/2)).
#
# With h_k = tr(B^k) + k v B^(k-1) X vᵀ, the coefficients e_m of the exponential satisfy
# 2m e_m = Σ_{k=1}^m h_k e_{m-k}. For exact types E_m = m! 2^m e_m obeys the division-free
# E_m = Σ_k h_k E_{m-k} 2^(k-1) (m-1)!/(m-k)!, and the sum over Z is divided by N! 2^N once
# at the end, exactly.

"""
    hafnian(A; threads = true)
    hafnian(::Type{T}, A; threads = true)

The hafnian of the symmetric matrix `A` of even order ``n = 2N``,

```math
\\operatorname{haf}(A) = \\sum_{M} \\prod_{\\{i,j\\} \\in M} a_{ij},
```

summed over the perfect matchings ``M`` of the complete graph on ``n`` vertices: the
number of perfect matchings of the graph with adjacency matrix `A` (and their total
weight for a weighted graph). The diagonal is ignored. ``\\operatorname{haf}(A) = 0``
for odd ``n``, ``1`` for ``n = 0``, and ``\\operatorname{haf}\\begin{pmatrix} 0 & W \\\\
W^{\\mathsf T} & 0 \\end{pmatrix} = \\operatorname{per}(W)``.

It uses the power-trace formula of Björklund, Gupt and Quesada, a sum over the
``2^N`` subsets of a fixed pairing of the vertices, with the traces from matrix powers:
``O(n^4 2^{n/2})`` operations. Exact element types (integers, rationals, Gaussian
integers) are computed exactly in `BigInt` arithmetic and returned in the type
`permanent` would use (an `OverflowError` names a result that does not fit; use
`hafnian(BigInt, A)`); floating-point types in floating point, with the cancellation of
an alternating sum (as for Ryser's formula). The subsets are split into fixed blocks
summed in order, so the result does not depend on the number of threads.

See also [`loop_hafnian`](@ref).

```jldoctest
julia> hafnian(ones(Int, 4, 4))            # 3 perfect matchings of K₄
3

julia> hafnian(ones(Int, 6, 6))            # 5!! = 15
15

julia> W = [1 2; 3 4];

julia> hafnian([zeros(Int, 2, 2) W; transpose(W) zeros(Int, 2, 2)]) == permanent(W)
true
```
"""
hafnian(A::AbstractMatrix; threads::Bool = true) = _hafnian(_haf_input(A, "hafnian"), false, threads)
hafnian(::Type{T}, A::AbstractMatrix; kwargs...) where {T <: Number} =
    hafnian(_convert_entries(T, A); kwargs...)

"""
    loop_hafnian(A; threads = true)
    loop_hafnian(::Type{T}, A; threads = true)

The loop hafnian of the symmetric matrix `A`: the sum over the perfect matchings of the
complete graph **with loops** on ``n`` vertices, a loop at ``i`` weighing ``a_{ii}``,

```math
\\operatorname{lhaf}(A) = \\sum_{M} \\prod_{\\{i,j\\} \\in M} a_{ij}
\\prod_{\\{i\\} \\in M} a_{ii},
```

so with a unit diagonal and a 0/1 adjacency matrix it counts all matchings of the
graph. ``n`` may be odd. The method, exactness, types and threads are as for
[`hafnian`](@ref), with the loop term of the formula of Björklund, Gupt and Quesada.

```jldoctest
julia> loop_hafnian(ones(Int, 4, 4))       # 10 single-pair matchings of 4 vertices
10

julia> P = [0 1 0; 1 0 1; 0 1 0] + [1 0 0; 0 1 0; 0 0 1];   # path on 3 vertices

julia> loop_hafnian(P)                     # matchings: ∅, {12}, {23}
3
```
"""
loop_hafnian(A::AbstractMatrix; threads::Bool = true) =
    _hafnian(_haf_input(A, "loop_hafnian"), true, threads)
loop_hafnian(::Type{T}, A::AbstractMatrix; kwargs...) where {T <: Number} =
    loop_hafnian(_convert_entries(T, A); kwargs...)

_haf_exact(::Type{<:Union{Integer, Rational, Complex{<:Integer}, Complex{<:Rational}}}) = true
_haf_exact(::Type) = false
_haf_float(::Type{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}) = true
_haf_float(::Type) = false

function _haf_input(A::AbstractMatrix, fname::String)
    m, n = size(A)
    m == n || throw(ArgumentError("$fname needs a square matrix; got $m×$n"))
    S = _numeric_type(_concrete_eltype(A))
    (_haf_exact(S) || _haf_float(S)) || throw(ArgumentError(
        "$fname needs integer, rational, floating-point or complex entries; element type " *
        "$S is not supported (the formula divides by N! 2^N at the end)"))
    D = Matrix{S}(undef, n, n)
    for (jj, j) in enumerate(axes(A, 2)), (ii, i) in enumerate(axes(A, 1))
        D[ii, jj] = convert(S, A[i, j])
    end
    for j in 1:n, i in (j + 1):n
        isequal(D[i, j], D[j, i]) || throw(ArgumentError(
            "$fname needs a symmetric matrix; A[$i, $j] = $(D[i, j]) but A[$j, $i] = " *
            "$(D[j, i]). For a bipartite graph with biadjacency W use permanent(W)"))
    end
    return D
end

function _hafnian(D::Matrix{S}, loops::Bool, threads::Bool) where {S}
    R = _result_type(S)
    n = size(D, 1)
    if isodd(n)
        loops || return zero(R)
        E = zeros(S, n + 1, n + 1)               # an isolated vertex with a unit loop
        E[1:n, 1:n] = D
        E[n + 1, n + 1] = one(S)
        D = E
        n += 1
    end
    n == 0 && return one(R)
    N = n ÷ 2
    if _haf_exact(S)
        W = _wide_result(S)
        total = _haf_sum(convert(Matrix{W}, D), N, loops, true, threads)
        v = _exact_div(total, factorial(big(N)) * big(2)^N)
        _fits(R, v) || throw(OverflowError(
            "the $(loops ? "loop hafnian" : "hafnian") $v does not fit in $R; compute it in " *
            "a wider type, e.g. $(loops ? "loop_hafnian" : "hafnian")(BigInt, A)"))
        return convert(R, v)
    end
    C = _compute_type(S)
    return convert(R, _haf_sum(convert(Matrix{C}, D), N, loops, false, threads))
end

function _exact_div(x::Integer, d::Integer)
    q, r = divrem(x, d)
    iszero(r) || error("internal error: hafnian sum not divisible by N! 2^N")
    return q
end
_exact_div(x::Complex, d::Integer) = Complex(_exact_div(real(x), d), _exact_div(imag(x), d))
_exact_div(x::Rational, d::Integer) = x // d
_exact_div(x::Complex{<:Rational}, d::Integer) = x // d

# Σ_Z (-1)^(N-|Z|) term(Z) over the 2^N subsets, in fixed blocks summed in order.
function _haf_sum(A::Matrix{T}, N::Int, loops::Bool, exact::Bool, threads::Bool) where {T}
    nsub = 1 << N
    L = min(nsub, HAFNIAN_BLOCK)
    nb = cld(nsub, L)
    parts = Vector{T}(undef, nb)
    blockrange(b) = ((b - 1) * L):(min(b * L, nsub) - 1)
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    if ntasks == 1
        for b in 1:nb
            parts[b] = _haf_block(A, N, loops, exact, blockrange(b))
        end
    else
        tasks = Vector{Task}(undef, ntasks)
        for t in 1:ntasks
            tasks[t] = Threads.@spawn for b in t:ntasks:nb
                parts[b] = _haf_block(A, N, loops, exact, blockrange(b))
            end
        end
        foreach(wait, tasks)
    end
    s = parts[1]
    for b in 2:nb
        s += parts[b]
    end
    return s
end

function _haf_block(A::Matrix{T}, N::Int, loops::Bool, exact::Bool, zs::UnitRange{Int}) where {T}
    s = zero(T)
    for z in zs
        t = _haf_term(A, N, loops, exact, z)
        s = iseven(N - count_ones(z)) ? s + t : s - t
    end
    return s
end

# C = P Q for square matrices.
function _haf_mul!(C::Matrix{T}, P::Matrix{T}, Q::Matrix{T}) where {T}
    m = size(P, 1)
    @inbounds for j in 1:m, i in 1:m
        acc = zero(T)
        for k in 1:m
            acc += P[i, k] * Q[k, j]
        end
        C[i, j] = acc
    end
    return C
end

# [λ^N] of the exponential for subset z: E_N (exact) or e_N (floating point).
function _haf_term(A::Matrix{T}, N::Int, loops::Bool, exact::Bool, z::Int) where {T}
    idx = Int[]
    for i in 0:(N - 1)
        if (z >> i) & 1 == 1
            push!(idx, 2i + 1, 2i + 2)
        end
    end
    m = length(idx)
    m == 0 && return zero(T)
    partner(r) = isodd(r) ? r + 1 : r - 1
    B = T[A[partner(idx[a]), idx[b]] for a in 1:m, b in 1:m]
    # tr(B^k), k = 1..N, from the powers up to ⌈N/2⌉.
    hmax = cld(N, 2)
    P = Vector{Matrix{T}}(undef, hmax)
    P[1] = B
    for k in 2:hmax
        P[k] = _haf_mul!(similar(B), P[k - 1], B)
    end
    h = Vector{T}(undef, N)
    @inbounds for k in 1:N
        if k <= hmax
            t = zero(T)
            for i in 1:m
                t += P[k][i, i]
            end
        else
            a, b = hmax, k - hmax
            t = zero(T)
            for j in 1:m, i in 1:m
                t += P[a][i, j] * P[b][j, i]
            end
        end
        h[k] = t
    end
    if loops                                         # + k v B^(k-1) X vᵀ
        v = T[A[i, i] for i in idx]
        AZ = B
        u = T[A[partner(i), partner(i)] for i in idx]                  # X vᵀ
        u2 = similar(u)
        @inbounds for k in 1:N
            w = zero(T)
            for i in 1:m
                w += v[i] * u[i]
            end
            h[k] += k * w
            k == N && break
            for i in 1:m
                acc = zero(T)
                for j in 1:m
                    acc += AZ[i, j] * u[j]
                end
                u2[i] = acc
            end
            u, u2 = u2, u
        end
    end
    e = Vector{T}(undef, N + 1)
    e[1] = one(T)
    @inbounds for mm in 1:N
        acc = zero(T)
        if exact                                     # E_m = Σ h_k E_{m-k} 2^(k-1) (m-1)!/(m-k)!
            f = one(T)                               # (m-1)!/(m-k)! · 2^(k-1), k = 1
            for k in 1:mm
                acc += h[k] * e[mm - k + 1] * f
                f *= 2 * (mm - k)
            end
            e[mm + 1] = acc
        else                                         # e_m = Σ h_k e_{m-k} / (2m)
            for k in 1:mm
                acc += h[k] * e[mm - k + 1]
            end
            e[mm + 1] = acc / (2mm)
        end
    end
    return e[N + 1]
end

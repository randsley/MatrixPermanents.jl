# Structure-aware methods. Each is exact over any commutative ring (ring operations
# only, no division), so it runs in the same wrapping machine-integer tiers as Ryser.
#
# • Block decomposition. per(A) factorises over the connected components of the
#   bipartite graph of nonzeros (rows and columns as vertices, a_ij ≠ 0 as edges).
# • `:multiset` — Ryser's formula with repeated columns (or, via Aᵀ, repeated rows).
# • `:frontier` — row-by-row expansion memoised on the set of used "open" columns, whose
#   cost is exponential in the frontier width rather than in n (banded and other
#   sparse matrices of small pathwidth).
#
# A is m×n with 1 ≤ m ≤ n throughout.

# ------------------------------------------------------------- block decomposition

function _uf_find(parent::Vector{Int}, x::Int)
    while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

"""
    _components(A) -> Vector{Tuple{Vector{Int}, Vector{Int}}}

The connected components `(rows, cols)` of the bipartite graph of the nonzeros of `A`,
ordered by their smallest row. Columns without nonzeros are left out. A zero row forms
a component with no columns.
"""
function _components(A::Matrix)
    m, n = size(A)
    parent = collect(1:(m + n))                # rows 1:m, columns m+1:m+n
    @inbounds for j in 1:n, i in 1:m
        iszero(A[i, j]) && continue
        a = _uf_find(parent, i)
        b = _uf_find(parent, m + j)
        a == b || (parent[max(a, b)] = min(a, b))
    end
    id = Dict{Int, Int}()
    comps = Tuple{Vector{Int}, Vector{Int}}[]
    for i in 1:m
        r = _uf_find(parent, i)
        k = get!(id, r) do
            push!(comps, (Int[], Int[]))
            length(comps)
        end
        push!(comps[k][1], i)
    end
    for j in 1:n
        k = get(id, _uf_find(parent, m + j), 0)
        k == 0 || push!(comps[k][2], j)
    end
    return comps
end

# ------------------------------------------------------------ repeated columns
#
# Group the n columns into K classes of identical columns c_1, …, c_K with multiplicities
# μ_1, …, μ_K. In Ryser's formula the summand f(S) = Π_i Σ_{j∈S} a_ij depends on S only
# through s_k = #(S ∩ class k), and there are Π_k binom(μ_k, s_k) subsets with the same
# s. Hence (square case, Σ s_k = |S|)
#
#     per(A) = Σ_{0 ≤ s_k ≤ μ_k} (-1)^{n - Σ s_k} Π_k binom(μ_k, s_k) Π_i Σ_k s_k c_{k,i},
#
# and, for m < n, the same with the rectangular weight (-1)^{m-t} binom(n-t, m-t),
# t = Σ s_k (zero for t > m). This has Π_k (μ_k + 1) terms instead of 2^n. The terms
# are visited in a reflected mixed-radix Gray code, in which each step changes one s_k
# by ±1, so v = Σ_k s_k c_k is updated by ±c_k in O(m) (Knuth, TAOCP 4A, §7.2.1.1,
# Algorithm H). Repeated rows of a square matrix are repeated columns of Aᵀ.

"""
    _column_classes(A) -> (C, μ)

Distinct columns `C` (m×K) of `A` and their multiplicities `μ`, sorted by increasing
multiplicity (stable). Columns are compared with `isequal`.
"""
function _column_classes(A::Matrix{T}) where {T}
    m, n = size(A)
    index = Dict{Vector{T}, Int}()
    first = Int[]
    μ = Int[]
    for j in 1:n
        k = get!(index, A[:, j], length(first) + 1)
        if k > length(first)
            push!(first, j)
            push!(μ, 1)
        else
            μ[k] += 1
        end
    end
    p = sortperm(μ)                            # stable: ties keep column order
    return A[:, first[p]], μ[p]
end

"""
    _class_sizes(A, dim) -> μ

Multiplicities of the distinct columns (`dim = 2`) or rows (`dim = 1`) of `A`, sorted
increasingly: the `μ` of `_column_classes(A)` (or of `Aᵀ`), without copying slices or
transposing. Each slice is hashed (rows in one column-major pass), the hashes are
sorted, and slices with equal hashes are compared with `isequal`. Only nonzero entries
are hashed, with their positions, so a sparse matrix costs little more than one scan.
Used by the cost model, which needs only `μ`.
"""
function _class_sizes(A::Matrix, dim::Int)
    m, n = size(A)
    N = dim == 2 ? n : m
    h = fill(UInt(0x6a09e667f3bcc908), N)
    # Only nonzeros are hashed, with their position (zeros, including -0.0, are skipped;
    # the exact comparison below still tells -0.0 from 0.0).
    if dim == 2
        @inbounds for j in 1:n
            x = h[j]
            for i in 1:m
                a = A[i, j]
                iszero(a) || (x = hash(a, hash(i, x)))
            end
            h[j] = x
        end
    else
        @inbounds for j in 1:n, i in 1:m
            a = A[i, j]
            iszero(a) || (h[i] = hash(a, hash(j, h[i])))
        end
    end
    p = sortperm(h)
    μ = Int[]
    sizehint!(μ, N)
    reps = Int[]
    cnts = Int[]
    k = 1
    @inbounds while k <= N
        r = k
        while r < N && h[p[r + 1]] == h[p[k]]
            r += 1
        end
        if r == k
            push!(μ, 1)
        else                                   # equal hashes: split into exact classes
            empty!(reps); empty!(cnts)
            for t in k:r
                v = p[t]
                q = findfirst(u -> _slices_equal(A, dim, u, v), reps)
                if q === nothing
                    push!(reps, v); push!(cnts, 1)
                else
                    cnts[q] += 1
                end
            end
            append!(μ, cnts)
        end
        k = r + 1
    end
    return sort!(μ)
end

function _slices_equal(A::Matrix, dim::Int, u::Int, v::Int)
    m, n = size(A)
    if dim == 2
        @inbounds for i in 1:m
            isequal(A[i, u], A[i, v]) || return false
        end
    else
        @inbounds for j in 1:n
            isequal(A[u, j], A[v, j]) || return false
        end
    end
    return true
end

# Number of terms Π(μ_k + 1) as a Float64 (only compared against limits).
_multiset_terms(μ::Vector{Int}) = prod(Float64(x + 1) for x in μ; init = 1.0)

# For square A: true if the repeated-row form (columns of Aᵀ) has fewer terms.
function _multiset_transpose(A::Matrix)
    m, n = size(A)
    m == n || return false
    return _multiset_terms(_column_classes(permutedims(A))[2]) < _multiset_terms(_column_classes(A)[2])
end

# Number of terms with Σ s_k ≤ m, i.e. whose product is needed (Float64 counts).
function _multiset_products(μ::Vector{Int}, m::Int)
    cnt = zeros(Float64, m + 1)                # cnt[t+1] = #{s : Σ s = t}, t ≤ m
    cnt[1] = 1.0
    for x in μ
        new = zeros(Float64, m + 1)
        for t in 0:m, s in 0:min(x, m - t)
            new[t + s + 1] += cnt[t + 1]
        end
        cnt = new
    end
    return sum(cnt)
end

# Glynn form, used for floating point. Group the columns as above and let p_k be the
# number of columns of class k with sign δ_j = -1. The column-signed row sums are
# Σ_k (μ_k - 2p_k) c_{k,i}, and Π_j δ_j = (-1)^{Σ p_k}, so (square case, summing over
# all δ rather than fixing δ_n, which doubles the sum)
#
#     per(A) = 2^{-n} Σ_{0 ≤ p_k ≤ μ_k} (-1)^{Σ p_k} Π_k binom(μ_k, p_k) Π_i Σ_k (μ_k - 2p_k) c_{k,i}.
#
# If some column is unrepeated (μ_k = 1), its sign is fixed to +1 instead, which halves
# the sum and the factor becomes 2^{-(n-1)}, exactly as in Glynn's formula. For m < n,
# the rectangular weight (-1)^t (n - 2t)^{n-m}, t = Σ p_k, and the extra factor
# 1/(n-m)! apply (see `_glynn_parts`). This form is used for floating point because the
# Ryser form cancels badly: for per(J_25) its terms reach 10^37 against a result of
# 1.6·10^25, while the Glynn terms stay within a factor 10^3 of 2^n·per(A).

struct MultisetParts{T}
    C::Matrix{T}                    # m×K update columns: digit k adds ±C[:, k]
    v0::Vector{T}                   # row sums at the all-zero digit vector
    μ::Vector{Int}                  # digit k ranges over 0:μ[k]
    binom::Vector{Vector{T}}        # binom[k][s+1] = binomial(μ_k, s)
    w::Vector{T}                    # w[t+1]: weight for t = Σ s_k
    heavy::Vector{Int}              # digits with μ_k > 1 (binomials ≠ 1)
end

function MultisetParts(C::Matrix{T}, v0::Vector{T}, μ::Vector{Int}, w::Vector{T}) where {T}
    binom = [T[_ring_int(T, binomial(big(x), s)) for s in 0:x] for x in μ]
    return MultisetParts{T}(C, v0, μ, binom, w, findall(>(1), μ))
end

function _multiset_ryser_parts(A::Matrix{T}) where {T}
    m, n = size(A)
    C, μ = _column_classes(A)
    w = Vector{T}(undef, n + 1)
    for t in 0:n
        w[t + 1] = t <= m ? _ring_int(T, (-1)^(m - t) * binomial(big(n - t), m - t)) : zero(T)
    end
    return MultisetParts(C, T[zero(T) for _ in 1:m], μ, w)
end

# Returns the parts and whether one unrepeated column had its sign fixed.
function _multiset_glynn_parts(A::Matrix{T}) where {T}
    m, n = size(A)
    C, μ = _column_classes(A)
    fixed = !isempty(μ) && μ[1] == 1                 # μ is sorted: an unrepeated class first
    v0 = T[zero(T) for _ in 1:m]
    @inbounds for k in eachindex(μ), i in 1:m
        v0[i] += _ring_int(T, μ[k]) * C[i, k]
    end
    digits = fixed ? (2:length(μ)) : (1:length(μ))
    D = -(C[:, digits] + C[:, digits])
    w = Vector{T}(undef, n + 1)
    for t in 0:n
        x = _ring_power(T, n - 2t, n - m)
        w[t + 1] = isodd(t) ? -x : x
    end
    return MultisetParts(D, v0, μ[digits], w), fixed
end

# Σ over the inner digits 1:L of the mixed-radix series, with the outer digits fixed:
# `v0` = P.v0 + Σ_{outer} s_k C[:, k], `t0` = Σ_{outer} s_k, `coef0` = Π_{outer} binomial(μ_k, s_k).
function _multiset_block_sum(P::MultisetParts{T}, v0::Vector{T}, t0::Int, coef0::T,
                             L::Int) where {T}
    C, μ, binom, w = P.C, P.μ, P.binom, P.w
    hv = [k for k in P.heavy if k <= L]
    v = copy(v0)
    s = zeros(Int, L)
    o = ones(Int, L)
    f = collect(0:L)                           # focus pointers f_0 … f_L (Algorithm H)
    t = t0
    acc = zero(T)
    @inbounds begin
        if !iszero(w[t + 1])
            acc += w[t + 1] * coef0 * _product(v)
        end
        while true
            j = f[1]
            f[1] = 0
            j == L && break
            k = j + 1
            up = o[k] > 0
            s[k] += o[k]
            t += up ? 1 : -1
            wt = w[t + 1]
            if iszero(wt)
                up ? _update!(+, v, C, k) : _update!(-, v, C, k)
            else
                p = up ? _update_product!(+, v, C, k) : _update_product!(-, v, C, k)
                c = coef0
                for h in hv
                    c *= binom[h][s[h] + 1]
                end
                acc += wt * c * p
            end
            if s[k] == 0 || s[k] == μ[k]
                o[k] = -o[k]
                f[k] = f[k + 1]
                f[k + 1] = k
            end
        end
    end
    return acc
end

"""
    _multiset_sum(P, threads) -> S

The full multiset series. The highest-multiplicity digits are enumerated outside as
independent blocks (each at least 2^MIN_BLOCK_BITS terms, at most 2^MAX_BLOCKS_LOG2
blocks; the layout depends only on the multiplicities). Block sums are added in block
order, so the result is identical for every thread count.
"""
function _multiset_sum(P::MultisetParts{T}, threads::Bool) where {T}
    L, nb = _multiset_layout(P.μ)
    partial = Vector{T}(undef, nb)
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    if ntasks == 1
        for b in 1:nb
            partial[b] = _multiset_outer_block(P, b - 1, L)
        end
    else
        tasks = Vector{Task}(undef, ntasks)
        for t in 1:ntasks
            tasks[t] = Threads.@spawn for b in t:ntasks:nb
                partial[b] = _multiset_outer_block(P, b - 1, L)
            end
        end
        foreach(wait, tasks)
    end
    s = partial[1]
    for b in 2:nb
        s += partial[b]
    end
    return s
end

# Digits 1:L are summed inside a block and L+1:K enumerate the nb blocks.
function _multiset_layout(μ::Vector{Int})
    L = length(μ)
    inner = _multiset_terms(μ)
    nb = 1
    if inner >= exp2(MIN_BLOCK_BITS + 1)
        while L > 0 && inner / (μ[L] + 1) >= exp2(MIN_BLOCK_BITS) &&
              nb * (μ[L] + 1) <= (1 << MAX_BLOCKS_LOG2)
            inner /= μ[L] + 1
            nb *= μ[L] + 1
            L -= 1
        end
    end
    return L, nb
end

# Block b (0-based): decode the outer digits L+1:K from b in mixed radix, then sum
# over the inner digits.
function _multiset_outer_block(P::MultisetParts{T}, b::Int, L::Int) where {T}
    μ = P.μ
    m = size(P.C, 1)
    v0 = copy(P.v0)
    t0 = 0
    coef = one(T)
    r = b
    @inbounds for k in (L + 1):length(μ)
        sk = r % (μ[k] + 1)
        r ÷= μ[k] + 1
        if sk > 0
            skT = _ring_int(T, sk)
            for i in 1:m
                v0[i] += skT * P.C[i, k]
            end
            coef *= P.binom[k][sk + 1]
            t0 += sk
        end
    end
    return _multiset_block_sum(P, v0, t0, coef, L)
end

function _check_multiset_terms(μ::Vector{Int})
    if _multiset_terms(μ) > exp2(MAX_GRAY_BITS)
        throw(ArgumentError("method = :multiset needs Π(μ_k+1) ≤ 2^$(MAX_GRAY_BITS) terms " *
                            "for the column multiplicities μ_k of this matrix"))
    end
    return nothing
end

# Division-free Ryser form: exact types and generic rings.
function _run_multiset(A::Matrix{T}, threads::Bool) where {T}
    B = _multiset_transpose(A) ? permutedims(A) : A
    P = _multiset_ryser_parts(B)
    _check_multiset_terms(P.μ)
    return _multiset_sum(P, threads)
end

# Glynn form: floating point (types with exact halving).
function _run_multiset_glynn(A::Matrix{T}, threads::Bool) where {T}
    B = _multiset_transpose(A) ? permutedims(A) : A
    m, n = size(B)
    P, fixed = _multiset_glynn_parts(B)
    _check_multiset_terms(P.μ)
    S = _pow2_scale(_multiset_sum(P, threads), fixed ? n - 1 : n)
    return m == n ? S : S / _factorial_in(T, n - m)
end

# ------------------------------------------- repeated columns, dynamic programme
#
# A cancellation-free alternative to the multiset series. With the columns grouped into
# K classes c_1, …, c_K of multiplicities μ_k, an injective map from rows to columns is
# determined by the class κ(i) of each row's column and, given κ, by the choice of
# distinct columns within each class: Π_k μ_k!/(μ_k - t_k)! choices when t_k rows go to
# class k. Processing the rows in order and counting the used columns per class,
#
#     f_0(0) = 1,   f_r(t) = Σ_{k : t_k ≥ 1} (μ_k - t_k + 1) c_{k,r} f_{r-1}(t - e_k),
#
# for 0 ≤ t_k ≤ min(μ_k, m) with Σ t_k = r, and per(A) = Σ_{Σ t = m} f_m(t). (For m = n
# the only final state is t = μ.) The factor μ_k - t_k + 1 counts the columns of class k
# still free for row r. Every term is a product of entries and positive integers, so for
# a nonnegative matrix the recursion adds only nonnegative numbers: there is no
# cancellation, and in floating point each f is computed with a relative error of order
# (m + K)·eps, whatever the size of the permanent relative to its terms. The alternating
# Ryser and Glynn sums (dense or multiset) instead lose about log10(Σ|terms| / |per|)
# digits, which for nonnegative matrices with many repeated columns can exceed all 16.
#
# The states are stored in one array, indexed in mixed radix with digit k in 0:min(μ_k, m).
# Since t - e_k has a smaller index than t, a single pass in index order meets every
# predecessor first, and the layer r = Σ t of each state selects the row it uses.
# The cost is about K operations per state and the memory one value per state,
# Π_k (min(μ_k, m) + 1) in all; it runs on one thread. Repeated rows of a square matrix
# are handled through Aᵀ, as for `:multiset`.
#
# Counting by class is the classical observation that a matrix with a fixed number of
# distinct columns has a permanent computable in polynomial time (Barvinok 1996); for
# order statistics, Glueck et al. (2008) sum the same nonnegative terms explicitly.

# Number of states, as a Float64 (only compared against limits).
_multiset_dp_states(μ::Vector{Int}, m::Int) = prod(Float64(min(x, m) + 1) for x in μ; init = 1.0)

# Orientation used by `:multiset_dp`: Aᵀ for a square matrix if it has fewer states.
function _multiset_dp_orient(A::Matrix)
    m, n = size(A)
    _, μ = _column_classes(A)
    m == n || return A, μ
    At = permutedims(A)
    _, μt = _column_classes(At)
    return _multiset_dp_states(μt, m) < _multiset_dp_states(μ, m) ? (At, μt) : (A, μ)
end

function _check_multiset_dp_states(S::Float64)
    if S > MULTISET_DP_MAX_STATES
        throw(ArgumentError("method = :multiset_dp keeps one value per state, " *
                            "Π_k (min(μ_k, m) + 1) = $(S) states for this matrix, more than " *
                            "the limit of $(MULTISET_DP_MAX_STATES); use :multiset or :glynn"))
    end
    return nothing
end

# Cost for `:auto` (floating point): Inf without repeated columns or rows (dense
# methods are used then) or beyond MULTISET_DP_AUTO_STATES states.
function _multiset_dp_cost(A::Matrix)
    m, n = size(A)
    μ = _class_sizes(A, 2)
    if m == n
        μt = _class_sizes(A, 1)
        _multiset_dp_states(μt, m) < _multiset_dp_states(μ, m) && (μ = μt)
    end
    (isempty(μ) || maximum(μ) == 1) && return Inf
    S = _multiset_dp_states(μ, m)
    S > MULTISET_DP_AUTO_STATES && return Inf
    return GRAY_SETUP_COST + S * (length(μ) + 1) * MULTISET_DP_COST
end

function _run_multiset_dp(A::Matrix{T}) where {T}
    B, _ = _multiset_dp_orient(A)
    return _multiset_dp(B)
end

function _multiset_dp(A::Matrix{T}) where {T}
    m, n = size(A)
    C, μ = _column_classes(A)
    K = length(μ)
    _check_multiset_dp_states(_multiset_dp_states(μ, m))
    radix = [min(x, m) + 1 for x in μ]
    stride = Vector{Int}(undef, K)
    N = 1
    for k in 1:K
        stride[k] = N
        N *= radix[k]
    end
    # free[k][t] = μ_k - t + 1: columns of class k still free when the t-th is taken.
    free = [T[_ring_int(T, x - t + 1) for t in 1:(radix[k] - 1)] for (k, x) in enumerate(μ)]
    f = Vector{T}(undef, N)
    f[1] = one(T)
    t = zeros(Int, K)
    layer = 0
    total = zero(T)
    @inbounds for idx in 2:N
        k = 1                                  # odometer step to the next mixed-radix index
        while t[k] == radix[k] - 1
            layer -= t[k]
            t[k] = 0
            k += 1
        end
        t[k] += 1
        layer += 1
        layer > m && continue                  # never read: its successors are deeper still
        acc = zero(T)
        for j in 1:K
            tj = t[j]
            tj == 0 && continue
            acc += free[j][tj] * C[layer, j] * f[idx - stride[j]]
        end
        f[idx] = acc
        layer == m && (total += acc)
    end
    return m == 0 ? one(T) : total
end

# --------------------------------------------- multiset series on an accelerator
#
# The Ryser form of the multiset series is division-free, so it runs in the residue
# lanes of `modular.jl` exactly like the dense series. `_mod_multiset_setup` reduces
# the column classes, binomial weights and Ryser weights into Montgomery residues; the
# KernelAbstractions extension sums the series (`_mod_multiset_sum_backend`), and
# `_mod_finish` recombines the lanes (no normalisation: the weights carry the signs).

"""
    ModMultiset

Montgomery residues of the multiset-Ryser series for `NL` lanes: class columns
`C[k, i, d]`, binomials `binom[k, boff[d] + s + 1]` = binomial(μ_d, s), weights
`w[k, t + 1]` (with `skip[t + 1] = 0x01` where the integer weight is zero), the
multiplicities `μ` (increasing) and the lanes.
"""
struct ModMultiset
    C::Array{UInt32, 3}
    v0::Matrix{UInt32}
    binom::Matrix{UInt32}
    boff::Vector{Int32}
    w::Matrix{UInt32}
    skip::Vector{UInt8}
    μ::Vector{Int32}
    L::ModLanes
end

function _mod_multiset_setup(A::Matrix{T}, K::Int) where {T}
    gaussian = T <: Complex
    Ab = gaussian ? Matrix{Complex{BigInt}}(A) : Matrix{BigInt}(A)
    B = _multiset_transpose(Ab) ? permutedims(Ab) : Ab
    P = _multiset_ryser_parts(B)
    _check_multiset_terms(P.μ)
    L = _mod_lanes(K, gaussian)
    NL = length(L)
    m, nd = size(P.C)
    boff = Int32[0; cumsum(P.μ .+ 1)[1:(end - 1)]]
    nbin = sum(P.μ .+ 1)
    Cm = Array{UInt32, 3}(undef, NL, m, nd)
    binm = Matrix{UInt32}(undef, NL, nbin)
    wm = Matrix{UInt32}(undef, NL, length(P.w))
    for k in 1:NL
        p = L.p[k]
        for d in 1:nd, i in 1:m
            Cm[k, i, d] = _to_mont(_residue(P.C[i, d], L, k), p)
        end
        for d in 1:nd, sd in 0:P.μ[d]
            binm[k, boff[d] + sd + 1] = _to_mont(_residue(P.binom[d][sd + 1], L, k), p)
        end
        for t in eachindex(P.w)
            wm[k, t] = _to_mont(_residue(P.w[t], L, k), p)
        end
    end
    return ModMultiset(Cm, zeros(UInt32, NL, m), binm, boff, wm, UInt8.(iszero.(P.w)),
                       Int32.(P.μ), L)
end

# ------------------------------------------------- multiset series, CPU lanes
#
# The CPU counterpart of the extension's `_multiset_mod_kernel!`, organised like
# `_mod_block_sum`: the Algorithm H control (digits, directions, focus pointers) is
# scalar and shared by all lanes, and every arithmetic loop runs over the lanes, which
# are contiguous in memory and vectorise.

# coef[k] ← coef[k]·X[k, j] lane-wise.
@inline function _mod_scale!(coef::Vector{UInt32}, X::Matrix{UInt32}, j::Int, L::ModLanes)
    P = L.p; Q = L.q
    @inbounds @simd for k in eachindex(coef)
        coef[k] = _mulm(coef[k], X[k, j], P[k], Q[k])
    end
    return coef
end

# Binomial ratios in Montgomery form, laid out like `S.binom`: column boff[d] + s + 1
# of `up` holds binomial(μ_d, s+1)/binomial(μ_d, s) = (μ_d - s)/(s + 1) and of `down`
# binomial(μ_d, s-1)/binomial(μ_d, s) = s/(μ_d - s + 1), both modulo p (s + 1 ≤ μ_d < p,
# so the inverses exist). A step of digit d then updates the running binomial product
# with one multiplication, instead of re-multiplying every inner binomial per term.
function _mod_binomial_ratios(S::ModMultiset)
    NL, nbin = size(S.binom)
    up = ones(UInt32, NL, nbin)
    down = ones(UInt32, NL, nbin)
    for k in 1:NL
        p = S.L.p[k]
        pi = Int64(p)
        for d in eachindex(S.μ)
            μd = Int64(S.μ[d])
            for sd in 0:μd
                col = Int(S.boff[d]) + sd + 1
                sd < μd && (up[k, col] = _to_mont(_mulmod64(μd - sd, invmod(sd + 1, pi), pi), p))
                sd > 0 && (down[k, col] = _to_mont(_mulmod64(sd, invmod(μd - sd + 1, pi), pi), p))
            end
        end
    end
    return up, down
end

"""
    _mod_multiset_block_sum(S::ModMultiset, up, down, b, LD) -> Vector{UInt32}

Lane-wise residues (Montgomery form) of one block of the multiset-Ryser series: the
outer digits `LD+1:end` take the values encoded by the block number `b` (mixed radix),
and the inner digits `1:LD` run through the reflected mixed-radix Gray code (Knuth,
Algorithm H). The binomial product is carried along and updated by the ratio tables
`up`/`down` (see `_mod_binomial_ratios`), so a term costs three multiplications per
lane besides the row product.
"""
function _mod_multiset_block_sum(S::ModMultiset, up::Matrix{UInt32}, down::Matrix{UInt32},
                                 b::Int, LD::Int)
    NL = size(S.v0, 1)
    L = S.L; P = L.p; Q = L.q
    C, BN, W, skip, boff = S.C, S.binom, S.w, S.skip, S.boff
    μ = S.μ
    v = copy(S.v0)
    coef = UInt32[_to_mont(1, P[k]) for k in 1:NL]
    t = 0
    r = b
    @inbounds for d in (LD + 1):length(μ)
        base = Int(μ[d]) + 1
        sd = r % base
        r ÷= base
        for _ in 1:sd
            _mod_update!(_addm, v, C, d, L)
        end
        _mod_scale!(coef, BN, Int(boff[d]) + sd + 1, L)
        t += sd
    end
    pa = Vector{UInt32}(undef, NL)
    pb = Vector{UInt32}(undef, NL)
    acc = zeros(UInt32, NL)
    s = zeros(Int, LD)
    o = ones(Int, LD)
    f = collect(0:LD)                          # focus pointers f_0 … f_LD (Algorithm H)
    @inbounds begin
        if skip[t + 1] == 0x00                 # first term: all inner binomials are 1
            _mod_product!(v, pa, L)
            @simd for k in 1:NL
                acc[k] = _addm(acc[k], _mulm(_mulm(W[k, t + 1], coef[k], P[k], Q[k]), pa[k],
                                             P[k], Q[k]), P[k])
            end
        end
        while true
            j = f[1]
            f[1] = 0
            j == LD && break
            d = j + 1
            isup = o[d] > 0
            μ[d] > 1 && _mod_scale!(coef, isup ? up : down, Int(boff[d]) + s[d] + 1, L)
            s[d] += o[d]
            t += isup ? 1 : -1
            if skip[t + 1] != 0x00
                isup ? _mod_update!(_addm, v, C, d, L) : _mod_update!(_subm, v, C, d, L)
            else
                isup ? _mod_update_product!(_addm, v, C, d, pa, pb, L) :
                       _mod_update_product!(_subm, v, C, d, pa, pb, L)
                @simd for k in 1:NL
                    acc[k] = _addm(acc[k], _mulm(_mulm(W[k, t + 1], coef[k], P[k], Q[k]), pa[k],
                                                 P[k], Q[k]), P[k])
                end
            end
            if s[d] == 0 || s[d] == μ[d]
                o[d] = -o[d]
                f[d] = f[d + 1]
                f[d + 1] = d
            end
        end
    end
    return acc
end

"""
    _mod_multiset_sum(S::ModMultiset, threads) -> Vector{UInt32}

Lane sums of the multiset-Ryser series on the CPU: the block layout of
[`_multiset_sum`](@ref) (it depends only on the multiplicities), blocks distributed over
the threads, and a lane-wise reduction in block order.
"""
function _mod_multiset_sum(S::ModMultiset, threads::Bool)
    LD, nb = _multiset_layout(Int.(S.μ))
    up, down = _mod_binomial_ratios(S)
    partial = Vector{Vector{UInt32}}(undef, nb)
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    if ntasks == 1
        for b in 1:nb
            partial[b] = _mod_multiset_block_sum(S, up, down, b - 1, LD)
        end
    else
        tasks = Vector{Task}(undef, ntasks)
        for t in 1:ntasks
            tasks[t] = Threads.@spawn for b in t:ntasks:nb
                partial[b] = _mod_multiset_block_sum(S, up, down, b - 1, LD)
            end
        end
        foreach(wait, tasks)
    end
    acc = partial[1]
    for b in 2:nb, k in eachindex(acc)
        acc[k] = _addm(acc[k], partial[b][k], S.L.p[k])
    end
    return acc
end

# Exact permanent by the multiset series modulo the first K primes, then CRT.
function _run_modular_multiset(A::Matrix{T}, K::Int, threads::Bool) where {T}
    S = _mod_multiset_setup(A, K)
    return _mod_finish(_mod_multiset_sum(S, threads), :multiset, size(A)..., S.L, T)
end

"""
    _mod_multiset_sum_backend(backend, S::ModMultiset) -> Vector{UInt32}

Lane sums of the multiset series on `backend`. Implemented by the KernelAbstractions
extension; this fallback explains how to load it.
"""
function _mod_multiset_sum_backend(backend, S)
    return _mod_sum_backend(backend, nothing, nothing, nothing, nothing, 0)   # same error
end

function _run_backend_multiset(backend, A::Matrix{T}, lB::Float64) where {T}
    K = _mod_prime_count(lB, 1)
    K === nothing && throw(ArgumentError("the permanent bound 2^$(round(Int, lB)) exceeds the " *
                                         "prime table of the accelerator kernel; use the CPU"))
    S = _mod_multiset_setup(A, K)
    return _mod_finish(_mod_multiset_sum_backend(backend, S), :multiset, size(A)..., S.L, T)
end

# Cost in Gray-loop units (see `_base_cost`), for the better orientation.
function _multiset_cost(A::Matrix, glynn::Bool)
    m, n = size(A)
    μ = _class_sizes(A, 2)
    if m == n                                  # repeated rows: columns of Aᵀ (same size)
        μt = _class_sizes(A, 1)
        _multiset_terms(μt) < _multiset_terms(μ) && (μ = μt)
    end
    terms = _multiset_terms(μ)
    glynn && !isempty(μ) && μ[1] == 1 && (terms /= 2)
    terms > exp2(MAX_GRAY_BITS) && return Inf
    products = (m == n || glynn) ? terms : _multiset_products(μ, m)
    heavy = count(>(1), μ)
    return GRAY_SETUP_COST + terms * (GRAY_STEP_COST + m) + products * (m + MULTISET_DIGIT_COST * heavy)
end

# ------------------------------------------------------------------- frontier DP
#
# Expand the permanent row by row: after processing the first t rows (in a chosen
# order), the partial sums are indexed by the set U of columns already used,
#
#     F_t(U) = Σ_{σ : [t] ↪ U bijective} Π_{r ≤ t} a_{r,σ(r)}.
#
# A column is *open* at step t once some processed row has a nonzero in it and while
# some later row still does. Columns whose last nonzero row has been processed are
# *closed*. Their membership in U no longer matters for the future, so they are dropped
# from the state: for square A a closed column must be used (states where it is not can
# never be completed and are discarded); for m < n both cases are merged. The state is
# therefore the set of used open columns, a bit mask over at most 64 slots, and there are
# at most binomial(f, u) states for f open columns of which u are used. For a matrix of
# bandwidth w (a_ij = 0 for |i - j| > w), f ≤ 2w + 1, so the cost is O(n · 4^w · w)
# instead of O(n · 2^n). This is the transfer-matrix idea used by Lundow & Markström
# (2022) for banded matrices, applied to any sparsity pattern.

"""
    FrontierPlan(transpose, order, cost)

A row order for the frontier DP: whether to work on `Aᵀ`, the order in which rows are
expanded, and the estimated number of state transitions (`Inf` if more than 64 columns
would be open at once).
"""
struct FrontierPlan
    transpose::Bool
    order::Vector{Int}
    cost::Float64                 # estimated state transitions (Inf if infeasible)
end

# The nonzero pattern as sorted index lists: `rows[i]` holds the columns of row i and
# `cols[j]` the rows of column j. One column-major pass over A; the planners below work
# on these lists (O(nnz) each), and the pattern of Aᵀ is `(cols, rows)`.
function _nz_lists(A::Matrix)
    m, n = size(A)
    rows = [Int[] for _ in 1:m]
    cols = [Int[] for _ in 1:n]
    @inbounds for j in 1:n, i in 1:m
        iszero(A[i, j]) && continue
        push!(rows[i], j)
        push!(cols[j], i)
    end
    return rows, cols
end

# Rows ordered by (first nonzero column, last nonzero column), stable; (0, 0) for a
# zero row.
_band_order(rows::Vector{Vector{Int}}) =
    sortperm([isempty(r) ? (0, 0) : (r[1], r[end]) for r in rows])

# Rows in Cuthill–McKee order of the bipartite graph of A (rows 1:m and columns m+1:m+n
# as vertices, nonzeros as edges): breadth-first search visiting neighbours by increasing
# degree, from a pseudo-peripheral start vertex in each connected component. Unlike
# `_band_order` it does not depend on the column order, so it recovers a band hidden by
# row and column permutations. Returns the row order (the reverse order is the RCM
# candidate).
_cuthill_mckee_order(A::Matrix) = _cuthill_mckee_order(_nz_lists(A)...)

function _cuthill_mckee_order(rows::Vector{Vector{Int}}, cols::Vector{Vector{Int}})
    m = length(rows)
    n = length(cols)
    N = m + n
    adj = Vector{Vector{Int}}(undef, N)
    for i in 1:m
        adj[i] = rows[i] .+ m
    end
    for j in 1:n
        adj[m + j] = copy(cols[j])
    end
    deg = length.(adj)
    for v in 1:N
        sort!(adj[v]; by = u -> (deg[u], u))
    end
    level = zeros(Int, N)
    visited = falses(N)
    queue = Int[]
    # Breadth-first levels from s inside its component; returns (last level, its vertices).
    function bfs_levels(s)
        fill!(level, 0)
        level[s] = 1
        q = [s]
        h = 1
        while h <= length(q)
            v = q[h]
            h += 1
            for u in adj[v]
                level[u] == 0 || continue
                level[u] = level[v] + 1
                push!(q, u)
            end
        end
        last = level[q[end]]
        return last, filter(v -> level[v] == last, q)
    end
    order = Int[]
    for s0 in sortperm(deg)                    # start each component at a low degree
        visited[s0] && continue
        # Pseudo-peripheral start (George & Liu): move to a minimum-degree vertex of the
        # last level while the eccentricity grows.
        s = s0
        ecc, far = bfs_levels(s)
        for _ in 1:8
            t = far[argmin(deg[far])]
            e, f = bfs_levels(t)
            e > ecc || break
            s, ecc, far = t, e, f
        end
        empty!(queue)
        push!(queue, s)
        visited[s] = true
        h = 1
        while h <= length(queue)
            v = queue[h]
            h += 1
            v <= m && push!(order, v)
            for u in adj[v]
                visited[u] && continue
                visited[u] = true
                push!(queue, u)
            end
        end
    end
    return order
end

# Simulate the frontier for a row order: the estimated number of state transitions
# Σ_t (states before row t)·nnz(row t), or Inf if more than 64 columns are ever open.
# `rows` is the pattern from `_nz_lists`, `n` the number of columns.
function _frontier_estimate(rows::Vector{Vector{Int}}, n::Int, order::Vector{Int})
    m = length(rows)
    firstpos = zeros(Int, n)
    lastpos = zeros(Int, n)
    nnz = zeros(Int, m)
    for (t, i) in enumerate(order)
        r = rows[i]
        nnz[t] = length(r)
        for j in r
            firstpos[j] == 0 && (firstpos[j] = t)
            lastpos[j] = t
        end
    end
    opens = zeros(Int, m + 1)                  # columns opened at step t
    closes = zeros(Int, m + 1)
    for j in 1:n
        firstpos[j] == 0 && continue
        opens[firstpos[j]] += 1
        closes[lastpos[j]] += 1
    end
    square = m == n
    f = 0
    closed = 0
    states = 1.0
    cost = 0.0
    for t in 1:m
        f += opens[t]
        f > 64 && return Inf
        cost += states * nnz[t]
        # states after row t: open columns f - closes[t]; used among them
        f -= closes[t]
        closed += closes[t]
        used = t - closed                      # square: every closed column is used
        if square
            states = used < 0 ? 0.0 : _binomial_float(f, min(used, f))
        else
            states = 0.0
            for u in 0:min(f, t)
                states += _binomial_float(f, u)
            end
        end
        states == 0.0 && break
    end
    return cost
end

function _frontier_plan(A::Matrix)
    m, n = size(A)
    rows, cols = _nz_lists(A)
    best = FrontierPlan(false, collect(1:m), Inf)
    for tr in (m == n ? (false, true) : (false,))
        R, C = tr ? (cols, rows) : (rows, cols)  # the pattern of Aᵀ: rows ↔ columns
        cm = _cuthill_mckee_order(R, C)
        for order in (collect(1:m), _band_order(R), cm, reverse(cm))
            c = _frontier_estimate(R, length(C), order)
            c < best.cost && (best = FrontierPlan(tr, order, c))
        end
    end
    return best
end

# Cost for `:auto`, and the plan. Matrices with more than half their entries nonzero are
# not planned: their frontier is about n/2 or more, so the DP cannot beat the dense
# methods there.
function _frontier_cost(A::Matrix)
    count(!iszero, A) > length(A) ÷ 2 && return Inf, nothing
    plan = _frontier_plan(A)
    isfinite(plan.cost) || return Inf, nothing
    return FRONTIER_SETUP_COST * length(A) + FRONTIER_COST * plan.cost, plan
end

function _run_frontier(A::Matrix{T}, threads::Bool,
                       given::Union{Nothing, FrontierPlan} = nothing) where {T}
    plan = given === nothing ? _frontier_plan(A) : given
    isfinite(plan.cost) || throw(_frontier_refusal())
    return _frontier_dp(plan.transpose ? permutedims(A) : A, plan.order, threads)
end

_frontier_refusal() =
    ArgumentError("method = :frontier supports at most 64 simultaneously open columns; " *
                  "this matrix needs more in every row order tried")

# One frontier layer: the states (keys[s], vals[s]) in their canonical order, the
# current row's nonzeros as (slot bit, entry), and the closing mask R.
struct FrontierRow{T}
    bits::Vector{UInt64}
    vals::Vector{T}
    R::UInt64
    square::Bool
end

# Successor of `mask` through entry e of the row, or `nothing` (column used, or a
# closing column left unused in the square case).
@inline function _frontier_next(mask::UInt64, bit::UInt64, R::UInt64, square::Bool)
    iszero(mask & bit) || return nothing
    nm = mask | bit
    square && (nm & R) != R && return nothing
    return nm & ~R
end

# Group of a successor state (Fibonacci hashing of the mask), 0-based.
@inline _frontier_bucket(nm::UInt64) = Int((nm * 0x9e3779b97f4a7c15) >> (64 - FRONTIER_BUCKETS_LOG2))

# Small layer: one hash table, states visited in order.
function _frontier_layer_serial(keys::Vector{UInt64}, vals::Vector{T}, row::FrontierRow{T}) where {T}
    nxt = Dict{UInt64, T}()
    sizehint!(nxt, length(keys))
    @inbounds for s in eachindex(keys)
        mask = keys[s]
        val = vals[s]
        for e in eachindex(row.bits)
            nm = _frontier_next(mask, row.bits[e], row.R, row.square)
            nm === nothing && continue
            nxt[nm] = get(nxt, nm, zero(T)) + val * row.vals[e]
        end
    end
    return collect(Base.keys(nxt)), collect(Base.values(nxt))
end

# Reusable buffers of the parallel layers: one set of contribution buffers per wave
# slot (raw and group-sorted keys and values, group offsets) and the group tables.
struct FrontierWork{T}
    ck::Vector{Vector{UInt64}}
    cv::Vector{Vector{T}}
    sk::Vector{Vector{UInt64}}
    sv::Vector{Vector{T}}
    off::Vector{Vector{Int}}
    tables::Vector{Dict{UInt64, T}}
end

function FrontierWork{T}(slots::Int) where {T}
    NB = 1 << FRONTIER_BUCKETS_LOG2
    return FrontierWork{T}([UInt64[] for _ in 1:slots], [T[] for _ in 1:slots],
                           [UInt64[] for _ in 1:slots], [T[] for _ in 1:slots],
                           [zeros(Int, NB + 1) for _ in 1:slots],
                           [Dict{UInt64, T}() for _ in 1:NB])
end

# States lo:hi of a large layer, expanded into slot x: the contributions, stably sorted
# by group (group g occupies off[g+1]:off[g+2]-1 of sk/sv).
function _frontier_chunk!(W::FrontierWork{T}, x::Int, keys::Vector{UInt64}, vals::Vector{T},
                          row::FrontierRow{T}, lo::Int, hi::Int) where {T}
    NB = 1 << FRONTIER_BUCKETS_LOG2
    ck = W.ck[x]; cv = W.cv[x]; off = W.off[x]
    cap = (hi - lo + 1) * length(row.bits)
    length(ck) < cap && (resize!(ck, cap); resize!(cv, cap))
    fill!(off, 0)
    nc = 0
    @inbounds for s in lo:hi
        mask = keys[s]
        val = vals[s]
        for e in eachindex(row.bits)
            nm = _frontier_next(mask, row.bits[e], row.R, row.square)
            nm === nothing && continue
            nc += 1
            ck[nc] = nm
            cv[nc] = val * row.vals[e]
            off[_frontier_bucket(nm) + 2] += 1
        end
    end
    off[1] = 1
    @inbounds for g in 2:(NB + 1)
        off[g] += off[g - 1]
    end
    sk = W.sk[x]; sv = W.sv[x]
    length(sk) < nc && (resize!(sk, nc); resize!(sv, nc))
    pos = off                                   # advance the starts, then restore them
    @inbounds for y in 1:nc
        g = _frontier_bucket(ck[y]) + 1
        sk[pos[g]] = ck[y]
        sv[pos[g]] = cv[y]
        pos[g] += 1
    end
    @inbounds for g in (NB + 1):-1:2
        off[g] = off[g - 1]
    end
    off[1] = 1
    return nothing
end

"""
    _frontier_layer_parallel(keys, vals, row, W, ntasks) -> (keys, vals)

One large frontier layer on `ntasks` tasks. Chunks of consecutive source states are
expanded in parallel, in waves of one chunk per buffer slot of `W` to bound memory.
Each chunk's contributions are sorted stably into 2^FRONTIER_BUCKETS_LOG2 groups by a
hash of the successor state. Then each group's table absorbs its contributions chunk
by chunk. Every successor state therefore receives its terms in exactly the order of
a serial pass over the states, and the next layer lists the groups' tables in group
order. The result is independent of the thread count, bitwise, also for floats.
"""
function _frontier_layer_parallel(keys::Vector{UInt64}, vals::Vector{T}, row::FrontierRow{T},
                                  W::FrontierWork{T}, ntasks::Int) where {T}
    NB = 1 << FRONTIER_BUCKETS_LOG2
    S = length(keys)
    wave = length(W.ck)
    chunk = clamp(cld(S, wave), FRONTIER_CHUNK_MIN, FRONTIER_CHUNK_MAX)
    nchunk = cld(S, chunk)
    for tab in W.tables
        empty!(tab)
    end
    c0 = 1
    while c0 <= nchunk
        nw = min(wave, nchunk - c0 + 1)
        cbase = c0 - 1                          # loop-local, so the closure does not box c0
        _frontier_foreach(nw, ntasks) do x
            c = cbase + x
            _frontier_chunk!(W, x, keys, vals, row, (c - 1) * chunk + 1, min(S, c * chunk))
        end
        _frontier_foreach(NB, ntasks) do g
            tab = W.tables[g]
            for x in 1:nw
                sk = W.sk[x]; sv = W.sv[x]; off = W.off[x]
                @inbounds for y in off[g]:(off[g + 1] - 1)
                    nm = sk[y]
                    tab[nm] = get(tab, nm, zero(T)) + sv[y]
                end
            end
        end
        c0 += nw
    end
    start = Vector{Int}(undef, NB + 1)          # group g fills start[g]:start[g+1]-1
    start[1] = 1
    for g in 1:NB
        start[g + 1] = start[g] + length(W.tables[g])
    end
    nk = Vector{UInt64}(undef, start[NB + 1] - 1)
    nv = Vector{T}(undef, start[NB + 1] - 1)
    _frontier_foreach(NB, ntasks) do g
        y = start[g] - 1
        @inbounds for (k, v) in W.tables[g]
            y += 1
            nk[y] = k
            nv[y] = v
        end
    end
    return nk, nv
end

# Run f(1), …, f(N) on up to ntasks tasks (any assignment: the callers' results do not
# depend on it).
function _frontier_foreach(f::F, N::Int, ntasks::Int) where {F}
    nt = min(ntasks, N)
    if nt <= 1
        for x in 1:N
            f(x)
        end
    else
        tasks = Vector{Task}(undef, nt)
        for t in 1:nt
            tasks[t] = Threads.@spawn for x in t:nt:N
                f(x)
            end
        end
        foreach(wait, tasks)
    end
    return nothing
end

"""
    _frontier_dp(A, order, threads; parallel_states = FRONTIER_PARALLEL_STATES) -> per(A)

Row-by-row expansion of the permanent in the given row order, memoised on the set of
used open columns (a bit mask over at most 64 slots, slots reused as columns close).
Uses only ring operations, so it is exact in wrapping machine arithmetic. Layers with
at least `parallel_states` states are expanded in parallel (see
`_frontier_layer_parallel`); the choice depends only on the layer size, so results are
identical for every thread count. The keyword exists so that tests can force either
path.
"""
function _frontier_dp(A::Matrix{T}, order::Vector{Int}, threads::Bool;
                      parallel_states::Int = FRONTIER_PARALLEL_STATES) where {T}
    m, n = size(A)
    square = m == n
    byrow = [Tuple{Int, T}[] for _ in 1:m]     # nonzeros of each row, one column-major pass
    @inbounds for j in 1:n, i in 1:m
        a = A[i, j]
        iszero(a) || push!(byrow[i], (j, a))
    end
    rows = byrow[order]
    lastpos = zeros(Int, n)
    firstpos = zeros(Int, n)
    for t in 1:m, (j, _) in rows[t]
        firstpos[j] == 0 && (firstpos[j] = t)
        lastpos[j] = t
    end
    opening = [Int[] for _ in 1:m]
    closing = [Int[] for _ in 1:m]
    for j in 1:n
        firstpos[j] == 0 && continue
        push!(opening[firstpos[j]], j)
        push!(closing[lastpos[j]], j)
    end
    slot = zeros(Int, n)
    free = collect(63:-1:0)                    # pop! yields the lowest free slot
    keys = UInt64[0]
    vals = T[one(T)]
    ntasks = threads ? Threads.nthreads() : 1
    work = nothing
    for t in 1:m
        for j in opening[t]
            slot[j] = pop!(free)
        end
        R = UInt64(0)
        for j in closing[t]
            R |= UInt64(1) << slot[j]
        end
        row = FrontierRow{T}(UInt64[UInt64(1) << slot[j] for (j, _) in rows[t]],
                             T[a for (_, a) in rows[t]], R, square)
        if length(keys) >= parallel_states
            work === nothing && (work = FrontierWork{T}(4 * ntasks))
            keys, vals = _frontier_layer_parallel(keys, vals, row, work, ntasks)
        else
            keys, vals = _frontier_layer_serial(keys, vals, row)
        end
        for j in sort(closing[t]; by = j -> slot[j], rev = true)
            push!(free, slot[j])
        end
        isempty(keys) && return zero(T)
    end
    s = zero(T)
    for v in vals
        s += v
    end
    return s
end

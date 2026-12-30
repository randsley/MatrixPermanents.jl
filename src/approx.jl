# Scaling, certified bounds and the Bethe permanent for non-negative real matrices.
#
# All three work on the support of A after removing the entries that lie on no perfect
# matching (`_fine_decomposition`): those never contribute to per(A), every doubly
# stochastic matrix supported on A vanishes there (Birkhoff), and Sinkhorn scaling
# converges exactly when the support has no such entries (total support; Sinkhorn &
# Knopp 1967). What remains is block diagonal after permutation, one fully
# indecomposable block per strongly connected part.
#
# Entries are handled as Float64 logarithms, so entries of any size (BigInt, BigFloat,
# tiny rationals) are fine, and every sum of exponentials is shifted by its maximum.
# Everything runs on one thread in a fixed order: results do not depend on threads.

# ------------------------------------------------------------------ input

# log(x) for x > 0, without overflow or underflow of x itself.
_logpos(x::Integer) = Float64(log(x isa Base.BitInteger ? Float64(x) : x))
_logpos(x::Rational) = _logpos(numerator(x)) - _logpos(denominator(x))
_logpos(x::AbstractFloat) = Float64(log(x))
_logpos(x::Real) = log(Float64(x))

# The kept support of A: CSR (rowptr, col) and CSC (colptr, cedge: edge ids) over the
# entries that lie on some perfect matching, with their logarithms `la`. `matched` is
# false when A has no perfect matching (then the rest is empty). `sparse`: n × n results
# are returned sparse (the input was).
struct _Support
    n::Int
    matched::Bool
    rowptr::Vector{Int}
    col::Vector{Int}
    row::Vector{Int}
    la::Vector{Float64}
    colptr::Vector{Int}
    cedge::Vector{Int}
    blocks::Vector{Tuple{Vector{Int}, Vector{Int}}}
    rowblock::Vector{Int}
    colblock::Vector{Int}
    matching::Vector{Int}           # column matched to each row (a perfect matching)
    sparse::Bool
end

# The nonzero entries of a non-negative real square matrix, validated: coordinates in
# column order and the entries themselves.
function _nonnegative_entries(A::AbstractMatrix, fname::String)
    m, n = size(A)
    m == n || throw(ArgumentError("$fname requires a square matrix; got $m×$n"))
    S = _concrete_eltype(A)
    S <: Real || throw(ArgumentError(
        "$fname requires a non-negative real matrix; got element type $S. For signed or " *
        "complex matrices use permanent or logpermanent"))
    I = Int[]
    J = Int[]
    X = S[]
    _foreach_stored(A) do i, j, x
        (x isa Number && isreal(x)) || throw(ArgumentError("$fname requires real entries; got $(typeof(x))"))
        isfinite(x) || throw(ArgumentError("$fname requires finite entries; A[$i, $j] = $x"))
        x < 0 && throw(ArgumentError(
            "$fname requires a non-negative matrix; A[$i, $j] = $x. For signed matrices use " *
            "permanent or logpermanent"))
        if !iszero(x)
            push!(I, i); push!(J, j); push!(X, x)
        end
    end
    return n, I, J, X
end

function _nonnegative_support(A::AbstractMatrix, fname::String)
    n, I, J, X = _nonnegative_entries(A, fname)
    return _support_from_entries(n, I, J, Float64[_logpos(x) for x in X], _is_sparse(A))
end

# The support from the logarithms of the entries at (I[k], J[k]) (-Inf: no entry).
function _support_from_entries(n::Int, I::Vector{Int}, J::Vector{Int}, L::Vector{Float64},
                               sparse::Bool)
    ptr, perm = _csr_order(n, I, J)
    keep = filter(k -> L[k] > -Inf, perm)
    if length(keep) < length(perm)
        ptr, perm2 = _csr_order(n, I[keep], J[keep])
        perm = keep[perm2]
    end
    return _support_from_csr(n, ptr, J[perm], L[perm], sparse)
end

# A dense matrix of logarithms (-Inf: no entry).
function _support_from_logs(L::Matrix{Float64})
    n = size(L, 1)
    I = Int[]; J = Int[]; V = Float64[]
    for j in 1:n, i in 1:n
        L[i, j] > -Inf && (push!(I, i); push!(J, j); push!(V, L[i, j]))
    end
    return _support_from_entries(n, I, J, V, false)
end

# The support from compressed rows (`ptr`, columns `cols` increasing in each row, logs
# `L`).
function _support_from_csr(n::Int, ptr::Vector{Int}, cols::Vector{Int}, L::Vector{Float64},
                           sparse::Bool)
    empty = _Support(n, false, ones(Int, n + 1), Int[], Int[], Float64[], ones(Int, n + 1), Int[],
                     Tuple{Vector{Int}, Vector{Int}}[], zeros(Int, n), zeros(Int, n), zeros(Int, n),
                     sparse)
    n == 0 && return _Support(0, true, [1], Int[], Int[], Float64[], [1], Int[],
                              Tuple{Vector{Int}, Vector{Int}}[], Int[], Int[], Int[], sparse)
    dm = _fine_decomposition(ptr, cols, n)
    dm.matched || return empty
    rowblock = zeros(Int, n)
    colblock = zeros(Int, n)
    for (b, (r, c)) in enumerate(dm.blocks)
        rowblock[r] .= b
        colblock[c] .= b
    end
    rowptr = Vector{Int}(undef, n + 1)
    col = Int[]; row = Int[]; la = Float64[]
    rowptr[1] = 1
    for i in 1:n
        for t in ptr[i]:(ptr[i + 1] - 1)
            j = cols[t]
            if rowblock[i] == colblock[j]
                push!(col, j); push!(row, i); push!(la, L[t])
            end
        end
        rowptr[i + 1] = length(col) + 1
    end
    colptr = zeros(Int, n + 1)
    for j in col
        colptr[j + 1] += 1
    end
    colptr[1] = 1
    for j in 1:n
        colptr[j + 1] += colptr[j]
    end
    cedge = Vector{Int}(undef, length(col))
    fillp = copy(colptr)
    for e in eachindex(col)
        j = col[e]
        cedge[fillp[j]] = e
        fillp[j] += 1
    end
    rowmate, _ = _hopcroft_karp(ptr, cols, n)
    return _Support(n, true, rowptr, col, row, la, colptr, cedge, dm.blocks, rowblock, colblock,
                    rowmate, sparse)
end

# An n × n result with value V[e] at each kept edge e: sparse when the input was.
_edge_matrix(s::_Support, V::Vector{Float64}) = _result_matrix(s.sparse, s.n, s.row, s.col, V)

_rowedges(s::_Support, i::Int) = s.rowptr[i]:(s.rowptr[i + 1] - 1)
_coledges(s::_Support, j::Int) = (s.cedge[t] for t in s.colptr[j]:(s.colptr[j + 1] - 1))

# log Σ exp(x_e) over the edges `es`, with x_e = f(e).
@inline function _lse(f::F, es) where {F}
    m = -Inf
    for e in es
        m = max(m, f(e))
    end
    m == -Inf && return -Inf
    s = 0.0
    for e in es
        s += exp(f(e) - m)
    end
    return m + log(s)
end

# ------------------------------------------------------------------ Sinkhorn

# Alternate row and column normalisation in the log domain until every row sum (after a
# column step, column sums are 1 up to rounding) is within `tol` of 1.
function _sinkhorn(s::_Support, tol::Real, maxiter::Integer)
    n = s.n
    logr = zeros(n)
    logc = zeros(n)
    res = Inf
    it = 0
    while it < maxiter
        it += 1
        for i in 1:n
            logr[i] = -_lse(e -> s.la[e] + logc[s.col[e]], _rowedges(s, i))
        end
        for j in 1:n
            logc[j] = -_lse(e -> s.la[e] + logr[s.row[e]], _coledges(s, j))
        end
        res = 0.0
        for i in 1:n
            t = 0.0
            for e in _rowedges(s, i)
                t += exp(s.la[e] + logr[i] + logc[s.col[e]])
            end
            res = max(res, abs(t - 1))
        end
        res <= tol && break
    end
    return logr, logc, it, res
end

"""
    MatrixPermanents.sinkhorn(A; tol = 1e-12, maxiter = 10_000)

Sinkhorn–Knopp scaling of a non-negative real square matrix: positive diagonal
scalings with `S = Diagonal(exp.(logr)) * A₀ * Diagonal(exp.(logc))` doubly
stochastic, where `A₀` is `A` without the entries that lie on no perfect matching
(they never contribute to the permanent, and the scaling converges only without them).
Returns a named tuple `(S, logr, logc, iterations, residual, converged)`; `residual`
is the largest deviation of a row sum of `S` from 1 (the column sums are 1 up to
rounding), and `converged` is `residual <= tol`.

Since the permanent is multilinear in the rows and the columns,

    log(permanent(A)) == log(permanent(S)) - sum(logr) - sum(logc)

for any scaling, converged or not. The scale factors are kept as logarithms and the
iteration runs in the log domain, so entries of any size are fine. A matrix without a
perfect matching (zero permanent) cannot be scaled, and gives an `ArgumentError`. For a
`SparseMatrixCSC`, `S` is sparse.

Public but not exported, since `sinkhorn` is a common name.

# Examples
```jldoctest
julia> r = MatrixPermanents.sinkhorn([2.0 1.0; 1.0 2.0]);

julia> r.S ≈ [2 1; 1 2] / 3, r.converged
(true, true)

julia> log(permanent([2.0 1.0; 1.0 2.0])) ≈ log(permanent(r.S)) - sum(r.logr) - sum(r.logc)
true

julia> MatrixPermanents.sinkhorn([1 1 0; 0 1 0; 0 1 1]).S     # A₀ is the identity
3×3 Matrix{Float64}:
 1.0  0.0  0.0
 0.0  1.0  0.0
 0.0  0.0  1.0
```
"""
function sinkhorn(A::AbstractMatrix; tol::Real = 1e-12, maxiter::Integer = 10_000)
    s = _nonnegative_support(A, "sinkhorn")
    s.matched || throw(ArgumentError(
        "sinkhorn: A has no perfect matching (its permanent is zero), so it cannot be " *
        "scaled to a doubly stochastic matrix; MatrixPermanents.plan(A).note names the " *
        "rows that violate Hall's condition"))
    logr, logc, it, res = _sinkhorn(s, tol, maxiter)
    S = _edge_matrix(s, [exp(s.la[e] + logr[s.row[e]] + logc[s.col[e]]) for e in eachindex(s.col)])
    return (S = S, logr = logr, logc = logc, iterations = it, residual = res,
            converged = res <= tol)
end

# ------------------------------------------------------------------ Bethe free energy

# The Bethe objective (Gurvits' functional CW(A, β)) on the kept edges, with x log x and
# (1-x) log(1-x) taken as 0 at x = 0 and x = 1:
#     F(β) = Σ_e β_e (log a_e - log β_e) + (1 - β_e) log(1 - β_e).
# For every doubly stochastic β supported on A, log per(A) ≥ F(β) (Gurvits 2011,
# Theorem 2.2), and log Bethe(A) = max_β F(β).
function _bethe_objective(s::_Support, β::Vector{Float64})
    F = 0.0
    for e in eachindex(β)
        b = β[e]
        iszero(b) && continue
        F += b * (s.la[e] - log(b))
        b < 1 && (F += (1 - b) * log1p(-b))
    end
    return F
end

# Largest deviation of a row or column sum of β from 1.
function _ds_residual(s::_Support, β::Vector{Float64})
    res = 0.0
    for i in 1:s.n
        t = 0.0
        for e in _rowedges(s, i)
            t += β[e]
        end
        res = max(res, abs(t - 1))
    end
    for j in 1:s.n
        t = 0.0
        for e in _coledges(s, j)
            t += β[e]
        end
        res = max(res, abs(t - 1))
    end
    return res
end

# Plain Sinkhorn on β itself, to make it doubly stochastic to rounding (it is close
# already). The residual need not decrease at every sweep, so the best β seen is kept;
# the loop stops at rounding level or after 200 sweeps without improvement.
function _polish!(s::_Support, β::Vector{Float64})
    best = _ds_residual(s, β)
    keep = copy(β)
    stall = 0
    for _ in 1:5000
        best <= 4 * eps() && break
        for i in 1:s.n
            t = 0.0
            for e in _rowedges(s, i)
                t += β[e]
            end
            for e in _rowedges(s, i)
                β[e] /= t
            end
        end
        for j in 1:s.n
            t = 0.0
            for e in _coledges(s, j)
                t += β[e]
            end
            for e in _coledges(s, j)
                β[e] /= t
            end
        end
        r = _ds_residual(s, β)
        if r < best
            best = r
            copyto!(keep, β)
            stall = 0
        else
            (stall += 1) >= 200 && break
        end
    end
    copyto!(β, keep)
    return best
end

# Belief propagation for the Bethe permanent on the balanced matrix B (log entries lB),
# in the log domain, over the rows and columns of blocks of size ≥ 2 (a block of size 1
# has β = 1):
#     a_ij = 1 / Σ_{k≠j} B_ik b_ik,   b_ij = 1 / Σ_{l≠i} B_lj a_lj,
#     β_ij = B_ij a_ij b_ij / (1 + B_ij a_ij b_ij).
# At a fixed point β_ij = B_ij b_ij / R_i = B_ij a_ij / C_j with R_i = Σ_k B_ik b_ik and
# C_j = Σ_l B_lj a_lj, so β is doubly stochastic, and ∂F/∂β_ij = log a_ij - log β_ij -
# log(1-β_ij) - 2 = (log R_i - logr_i - 1) + (log C_j - logc_j - 1): the stationarity
# condition of the concave F on the doubly stochastic matrices (Vontobel 2013).
# The converse fails: row and column sums of 1 do not make a fixed point (every block
# [p 1-p; 1-p p] has them). So `res` is the larger of the deviation of the sums and the
# change that an undamped sweep of the messages makes to a belief, to first order
# β(1-β)(|Δlog a| + |Δlog b|).
#
# Sweeps need very many steps when pairs are nearly separate and nearly balanced. After
# `BETHE_ATTEMPTS[1][1]` of them the iteration is therefore accelerated, on a copy of the
# messages (`_bethe_accelerate!`). An accelerated result is only a candidate, see
# `_bethe_confirmed`; if it is refused the sweeps go on from where they were. If those do
# not converge either, the result of the smallest certified gap is returned. `it` counts all
# sweeps, those of refused attempts included.
function _bethe_bp(s::_Support, lB::Vector{Float64}, logr, logc, active_row, active_col,
                   tol::Real, maxiter::Integer, damping::Real)
    ne = length(lB)
    lam = zeros(ne)                       # log a
    lbm = zeros(ne)                       # log b
    β = Vector{Float64}(undef, ne)
    _beliefs!(β, s, lB, lam, lbm, active_row)
    it = 0
    res = Inf
    best = (Inf, β, lam, lbm, Inf)        # of the refused results: gap, state, `res`
    for (sweeps, memory) in BETHE_ATTEMPTS
        k, res = _bethe_sweeps!(β, lam, lbm, s, lB, active_row, active_col, tol,
                                min(sweeps, maxiter - it), damping)
        it += k
        (res <= tol || it >= maxiter) && return β, lam, lbm, it, res
        β2, lam2, lbm2 = copy(β), copy(lam), copy(lbm)
        it += _bethe_accelerate!(β2, lam2, lbm2, s, lB, active_row, active_col, tol,
                                 min(BETHE_ACCELERATED, maxiter - it), memory)
        k, res2, gap2, ok = _bethe_confirmed(β2, lam2, lbm2, s, lB, logr, logc, active_row,
                                   active_col, tol, maxiter - it)
        it += k
        ok && return β2, lam2, lbm2, it, res2
        # A refused result with res2 <= tol is not kept: it is no solution but looks like one.
        res2 > tol && gap2 < best[1] && (best = (gap2, β2, lam2, lbm2, res2))
    end
    if it < maxiter
        k, res = _bethe_sweeps!(β, lam, lbm, s, lB, active_row, active_col, tol,
                                maxiter - it, damping)
        it += k
    end
    if res > tol && best[1] < Inf
        gap = _polished_gap(β, lam, lbm, s, lB, logr, logc, active_row, active_col)
        best[1] < gap && return best[2], best[3], best[4], it, best[5]
    end
    return β, lam, lbm, it, res
end

# The certified gap of β once it is made doubly stochastic.
function _polished_gap(β, lam, lbm, s::_Support, lB, logr, logc, active_row, active_col)
    polished = copy(β)
    _polish!(s, polished)
    return _bethe_gap(s, polished, lB, lam, lbm, logr, logc, active_row, active_col)
end

# Damped sweeps until `res <= tol`, at most `maxiter`. Returns their number and `res`.
function _bethe_sweeps!(β, lam, lbm, s::_Support, lB, active_row, active_col, tol::Real,
                        maxiter::Integer, damping::Real)
    oldlam = similar(lam)
    oldlbm = similar(lbm)
    res = Inf
    it = 0
    while it < maxiter
        it += 1
        copyto!(oldlam, lam)
        copyto!(oldlbm, lbm)
        _bethe_sweep!(lam, lbm, s, lB, active_row, active_col, damping)
        _beliefs!(β, s, lB, lam, lbm, active_row)
        change = 0.0
        for e in eachindex(β)
            active_row[s.row[e]] || continue
            change = max(change, β[e] * (1 - β[e]) *
                                 (abs(lam[e] - oldlam[e]) + abs(lbm[e] - oldlbm[e])))
        end
        res = max(_ds_residual(s, β), change / (1 - damping))
        res <= tol && break
    end
    return it, res
end

function _bethe_sweep!(lam, lbm, s::_Support, lB, active_row, active_col, damping::Real)
    for i in 1:s.n
        active_row[i] || continue
        _exclusive_update!(lam, _rowedges(s, i), e -> lB[e] + lbm[e], damping)
    end
    for j in 1:s.n
        active_col[j] || continue
        _exclusive_update!(lbm, _coledges(s, j), e -> lB[e] + lam[e], damping)
    end
    return nothing
end

# Sweeps before each accelerated attempt, and the number of steps it extrapolates from.
const BETHE_ATTEMPTS = ((300, 40), (1_000, 20))
const BETHE_ACCELERATED = 1_000              # sweeps of one attempt
const BETHE_CONFIRM = 20                     # sweeps that must leave its result alone
const BETHE_CONFIRM_GAP = 1e-5               # largest certified gap of its result

# Anderson acceleration of the undamped sweep x ↦ G(x), x = log b: from the last `memory`
# differences ΔX of x and ΔF of f = G(x) - x, the next x is G(x) - (ΔX + ΔF) γ, where γ
# minimises Σ_e w_e (f - ΔF γ)_e². The weight w = β(1-β) is what a change of a message does
# to its belief. Returns the number of sweeps, and leaves the last ones' messages.
function _bethe_accelerate!(β, lam, lbm, s::_Support, lB, active_row, active_col, tol::Real,
                            maxiter::Integer, memory::Int)
    ne = length(lB)
    x = copy(lbm)
    f, w, xold, fold = zeros(ne), zeros(ne), zeros(ne), zeros(ne)
    DX = [zeros(ne) for _ in 1:memory]
    DF = [zeros(ne) for _ in 1:memory]
    G = zeros(memory, memory)
    γ = zeros(memory)
    held = 0
    previous = Inf
    for it in 1:maxiter
        copyto!(lbm, x)
        _bethe_sweep!(lam, lbm, s, lB, active_row, active_col, 0.0)
        _beliefs!(β, s, lB, lam, lbm, active_row)
        change = size_f = 0.0
        for e in 1:ne
            f[e] = lbm[e] - x[e]
            w[e] = β[e] * (1 - β[e])
            change = max(change, w[e] * abs(f[e]))
            size_f += w[e] * f[e]^2
        end
        isfinite(size_f) || return it
        change <= tol / 10 && _ds_residual(s, β) <= tol && return it
        if size_f > 9 * previous
            held = 0                         # the extrapolation misled: forget the history
        elseif it > 1
            held += 1
            j = mod1(held, memory)
            for e in 1:ne
                DX[j][e] = x[e] - xold[e]
                DF[j][e] = f[e] - fold[e]
            end
        end
        previous = size_f
        copyto!(xold, x)
        copyto!(fold, f)
        copyto!(x, lbm)
        q = min(held, memory)
        for u in 1:q
            for v in 1:u
                G[u, v] = _dot3(w, DF[u], DF[v])
            end
            γ[u] = _dot3(w, DF[u], f)
        end
        if _solve_scaled!(γ, G, q)
            for u in 1:q, e in 1:ne
                x[e] -= γ[u] * (DX[u][e] + DF[u][e])
            end
            for e in 1:ne
                x[e] = clamp(x[e], lbm[e] - 20, lbm[e] + 20)
            end
        else
            held = 0
        end
    end
    return maxiter
end

function _dot3(w, x, y)
    t = 0.0
    @inbounds @simd for i in eachindex(w, x, y)
        t += w[i] * x[i] * y[i]
    end
    return t
end

# Solves G[1:q, 1:q] z = γ[1:q] in place by Cholesky's method, for a positive semidefinite G
# given by its lower triangle, scaled to a unit diagonal and with 1e-10 added to that.
# `false` if it fails. (The package does not depend on LinearAlgebra.)
function _solve_scaled!(γ::Vector{Float64}, G::Matrix{Float64}, q::Int)
    d = [sqrt(max(G[u, u], 1e-300)) for u in 1:q]
    for u in 1:q
        for v in 1:u
            t = G[u, v] / (d[u] * d[v]) + (u == v ? 1e-10 : 0.0)
            for k in 1:(v - 1)
                t -= G[u, k] * G[v, k]
            end
            if u == v
                t > 0 || return false
                G[u, u] = sqrt(t)
            else
                G[u, v] = t / G[v, v]
            end
        end
    end
    for u in 1:q
        t = γ[u] / d[u]
        for k in 1:(u - 1)
            t -= G[u, k] * γ[k]
        end
        γ[u] = t / G[u, u]
    end
    for u in q:-1:1
        t = γ[u]
        for k in (u + 1):q
            t -= G[k, u] * γ[k]
        end
        γ[u] = t / G[u, u]
    end
    for u in 1:q
        γ[u] /= d[u]
    end
    return all(u -> isfinite(γ[u]), 1:q)
end

# Accelerated steps can also end where β(1-β) vanishes: at any permutation, right or wrong.
# So plain sweeps must leave the result alone, and its certified gap must be small. Returns
# the number of sweeps, their `res`, the gap, and whether the result is accepted.
function _bethe_confirmed(β, lam, lbm, s::_Support, lB, logr, logc, active_row, active_col,
                          tol::Real, maxiter::Integer)
    if maxiter < BETHE_CONFIRM || !all(isfinite, lam) || !all(isfinite, lbm)
        return 0, Inf, Inf, false
    end
    before = copy(β)
    res = Inf
    for _ in 1:BETHE_CONFIRM
        _, res = _bethe_sweeps!(β, lam, lbm, s, lB, active_row, active_col, tol, 1, 0.0)
    end
    moved = 0.0
    for e in eachindex(β)
        moved = max(moved, abs(β[e] - before[e]))
    end
    gap = _polished_gap(β, lam, lbm, s, lB, logr, logc, active_row, active_col)
    ok = res <= tol && moved <= BETHE_CONFIRM * tol && gap <= BETHE_CONFIRM_GAP
    return BETHE_CONFIRM, res, gap, ok
end

# msg[e] ← damping·msg[e] + (1 - damping)·(-log Σ_{f≠e} exp(x_f)) for the edges `es`.
# The sum without e is the total minus e's term, except for a term above half the total
# (at most one), whose complement is summed directly, relative to its own largest term:
# no cancellation, and no underflow when e's term dwarfs the others.
function _exclusive_update!(msg::Vector{Float64}, es, x::F, damping::Real) where {F}
    m = -Inf
    for e in es
        m = max(m, x(e))
    end
    tot = 0.0
    for e in es
        tot += exp(x(e) - m)
    end
    for e in es
        te = exp(x(e) - m)
        new = te > tot / 2 ? -_lse(f -> f == e ? -Inf : x(f), es) : -(m + log(tot - te))
        msg[e] = damping * msg[e] + (1 - damping) * new
    end
    return msg
end

function _beliefs!(β, s::_Support, lB, lam, lbm, active_row)
    for e in eachindex(β)
        if active_row[s.row[e]]
            t = lB[e] + lam[e] + lbm[e]
            β[e] = t > 0 ? 1 / (1 + exp(-t)) : exp(t) / (1 + exp(t))
        else
            β[e] = 1.0                    # the only kept entry of its row and column
        end
    end
    return β
end

# A certified bound on log Bethe(A) - F(β) for a doubly stochastic β with 0 < β < 1 on
# the active edges. F is concave on the doubly stochastic matrices supported on A
# (Vontobel 2013), so for any such β', F(β') ≤ F(β) + ⟨g, β' - β⟩ with g = ∇F(β). For
# any potentials λ, μ with λ_i + μ_j ≥ g_ij on the support, ⟨g, β'⟩ ≤ Σλ + Σμ, and
# ⟨g, β⟩ = Σλ + Σμ - Σ_e β_e (λ_i + μ_j - g_e). So the gap is at most
# Σ_e β_e (λ_i + μ_j - g_e). μ comes from the BP messages (exact at a fixed point) and
# λ_i = max_j (g_ij - μ_j); likewise with the roles swapped, and the smaller is used.
# A belief can round to 0 or 1, so log β is then taken from the messages, and log(1-β)
# of a belief above 1/2 from the other beliefs of its row, which sum to 1-β.
function _bethe_gap(s::_Support, β, lB, lam, lbm, logr, logc, active_row, active_col)
    ne = length(β)
    g = zeros(ne)
    lβ = [β[e] > 0 ? log(β[e]) : lB[e] + lam[e] + lbm[e] for e in 1:ne]
    for e in 1:ne
        active_row[s.row[e]] || continue
        l1m = β[e] <= 0.5 ? log1p(-β[e]) :
              _lse(f -> f == e ? -Inf : lβ[f], _rowedges(s, s.row[e]))
        g[e] = s.la[e] - lβ[e] - l1m - 2
        isfinite(g[e]) || return Inf
    end
    n = s.n
    # Potentials from the messages: μ_j = log C_j - logc_j - 1, λ_i = log R_i - logr_i - 1.
    μ0 = [active_col[j] ? _lse(e -> lB[e] + lam[e], _coledges(s, j)) - logc[j] - 1 : 0.0 for j in 1:n]
    λ0 = [active_row[i] ? _lse(e -> lB[e] + lbm[e], _rowedges(s, i)) - logr[i] - 1 : 0.0 for i in 1:n]
    gap1 = _potential_gap(s, β, g, μ0, active_row, true)
    gap2 = _potential_gap(s, β, g, λ0, active_row, false)
    return max(0.0, min(gap1, gap2))
end

# With the column potentials μ given (rows = true), λ_i = max_j (g_ij - μ_j) and the
# gap bound Σ β (λ_i + μ_j - g); with the row potentials given, the transpose.
function _potential_gap(s::_Support, β, g, given, active_row, rows::Bool)
    n = s.n
    other = fill(-Inf, n)
    for e in eachindex(β)
        active_row[s.row[e]] || continue
        i, j = s.row[e], s.col[e]
        if rows
            other[i] = max(other[i], g[e] - given[j])
        else
            other[j] = max(other[j], g[e] - given[i])
        end
    end
    gap = 0.0
    for e in eachindex(β)
        active_row[s.row[e]] || continue
        i, j = s.row[e], s.col[e]
        gap += β[e] * (rows ? other[i] + given[j] - g[e] : given[i] + other[j] - g[e])
    end
    return gap
end

# Girth of each block's support (typemax(Int) for a block of size 1, which is a single
# edge). Breadth-first search from every vertex, stopping at depth best/2: a cycle
# closed while scanning a vertex at depth d has length at least 2d.
function _block_girths(s::_Support)
    n = s.n
    nb = length(s.blocks)
    girth = fill(typemax(Int), nb)
    nv = 2n                                  # rows 1:n, columns n+1:2n
    dist = fill(-1, nv)
    parent = zeros(Int, nv)
    queue = Int[]
    nbrs(u) = u <= n ? (n + s.col[e] for e in _rowedges(s, u)) : (s.row[e] for e in _coledges(s, u - n))
    for src in 1:nv
        b = src <= n ? s.rowblock[src] : s.colblock[src - n]
        length(s.blocks[b][1]) == 1 && continue
        best = girth[b]
        best == 4 && continue
        empty!(queue)
        push!(queue, src)
        dist[src] = 0
        parent[src] = 0
        head = 1
        while head <= length(queue)
            u = queue[head]
            head += 1
            2 * dist[u] >= best && break
            for w in nbrs(u)
                w == parent[u] && continue
                if dist[w] < 0
                    dist[w] = dist[u] + 1
                    parent[w] = u
                    push!(queue, w)
                else
                    best = min(best, dist[u] + dist[w] + 1)
                end
            end
        end
        for u in queue
            dist[u] = -1
        end
        girth[b] = best
    end
    return girth
end

# log of the Bethe upper factor: Σ over blocks of (2 n_b / g_b) log 2 (Anari & Rezaei for
# g = 4, Dong & Jain for girth g); blocks of size 1 contribute nothing.
function _bethe_factor(s::_Support, girths)
    f = 0.0
    for (b, (r, _)) in enumerate(s.blocks)
        length(r) == 1 && continue
        f += 2 * length(r) / girths[b] * log(2.0)
    end
    return f
end

"""
    BethePermanent

The result of [`bethe_permanent`](@ref). Fields:

* `logbethe`: `F(β)` at the final beliefs, the Bethe approximation of `log per(A)`;
* `beliefs`: the beliefs `β`, an n×n doubly stochastic matrix supported on `A`
  (sparse for sparse input; the
  approximate marginals: the probability that a random perfect matching, weighted by
  its product of entries, uses each entry);
* `iterations`, `residual` (at the last sweep, the larger of two numbers: the largest
  deviation of a row or column sum of the beliefs from 1, before the final polishing,
  and the largest change of a belief), `converged` (`residual <= tol`);
* `loglower`, `logupper`: a certified bracket `loglower ≤ log per(A) ≤ logupper`;
* `gap`: the certified bound on `log Bethe(A) - logbethe` used in `logupper`;
* `girths`: the girth of each fully indecomposable block's support (`typemax(Int)` for
  a block of size 1).
"""
struct BethePermanent
    logbethe::Float64
    beliefs::AbstractMatrix{Float64}
    iterations::Int
    residual::Float64
    converged::Bool
    loglower::Float64
    logupper::Float64
    gap::Float64
    girths::Vector{Int}
end

Base.show(io::IO, r::BethePermanent) =
    print(io, "BethePermanent(logbethe = ", r.logbethe, ", bracket = [", r.loglower, ", ",
          r.logupper, "], ", r.converged ? "converged" : "not converged", " after ",
          r.iterations, " iterations)")

"""
    bethe_permanent(A; tol = 1e-10, maxiter = 10_000, damping = 0.5) -> BethePermanent

The Bethe permanent of a non-negative real square matrix: `log Bethe(A) = max_β F(β)`
over the doubly stochastic `β` supported on `A`, with

    F(β) = Σᵢⱼ β_ij log(a_ij / β_ij) + (1 - β_ij) log(1 - β_ij),

and the maximising `β`, whose entries approximate the probability that a perfect
matching drawn with weight proportional to its product of entries uses each entry.

The entries on no perfect matching are removed and the matrix is split into its fully
indecomposable blocks (as `permanent` does); each block is balanced by Sinkhorn scaling
and then belief propagation is run to its fixed point, in the log domain and over the
nonzero entries only (`O(nnz)` per sweep), with the given `damping` of the messages.
It stops when the row and column sums of the beliefs are within `tol` of 1 and a sweep
changes no belief by more than about `tol`; where convergence is slow, the remaining error
of a belief can be many times larger than `tol`. If that takes more than 300 sweeps, the
iteration is accelerated (Anderson), and an accelerated result is used only if further
sweeps leave it as it is and its `gap` is at most `1e-5`. `maxiter` limits all sweeps together.
The result is deterministic and runs on one thread. A `SparseMatrixCSC` (with
SparseArrays loaded) is read through its stored entries, in memory proportional to its
nonzeros, and `beliefs` is then a `SparseMatrixCSC`; the values are those of
`Matrix(A)`, bit for bit.

The result carries a certified bracket `loglower ≤ log per(A) ≤ logupper`:

* `loglower = F(β)` for the beliefs made doubly stochastic to rounding: Gurvits' form of
  Schrijver's inequality gives `log per(A) ≥ F(β)` for every doubly stochastic `β`.
* `logupper = F(β) + gap + Σ_b (2n_b / g_b) log 2`. `gap` bounds `log Bethe(A) - F(β)`
  from the concavity of `F` (Vontobel), with potentials taken from the messages: it is
  zero at an exact fixed point, small near one, and valid even when the iteration has
  not converged. The last term is the comparison `per ≤ 2^(2n/g) Bethe` for a support of
  girth `g` (Anari & Rezaei for `g = 4`, the general case by Dong & Jain), applied to
  each block `b` of size `n_b` with its own girth `g_b`; a block of size 1 is exact.

Both bounds are certified up to floating-point rounding (in the beliefs, which are
doubly stochastic only to rounding, and in the sums). A matrix without a perfect
matching has `logbethe = loglower = logupper = -Inf`.

# Examples
```jldoctest
julia> r = bethe_permanent(ones(4, 4));

julia> r.loglower <= log(24) <= r.logupper
true

julia> r.beliefs ≈ fill(0.25, 4, 4)
true

julia> C = [1.0 1 0; 0 1 1; 1 0 1];     # a 6-cycle: per = 2, Bethe = 1

julia> b = bethe_permanent(C); (abs(b.logbethe) < 1e-12, b.logupper ≈ log(2), b.girths)
(true, true, [6])
```
"""
function bethe_permanent(A::AbstractMatrix; tol::Real = 1e-10, maxiter::Integer = 10_000,
                         damping::Real = 0.5)
    0 <= damping < 1 || throw(ArgumentError("damping must be in [0, 1); got $damping"))
    s = _nonnegative_support(A, "bethe_permanent")
    return _bethe(s, tol, maxiter, damping)
end

_bethe(s::_Support, tol::Real, maxiter::Integer, damping::Real) =
    first(_bethe_edges(s, tol, maxiter, damping))

# The Bethe result and its beliefs on the kept edges.
function _bethe_edges(s::_Support, tol::Real, maxiter::Integer, damping::Real)
    n = s.n
    if !s.matched || n == 0
        l = s.matched ? 0.0 : -Inf
        return BethePermanent(l, _edge_matrix(s, Float64[]), 0, 0.0, true, l, l, 0.0, Int[]),
               Float64[]
    end
    logr, logc, _, _ = _sinkhorn(s, min(tol, 1e-12), maxiter)
    lB = [s.la[e] + logr[s.row[e]] + logc[s.col[e]] for e in eachindex(s.la)]
    active_row = [length(s.blocks[s.rowblock[i]][1]) > 1 for i in 1:n]
    active_col = [length(s.blocks[s.colblock[j]][1]) > 1 for j in 1:n]
    β, lam, lbm, it, res = _bethe_bp(s, lB, logr, logc, active_row, active_col, tol,
                                     maxiter, damping)
    polished = _polish!(s, β)
    F = _bethe_objective(s, β)
    girths = _block_girths(s)
    gap = _bethe_gap(s, β, lB, lam, lbm, logr, logc, active_row, active_col)
    lower = polished <= tol ? F : -Inf
    upper = isfinite(lower) ? F + gap + _bethe_factor(s, girths) : Inf
    return BethePermanent(F, _edge_matrix(s, β), it, res, res <= tol, lower, upper, gap,
                          girths), β
end

# ------------------------------------------------------------------ bounds

# log(k!) for k = 0, …, n.
function _logfactorials(n::Int)
    t = zeros(n + 1)
    for k in 1:n
        t[k + 1] = t[k] + log(k)
    end
    return t
end

"""
    permanent_bounds(A; tol = 1e-12, maxiter = 10_000, bethe = true) -> (loglower, logupper)

Certified bounds `loglower ≤ log(permanent(A)) ≤ logupper` for a non-negative real
square matrix, in polynomial time. Both are `-Inf` when `A` has no perfect matching,
and they coincide when every fully indecomposable block has size 1 (a triangular
pattern, for instance).

With `S` the Sinkhorn scaling of `A` (see [`MatrixPermanents.sinkhorn`](@ref)), and the
entries on no perfect matching removed, the bounds are the best of:

* Upper: the row-sum bound `per(A) ≤ Πᵢ Σⱼ aᵢⱼ cⱼ / Π cⱼ` with the Sinkhorn column
  scaling `c` (and with `c = 1`), the same for columns; Bregman's bound
  `per ≤ Πᵢ (rᵢ!)^(1/rᵢ)` for 0/1 matrices with row sums `rᵢ`, applied to the pattern
  with each row (or column) scaled by its largest entry; and, with `bethe = true`, the
  Bethe upper bound of [`bethe_permanent`](@ref).
* Lower: the product of the entries of a perfect matching; and, when the scaling has
  converged to `tol`, van der Waerden's `per(S) ≥ n!/nⁿ` per block, Gurvits' bound
  `log per(A) ≥ F(S)`, and with `bethe = true` the Bethe lower bound `F(β)` and its
  2 × 2 block corrections (Narang & Perkins): the Bethe bound loses up to a factor 2
  on each nearly isolated 2 × 2 block, and these recover it (exactly for disjoint
  4-cycles).

The certification holds up to floating-point rounding: the doubly stochastic matrices
used are doubly stochastic to rounding (and to `tol` for `S`). A `SparseMatrixCSC` is
read through its stored entries, in memory proportional to its nonzeros, with the
same result as for `Matrix(A)`.

# Examples
```jldoctest
julia> lo, hi = permanent_bounds(ones(5, 5));

julia> lo <= log(120) <= hi
true

julia> permanent_bounds([1 2 0; 0 3 4; 0 0 5])          # triangular: exact
(2.70805020110221, 2.70805020110221)

julia> permanent_bounds([1 1 0; 1 1 0; 1 1 0])          # no perfect matching
(-Inf, -Inf)
```
"""
function permanent_bounds(A::AbstractMatrix; tol::Real = 1e-12, maxiter::Integer = 10_000,
                          bethe::Bool = true)
    s = _nonnegative_support(A, "permanent_bounds")
    return _bounds(s, tol, maxiter, bethe)
end

function _bounds(s::_Support, tol::Real, maxiter::Integer, bethe::Bool)
    s.matched || return (-Inf, -Inf)
    n = s.n
    n == 0 && return (0.0, 0.0)
    # Every block of size 1: one perfect matching, per(A) is its product exactly.
    if all(b -> length(b[1]) == 1, s.blocks)
        L = sum(s.la)
        return (L, L)
    end
    logr, logc, _, res = _sinkhorn(s, tol, maxiter)
    lf = _logfactorials(n)
    deg_r = [length(_rowedges(s, i)) for i in 1:n]
    deg_c = [s.colptr[j + 1] - s.colptr[j] for j in 1:n]
    zero_n = zeros(n)
    # Upper bounds, each for a column (rows) or row (columns) scaling.
    upper = Inf
    for (c, r) in ((logc, logr), (zero_n, zero_n))
        rowsum = sum(i -> _lse(e -> s.la[e] + c[s.col[e]], _rowedges(s, i)), 1:n) - sum(c)
        colsum = sum(j -> _lse(e -> s.la[e] + r[s.row[e]], _coledges(s, j)), 1:n) - sum(r)
        bregr = sum(i -> maximum(e -> s.la[e] + c[s.col[e]], _rowedges(s, i)) + lf[deg_r[i] + 1] / deg_r[i], 1:n) - sum(c)
        bregc = sum(j -> maximum(e -> s.la[e] + r[s.row[e]], _coledges(s, j)) + lf[deg_c[j] + 1] / deg_c[j], 1:n) - sum(r)
        upper = min(upper, rowsum, colsum, bregr, bregc)
    end
    # Lower: a perfect matching's product, exact for any pattern.
    lower = 0.0
    for i in 1:n
        j = s.matching[i]
        for e in _rowedges(s, i)
            if s.col[e] == j
                lower += s.la[e]
                break
            end
        end
    end
    if res <= tol
        shift = -(sum(logr) + sum(logc))
        vdw = shift
        for (rb, _) in s.blocks
            k = length(rb)
            vdw += lf[k + 1] - k * log(k)
        end
        Sv = [exp(s.la[e] + logr[s.row[e]] + logc[s.col[e]]) for e in eachindex(s.la)]
        lower = max(lower, vdw, _bethe_objective(s, Sv))
    end
    if bethe
        b, β = _bethe_edges(s, 1e-10, maxiter, 0.5)
        lower = max(lower, b.loglower, _np_lower(s, β, maxiter))
        upper = min(upper, b.logupper)
    end
    return (lower, upper)
end

# ------------------------------------------------------------------ 2 × 2 corrections

# The Bethe lower bound loses up to a factor 2 on each nearly isolated 2 × 2 block
# (Anari & Rezaei's extremal case). Narang & Perkins (arXiv:2608.31061, Algorithm 2)
# recover it. For a vertex-disjoint family C of blocks Q = ({ℓ₁, ℓ₂}, {r₁, r₂}) with
# four positive entries, orientation weights U = a(ℓ₁r₁) a(ℓ₂r₂), V = a(ℓ₁r₂) a(ℓ₂r₁),
# and s_Q = 1 + min(U, V)/max(U, V): delete one edge of the lighter orientation
# (the one of smaller belief) and divide the entries from ℓ₁, ℓ₂ to columns outside
# {r₁, r₂} by s_Q. For the resulting H, (Π s_Q) per(H) ≤ per(A) (their eq. (3.2):
# each perfect matching of H spans a flip orbit in A of weight Π_{closed Q} s_Q times
# its own, and the division charges at least one s_Q to every block it leaves open).
# With Gurvits' bound for H,
#     log per(A) ≥ Σ log s_Q + F_H(β_H).
# The argument holds for any such family, so the families below, chosen greedily by
# log s_Q among the candidates whose belief leakage out of the block is at most λ
# (their Definition 1.5), all give valid bounds, and the best is returned. Candidates:
# two rows whose two largest beliefs are on the same two columns. -Inf if none helps.
# `β` holds the beliefs on the kept edges of `s`.
function _np_lower(s::_Support, β::Vector{Float64}, maxiter::Integer)
    n = s.n
    n < 2 && return -Inf
    # The two edges of largest belief in each row (ties to the smaller column).
    e1 = zeros(Int, n)
    e2 = zeros(Int, n)
    top = Dict{Tuple{Int, Int}, Vector{Int}}()
    for i in 1:n
        f1 = f2 = 0
        for e in _rowedges(s, i)
            if f1 == 0 || β[e] > β[f1]
                f2 = f1; f1 = e
            elseif f2 == 0 || β[e] > β[f2]
                f2 = e
            end
        end
        f2 == 0 && continue
        e1[i], e2[i] = f1, f2
        push!(get!(top, minmax(s.col[f1], s.col[f2]), Int[]), i)
    end
    edge(l, r) = s.col[e1[l]] == r ? e1[l] : e2[l]        # l's edge to its top column r
    cands = Tuple{Float64, Float64, Int, Int, Int, Int}[]      # (g, leak, ℓ₁, ℓ₂, r₁, r₂)
    for key in sort!(collect(keys(top)))
        rows = top[key]
        r1, r2 = key
        for x in 1:length(rows), y in (x + 1):length(rows)
            l1, l2 = rows[x], rows[y]
            a11, a12, a21, a22 = edge(l1, r1), edge(l1, r2), edge(l2, r1), edge(l2, r2)
            lU = s.la[a11] + s.la[a22]
            lV = s.la[a12] + s.la[a21]
            (isfinite(lU) && isfinite(lV)) || continue
            g = log1p(exp(-abs(lU - lV)))
            leak = (1 - β[a11] - β[a12]) + (1 - β[a21] - β[a22]) +
                   (1 - β[a11] - β[a21]) + (1 - β[a12] - β[a22])
            push!(cands, (g, max(leak, 0.0), l1, l2, r1, r2))
        end
    end
    isempty(cands) && return -Inf
    sort!(cands; by = c -> (-c[1], c[3], c[4], c[5], c[6]))
    best = -Inf
    tried = Vector{Vector{Int}}()
    for λ in NP_LEAKAGES
        usedr = falses(n); usedc = falses(n)
        chosen = Int[]
        for (k, c) in enumerate(cands)
            _, leak, l1, l2, r1, r2 = c
            leak <= λ || continue
            (usedr[l1] || usedr[l2] || usedc[r1] || usedc[r2]) && continue
            usedr[l1] = usedr[l2] = usedc[r1] = usedc[r2] = true
            push!(chosen, k)
        end
        (isempty(chosen) || chosen in tried) && continue
        push!(tried, chosen)
        LH = copy(s.la)
        G = 0.0
        for k in chosen
            g, _, l1, l2, r1, r2 = cands[k]
            G += g
            a11, a12, a21, a22 = edge(l1, r1), edge(l1, r2), edge(l2, r1), edge(l2, r2)
            if s.la[a11] + s.la[a22] >= s.la[a12] + s.la[a21]       # keep (ℓ₁r₁, ℓ₂r₂)
                β[a12] <= β[a21] ? (LH[a12] = -Inf) : (LH[a21] = -Inf)
            else                                                   # keep (ℓ₁r₂, ℓ₂r₁)
                β[a11] <= β[a22] ? (LH[a11] = -Inf) : (LH[a22] = -Inf)
            end
            for l in (l1, l2), e in _rowedges(s, l)
                j = s.col[e]
                (j == r1 || j == r2) && continue
                LH[e] -= g
            end
        end
        sH = _support_from_entries(n, s.row, s.col, LH, s.sparse)
        sH.matched || continue
        best = max(best, G + _bethe(sH, 1e-10, maxiter, 0.5).loglower)
    end
    return best
end

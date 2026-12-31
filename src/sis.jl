# Sequential importance sampling for the permanent of a non-negative matrix: Rasmussen's
# unbiased estimator with the refinements of Elbek, Manafi, Gürdal, Yıldırım and Kaya,
# "The quick and the dead: estimating sparse-matrix permanents with adaptive work
# filtering" (arXiv:2608.15390), variant local_threshold.
#
# One trajectory matches the rows and columns of a fully indecomposable block one pair at
# a time. At each step it picks the active vertex (row or column) of least remaining
# degree, draws a partner with probability proportional to its scaled weight, and
# multiplies the trajectory's weight by entry / probability; a vertex left with no
# partner ends the trajectory with weight 0. Expanding the permanent along the chosen
# vertex shows E[X] = per (the vertex choice depends only on the history, and every edge
# whose child permanent is positive has a positive probability), so the mean of
# independent trajectories is unbiased.
#
# • The block is first scaled to doubly stochastic S (Sinkhorn); per(B) = per(S) · e^off.
# • Scaling vectors r, c (all 1 for S) are repaired after every step around the removed
#   pair (the "Local" policy, Eq. 5 of the paper: rows and columns within two steps of
#   the pair are renormalised against the old vectors, then both are replaced).
# • When the chosen pair's scaled entry S_vu r_v c_u is below SIS_DM_THRESHOLD, the
#   residual is filtered by the Dulmage–Mendelsohn decomposition: entries on no perfect
#   matching of the residual are removed, or the trajectory ends if it has none. This
#   changes no child permanent, so the estimator stays unbiased.
#
# With `proposal = :bp` the proposal comes instead from fractional belief propagation
# carried along the trajectory and repaired around each removed pair (Chen & Liu,
# "Unbiased permanent estimation via wavefront belief propagation", arXiv:2612.17129):
# see `_SISBP` below.
#
# Weights are kept as logarithms. Samples are drawn in fixed blocks of SIS_BLOCK, block b
# from stream b, and reduced in block order, so results do not depend on the number of
# threads.

# Fractional cavity belief propagation on S (Chen & Liu, eq. (4)): messages a_e (row
# side) and b_e (column side) on each edge, with t_e = 1 + S_e a_e b_e and
# f_e = t_e^(-(1-γ_e)/2),
#     a_ij = f_ij / Σ_{k≠j} S_ik b_ik f_ik,   b_ij = f_ij / Σ_{l≠i} S_lj a_lj f_lj,
# whose positive fixed points are the minimisers of a convex fractional Bethe free
# energy (their Theorem 3.2), with beliefs β_e = S_e a_e b_e / t_e. γ_e ∈ {15/16, 3/4, 1/2}
# (code 3, 1, 2) is chosen per edge from its four-cycle score (their eq. (5)). They use 1
# (code 0) where we use 15/16: with γ = 1 the messages can collapse onto one permutation,
# giving beliefs 0 and 1 far from the marginals, on matrices such as I + A with a sparse
# A < 1. The other permutations are then drawn by the defensive term alone, too rarely:
# estimates come out low, with a standard error and ess that do not show it.
struct _SISBP
    gam::Vector{UInt8}
    a0::Vector{Float64}                # root messages
    b0::Vector{Float64}
end

struct _SISGraph
    n::Int
    w::Vector{Float64}                 # entries of S, by edge
    erow::Vector{Int}
    ecol::Vector{Int}
    rptr::Vector{Int}                  # edges of row i: redge[rptr[i]:rptr[i+1]-1]
    redge::Vector{Int}
    cptr::Vector{Int}
    cedge::Vector{Int}
    offset::Float64                    # log per(B) = log per(S) + offset
    bp::Union{Nothing, _SISBP}         # belief-propagation proposals, or nothing
end

# The graph of the Sinkhorn scaling of a fully indecomposable non-negative block B, with
# the root messages for belief-propagation proposals if `bp`.
_sis_graph(B::Matrix{Float64}; bp::Bool = false) =
    _sis_graph(_nonnegative_support(B, "sinkhorn"); bp)

# The same from the support of the block (its Sinkhorn scaling, edges in row order).
function _sis_graph(s::_Support; bp::Bool = false)
    n = s.n
    logr, logc, _, _ = _sinkhorn(s, 1e-12, 10_000)
    erow = Int[]
    ecol = Int[]
    w = Float64[]
    rptr = ones(Int, n + 1)
    for i in 1:n
        for e in _rowedges(s, i)
            x = exp(s.la[e] + logr[i] + logc[s.col[e]])
            if x > 0
                push!(erow, i); push!(ecol, s.col[e]); push!(w, x)
            end
        end
        rptr[i + 1] = length(w) + 1
    end
    redge = collect(1:length(w))
    cptr = zeros(Int, n + 1)
    for e in eachindex(ecol)
        cptr[ecol[e] + 1] += 1
    end
    cptr[1] = 1
    for j in 1:n
        cptr[j + 1] += cptr[j]
    end
    cedge = Vector{Int}(undef, length(w))
    fill_ = copy(cptr)
    for e in eachindex(ecol)
        j = ecol[e]
        cedge[fill_[j]] = e
        fill_[j] += 1
    end
    g = _SISGraph(n, w, erow, ecol, rptr, redge, cptr, cedge,
                  -(sum(logr) + sum(logc)), nothing)
    bp || return g
    return _SISGraph(n, w, erow, ecol, rptr, redge, cptr, cedge, g.offset,
                     _sis_bp_root(g, _sis_gamma(g)))
end

# γ codes from the four-cycle score (Chen & Liu, §3.3): G4(e) is the probability that a
# non-backtracking walk leaving along e = (i, j) returns to it after 4 steps, each step
# from y (entered from x) to z ≠ x with probability S_yz / Σ_{z'≠x} S_yz'. It is 1 on
# an isolated 4-cycle and 0 on edges in no 4-cycle. With h = min(1, √G4): γ = 1/2 if
# h ≥ 0.75, 3/4 if h ≥ 0.25, else 15/16.
function _sis_gamma(g::_SISGraph)
    n = g.n
    R = zeros(n); C = zeros(n)
    for e in eachindex(g.w)
        R[g.erow[e]] += g.w[e]
        C[g.ecol[e]] += g.w[e]
    end
    rowval = zeros(n)                       # S_i· of the current row i, by column
    gam = zeros(UInt8, length(g.w))
    for i in 1:n
        for e in g.rptr[i]:(g.rptr[i + 1] - 1)
            rowval[g.ecol[e]] = g.w[e]
        end
        for e in g.rptr[i]:(g.rptr[i + 1] - 1)
            j = g.ecol[e]
            wij = g.w[e]
            G4 = 0.0
            for t2 in g.cptr[j]:(g.cptr[j + 1] - 1)
                e2 = g.cedge[t2]
                k = g.erow[e2]
                k == i && continue
                p1 = g.w[e2] / (C[j] - wij)
                for e3 in g.rptr[k]:(g.rptr[k + 1] - 1)
                    m = g.ecol[e3]
                    (m == j || rowval[m] == 0) && continue
                    p2 = g.w[e3] / (R[k] - g.w[e2])
                    p3 = rowval[m] / (C[m] - g.w[e3])
                    p4 = wij / (R[i] - rowval[m])
                    G4 += p1 * p2 * p3 * p4
                end
            end
            h = min(1.0, sqrt(G4))
            gam[e] = h >= 0.75 ? 0x02 : h >= 0.25 ? 0x01 : 0x03
        end
        for e in g.rptr[i]:(g.rptr[i + 1] - 1)
            rowval[g.ecol[e]] = 0.0
        end
    end
    return gam
end

# f_e = t^(-(1-γ)/2) for γ = 1, 3/4, 1/2, 15/16 (codes 0 to 3), by square roots.
@inline function _bp_f(t::Float64, c::UInt8)
    c == 0x00 && return 1.0
    q = sqrt(sqrt(t))
    c == 0x02 && return 1 / q
    q = sqrt(q)
    c == 0x01 && return 1 / q
    return 1 / sqrt(sqrt(q))
end
@inline _bp_clip(x::Float64) = clamp(x, SIS_BP_CLIP_LO, SIS_BP_CLIP_HI)

# Update the messages on the side of vertex x (row: a, column: b) from the other side's
# messages, over the active edges (`eact`, or all edges if `nothing`). Updates are
# damped geometrically, new = √(old · raw), on every edge when `rootdamp` and otherwise
# on the edges with γ < 1 (Chen & Liu, Algorithm 2). Returns the largest change (in
# log when `rootdamp`, else relative); with a work `W`, queues the far endpoint of each
# edge whose message moved by more than `tau` relative.
function _bp_relax!(a::Vector{Float64}, b::Vector{Float64}, g::_SISGraph, gam::Vector{UInt8},
                    x::Int, eact, rootdamp::Bool, tau::Float64, W)
    isrow = x <= g.n
    total = 0.0
    @inbounds for e in _sis_edges(g, x)
        (eact === nothing || eact[e]) || continue
        f = _bp_f(1 + g.w[e] * a[e] * b[e], gam[e])
        total += g.w[e] * (isrow ? b[e] : a[e]) * f
    end
    shift = 0.0
    @inbounds for e in _sis_edges(g, x)
        (eact === nothing || eact[e]) || continue
        f = _bp_f(1 + g.w[e] * a[e] * b[e], gam[e])
        T = g.w[e] * (isrow ? b[e] : a[e]) * f
        D = total - T
        raw = D > 0 ? f / D : SIS_BP_CLIP_HI
        old = isrow ? a[e] : b[e]
        new = _bp_clip(rootdamp || gam[e] != 0x00 ? sqrt(old * raw) : raw)
        isrow ? (a[e] = new) : (b[e] = new)
        d = abs(new - old) / old
        shift = max(shift, rootdamp ? abs(log(new / old)) : d)
        if W !== nothing && d > tau
            y = _sis_other(g, e, x)
            if W.act[y] && W.deg[y] >= 2 && W.mark[y] != W.stamp[]
                W.mark[y] = W.stamp[]
                push!(W.loc, y)
            end
        end
    end
    return shift
end

# Root messages: sweeps over all rows then all columns, damped, to a log change below
# SIS_BP_ROOT_TOL or the sweep cap (600, or 800 when some γ < 1; Chen & Liu, B.1).
function _sis_bp_root(g::_SISGraph, gam::Vector{UInt8})
    nE = length(g.w)
    a = ones(nE); b = ones(nE)
    cap = all(iszero, gam) ? 600 : 800
    for _ in 1:cap
        shift = 0.0
        for x in 1:2g.n
            shift = max(shift, _bp_relax!(a, b, g, gam, x, nothing, true, 0.0, nothing))
        end
        shift < SIS_BP_ROOT_TOL && break
    end
    return _SISBP(gam, a, b)
end

# The state of one trajectory, reused between trajectories. Vertices 1:n are rows and
# n+1:2n columns; `head[d + 1]` starts the doubly linked bucket of active vertices of
# degree d.
struct _SISWork
    eact::Vector{Bool}
    act::Vector{Bool}
    deg::Vector{Int}
    head::Vector{Int}
    nxt::Vector{Int}
    prv::Vector{Int}
    sc::Vector{Float64}                # scaling: rows 1:n (r), columns n+1:2n (c)
    newsc::Vector{Float64}
    mark::Vector{Int}
    lost::Vector{Int}
    loc::Vector{Int}
    chosen::Vector{Int}                # the edge matched at each step
    stamp::Base.RefValue{Int}          # marks in `mark` equal to it are current
    ne::Base.RefValue{Int}             # active edges
    a::Vector{Float64}                 # belief-propagation messages (empty without)
    b::Vector{Float64}
    tailM::Matrix{Float64}             # the exact tail (belief propagation only)
    tailE::Matrix{Int}
    tailg::Vector{Float64}
    tailc::Vector{Int}
    tailrows::Vector{Int}
    frows::Vector{Int}                 # Dulmage–Mendelsohn filtering buffers
    fcidx::Vector{Int}
    fptr::Vector{Int}
    fcol::Vector{Int}
    feid::Vector{Int}
    match::_MatchWork
end

function _SISWork(g::_SISGraph)
    nb = g.bp === nothing ? 0 : length(g.w)
    K = g.bp === nothing ? 0 : min(SIS_BP_TAIL, g.n)
    return _SISWork(Vector{Bool}(undef, length(g.w)), Vector{Bool}(undef, 2g.n),
                    zeros(Int, 2g.n), zeros(Int, g.n + 1), zeros(Int, 2g.n),
                    zeros(Int, 2g.n), ones(2g.n), ones(2g.n), zeros(Int, 2g.n),
                    Int[], Int[], zeros(Int, g.n), Ref(0), Ref(0), zeros(nb), zeros(nb),
                    zeros(K, K), zeros(Int, K, K), zeros(K == 0 ? 0 : 1 << K),
                    zeros(Int, K == 0 ? 0 : g.n), zeros(Int, K),
                    zeros(Int, g.n), zeros(Int, g.n), zeros(Int, g.n + 1),
                    zeros(Int, length(g.w)), zeros(Int, length(g.w)), _MatchWork(g.n))
end

@inline function _bucket_insert!(W::_SISWork, x::Int)
    h = W.head[W.deg[x] + 1]
    W.nxt[x] = h
    W.prv[x] = 0
    h != 0 && (W.prv[h] = x)
    W.head[W.deg[x] + 1] = x
    return nothing
end

@inline function _bucket_remove!(W::_SISWork, x::Int)
    p, q = W.prv[x], W.nxt[x]
    p != 0 ? (W.nxt[p] = q) : (W.head[W.deg[x] + 1] = q)
    q != 0 && (W.prv[q] = p)
    return nothing
end

# Deactivate edge e and lower its active endpoints' degrees; returns the new minimum
# degree bound.
@inline function _sis_drop_edge!(W::_SISWork, g::_SISGraph, e::Int, dmin::Int)
    W.eact[e] = false
    W.ne[] -= 1
    for x in (g.erow[e], g.n + g.ecol[e])
        if W.act[x]
            _bucket_remove!(W, x)
            W.deg[x] -= 1
            _bucket_insert!(W, x)
            dmin = min(dmin, W.deg[x])
        end
    end
    return dmin
end

# The active edges of vertex x (a row or a column).
@inline _sis_edges(g::_SISGraph, x::Int) =
    x <= g.n ? view(g.redge, g.rptr[x]:(g.rptr[x + 1] - 1)) :
               view(g.cedge, g.cptr[x - g.n]:(g.cptr[x - g.n + 1] - 1))
@inline _sis_other(g::_SISGraph, e::Int, x::Int) = x <= g.n ? g.n + g.ecol[e] : g.erow[e]

# One trajectory: the log of its weight (-Inf if it fails); W.chosen holds its matching.
function _sis_trajectory!(W::_SISWork, g::_SISGraph, st::NTuple{4, UInt64})
    bp = g.bp                    # read once: Julia 1.10 does not narrow a field's type
    bp === nothing || return _sis_bp_trajectory!(W, g, bp, st)
    n = g.n
    W.ne[] = length(g.w)
    fill!(W.eact, true)
    fill!(W.act, true)
    fill!(W.head, 0)
    fill!(W.sc, 1.0)
    for i in 1:n
        W.deg[i] = g.rptr[i + 1] - g.rptr[i]
        W.deg[n + i] = g.cptr[i + 1] - g.cptr[i]
    end
    for x in 1:2n
        _bucket_insert!(W, x)
    end
    dmin = 0
    logX = 0.0
    @inbounds for t in 1:n
        while W.head[dmin + 1] == 0
            dmin += 1
        end
        x = W.head[dmin + 1]
        dmin == 0 && return -Inf, st
        # Draw a partner y of x with probability ∝ S_xy · sc[y].
        total = 0.0
        for e in _sis_edges(g, x)
            W.eact[e] && (total += g.w[e] * W.sc[_sis_other(g, e, x)])
        end
        r, st = _xoshiro_next(st)
        target = _uniform01(r) * total
        acc = 0.0
        pick = 0
        for e in _sis_edges(g, x)
            if W.eact[e]
                pick = e
                acc += g.w[e] * W.sc[_sis_other(g, e, x)]
                acc > target && break
            end
        end
        y = _sis_other(g, pick, x)
        logX += log(total) - log(W.sc[y])
        v, u = g.erow[pick], n + g.ecol[pick]
        z = g.w[pick] * W.sc[v] * W.sc[u]
        W.chosen[t] = pick
        t == n && break
        # Remove the pair; the other endpoints of its edges lose a neighbour.
        _bucket_remove!(W, v)
        _bucket_remove!(W, u)
        W.act[v] = false
        W.act[u] = false
        empty!(W.lost)
        for p in (v, u), e in _sis_edges(g, p)
            if W.eact[e]
                o = _sis_other(g, e, p)
                dmin = _sis_drop_edge!(W, g, e, dmin)
                o != v && o != u && push!(W.lost, o)
            end
        end
        _sis_local_repair!(W, g)
        if z < SIS_DM_THRESHOLD
            ok, dmin = _sis_filter!(W, g, dmin)
            ok || return -Inf, st
        end
    end
    return logX, st
end

# One trajectory with belief-propagation proposals (Chen & Liu, Algorithms 1 and 2). The
# pivot is chosen as above. Its partner is drawn from
#     q = (1 - ε) p̂ + ε S_e / Σ S_e',
# p̂ ∝ S_e b_e f_e for a row pivot (S_e a_e f_e for a column), ε = SIS_BP_DEFENSIVE: the
# defensive term keeps every active edge possible whatever the messages, so the
# estimator stays unbiased. After the pair is removed (and the residual filtered when
# the pivot had a choice and q of the chosen edge was below SIS_DM_THRESHOLD), the
# messages are relaxed outward from the vertices that lost an edge, in FIFO order,
# pushing a neighbour when an edge's message moved by more than SIS_BP_TAU relative,
# until max(32, 4 · active edges) edge updates. Once at most SIS_BP_TAIL rows remain, the
# residual is finished exactly (`_sis_tail!`): fractional BP is poor on small residuals
# (on a single 4-cycle with γ = 1 its beliefs go to 0 and 1).
function _sis_bp_trajectory!(W::_SISWork, g::_SISGraph, bp::_SISBP, st::NTuple{4, UInt64})
    n = g.n
    W.ne[] = length(g.w)
    fill!(W.eact, true)
    fill!(W.act, true)
    fill!(W.head, 0)
    copyto!(W.a, bp.a0)
    copyto!(W.b, bp.b0)
    for i in 1:n
        W.deg[i] = g.rptr[i + 1] - g.rptr[i]
        W.deg[n + i] = g.cptr[i + 1] - g.cptr[i]
    end
    for x in 1:2n
        _bucket_insert!(W, x)
    end
    dmin = 0
    logX = 0.0
    ε = SIS_BP_DEFENSIVE
    @inbounds for t in 1:n
        if n - t + 1 <= SIS_BP_TAIL
            l, st = _sis_tail!(W, g, t, st)
            return logX + l, st
        end
        while W.head[dmin + 1] == 0
            dmin += 1
        end
        x = W.head[dmin + 1]
        dmin == 0 && return -Inf, st
        dpiv = dmin
        isrow = x <= n
        ptot = 0.0
        wtot = 0.0
        for e in _sis_edges(g, x)
            W.eact[e] || continue
            wtot += g.w[e]
            ptot += g.w[e] * (isrow ? W.b[e] : W.a[e]) * _bp_f(1 + g.w[e] * W.a[e] * W.b[e], bp.gam[e])
        end
        good = ptot > 0 && isfinite(ptot)
        r, st = _xoshiro_next(st)
        target = _uniform01(r)
        acc = 0.0
        pick = 0
        qpick = 0.0
        for e in _sis_edges(g, x)
            W.eact[e] || continue
            q = good ? (1 - ε) * g.w[e] * (isrow ? W.b[e] : W.a[e]) *
                        _bp_f(1 + g.w[e] * W.a[e] * W.b[e], bp.gam[e]) / ptot + ε * g.w[e] / wtot :
                       g.w[e] / wtot
            pick = e
            qpick = q
            acc += q
            acc > target && break
        end
        logX += log(g.w[pick]) - log(qpick)
        v, u = g.erow[pick], n + g.ecol[pick]
        W.chosen[t] = pick
        t == n && break
        _bucket_remove!(W, v)
        _bucket_remove!(W, u)
        W.act[v] = false
        W.act[u] = false
        empty!(W.lost)
        for p in (v, u), e in _sis_edges(g, p)
            if W.eact[e]
                o = _sis_other(g, e, p)
                dmin = _sis_drop_edge!(W, g, e, dmin)
                o != v && o != u && push!(W.lost, o)
            end
        end
        if dpiv >= 2 && qpick < SIS_DM_THRESHOLD
            ok, dmin = _sis_filter!(W, g, dmin)
            ok || return -Inf, st
        end
        _sis_bp_repair!(W, g, bp)
    end
    return logX, st
end

# The exact tail: the m = n - t + 1 active rows and columns, with
#     h[mask] = per(rows k+1..m, columns not in mask),  k = popcount(mask),
# by dynamic programming over column subsets (h[full] = 1). A completion is drawn with
# probability w(M)/per, row by row (row k+1 takes column j ∝ M[k+1, j] h[mask ∪ j]),
# so the trajectory's weight is multiplied by per exactly. Returns (log per, st).
function _sis_tail!(W::_SISWork, g::_SISGraph, t::Int, st::NTuple{4, UInt64})
    n = g.n
    m = n - t + 1
    k = 0
    @inbounds for i in 1:n
        W.act[i] && (W.tailrows[k += 1] = i)
    end
    c = 0
    @inbounds for j in 1:n
        W.act[n + j] && (W.tailc[j] = (c += 1))
    end
    M = W.tailM
    E = W.tailE
    @inbounds for a in 1:m, b in 1:m
        M[a, b] = 0.0
    end
    @inbounds for a in 1:m
        for e in _sis_edges(g, W.tailrows[a])
            W.eact[e] || continue
            b = W.tailc[g.ecol[e]]
            M[a, b] = g.w[e]
            E[a, b] = e
        end
    end
    h = W.tailg
    full = (1 << m) - 1
    @inbounds h[full + 1] = 1.0
    @inbounds for mask in (full - 1):-1:0
        r = count_ones(mask) + 1
        s = 0.0
        for b in 1:m
            (mask >> (b - 1)) & 1 == 0 && (s += M[r, b] * h[(mask | (1 << (b - 1))) + 1])
        end
        h[mask + 1] = s
    end
    P = h[1]
    P > 0 || return -Inf, st
    mask = 0
    @inbounds for r in 1:m
        x, st = _xoshiro_next(st)
        target = _uniform01(x) * h[mask + 1]
        acc = 0.0
        pick = 0
        for b in 1:m
            (mask >> (b - 1)) & 1 == 0 || continue
            v = M[r, b] * h[(mask | (1 << (b - 1))) + 1]
            v > 0 || continue
            pick = b
            acc += v
            acc > target && break
        end
        W.chosen[t + r - 1] = E[r, pick]
        mask |= 1 << (pick - 1)
    end
    return log(P), st
end

# Chen & Liu's Algorithm 2: relax the messages outward from the vertices in W.lost.
function _sis_bp_repair!(W::_SISWork, g::_SISGraph, bp::_SISBP)
    stamp = (W.stamp[] += 1)
    empty!(W.loc)
    @inbounds for x in W.lost
        if W.act[x] && W.deg[x] >= 2 && W.mark[x] != stamp
            W.mark[x] = stamp
            push!(W.loc, x)
        end
    end
    cap = max(32, 4 * W.ne[])
    relaxed = 0
    head = 1
    @inbounds while head <= length(W.loc) && relaxed < cap
        x = W.loc[head]
        head += 1
        W.mark[x] = 0
        (W.act[x] && W.deg[x] >= 2) || continue
        relaxed += W.deg[x]
        _bp_relax!(W.a, W.b, g, bp.gam, x, W.eact, false, SIS_BP_TAU, W)
    end
    return nothing
end

# The Local policy: renormalise the vertices that lost a neighbour, and those adjacent
# to them, against the scaling before the step, then replace all at once.
function _sis_local_repair!(W::_SISWork, g::_SISGraph)
    stamp = (W.stamp[] += 1)
    empty!(W.loc)
    @inbounds for x in W.lost
        if W.mark[x] != stamp
            W.mark[x] = stamp
            push!(W.loc, x)
        end
        for e in _sis_edges(g, x)
            if W.eact[e]
                y = _sis_other(g, e, x)
                if W.mark[y] != stamp
                    W.mark[y] = stamp
                    push!(W.loc, y)
                end
            end
        end
    end
    @inbounds for x in W.loc
        s = 0.0
        for e in _sis_edges(g, x)
            W.eact[e] && (s += g.w[e] * W.sc[_sis_other(g, e, x)])
        end
        W.newsc[x] = s > 0 ? 1 / s : W.sc[x]
    end
    @inbounds for x in W.loc
        W.sc[x] = W.newsc[x]
    end
    return nothing
end

# Dulmage–Mendelsohn filtering of the residual: false if it has no perfect matching,
# else every edge on no perfect matching is dropped.
function _sis_filter!(W::_SISWork, g::_SISGraph, dmin::Int)
    n = g.n
    rows = W.frows
    cidx = W.fcidx
    ptr = W.fptr
    col = W.fcol
    eid = W.feid
    k = 0
    @inbounds for i in 1:n
        W.act[i] && (rows[k += 1] = i)
    end
    c = 0
    @inbounds for j in 1:n
        cidx[j] = W.act[n + j] ? (c += 1) : 0
    end
    m = 0
    ptr[1] = 1
    @inbounds for a in 1:k
        i = rows[a]
        for t in g.rptr[i]:(g.rptr[i + 1] - 1)
            e = g.redge[t]
            if W.eact[e]
                m += 1
                col[m] = cidx[g.ecol[e]]
                eid[m] = e
            end
        end
        ptr[a + 1] = m + 1
    end
    M = W.match
    _hopcroft_karp!(M, ptr, col, k)
    @inbounds for a in 1:k
        M.rowmate[a] == 0 && return false, dmin
    end
    _tarjan_scc!(M, ptr, col, M.colmate, k)
    comp = M.comp
    colmate = M.colmate
    @inbounds for a in 1:k, t in ptr[a]:(ptr[a + 1] - 1)
        if comp[colmate[col[t]]] != comp[a]
            e = eid[t]
            dmin = _sis_drop_edge!(W, g, e, dmin)
            push!(W.lost, g.erow[e], n + g.ecol[e])          # for belief-propagation repair
        end
    end
    return true, dmin
end

# `len` trajectories from stream `b`: the largest log weight m, Σ e^(lᵢ-m), Σ e^(2(lᵢ-m)),
# the number of completed trajectories, and, if `marg` is given, Σ e^(lᵢ-m) over the
# trajectories using each edge (rescaled as m grows).
function _sis_block(g::_SISGraph, seed::UInt64, b::Int, len::Int,
                    marg::Union{Nothing, Vector{Float64}})
    W = _SISWork(g)
    st = _xoshiro_stream(seed, b)
    m = -Inf
    s1 = 0.0
    s2 = 0.0
    done = 0
    marg === nothing || fill!(marg, 0.0)
    for _ in 1:len
        l, st = _sis_trajectory!(W, g, st)
        l == -Inf && continue
        done += 1
        if l > m
            f = exp(m - l)                     # 0 when m = -Inf
            s1 *= f
            s2 *= f * f
            marg === nothing || (marg .*= f)
            m = l
        end
        x = exp(l - m)
        s1 += x
        s2 += x * x
        if marg !== nothing
            for t in 1:g.n
                marg[W.chosen[t]] += x
            end
        end
    end
    return m, s1, s2, done
end

# `N` trajectories in blocks of SIS_BLOCK, computed in waves of one block per task and
# reduced in block order. Returns the log of the mean weight for S (-Inf if no
# trajectory completed), its relative standard error, the effective sample size
# (Σw)²/Σw², the fraction of completed trajectories and, if asked, the self-normalised
# marginals of S's edges.
function _sis_estimate(g::_SISGraph, N::Int, seed::UInt64, threads::Bool, marginals::Bool)
    L = SIS_BLOCK
    nb = cld(N, L)
    blocklen(b) = b < nb ? L : N - (nb - 1) * L
    ntasks = threads ? min(Threads.nthreads(), nb) : 1
    nE = length(g.w)
    bufs = [marginals ? zeros(nE) : nothing for _ in 1:ntasks]
    res = Vector{Tuple{Float64, Float64, Float64, Int}}(undef, ntasks)
    M = -Inf
    S1 = 0.0
    S2 = 0.0
    done = 0
    marg = marginals ? zeros(nE) : nothing
    for wave in 1:ntasks:nb
        bs = wave:min(wave + ntasks - 1, nb)
        if length(bs) == 1
            res[1] = _sis_block(g, seed, wave, blocklen(wave), bufs[1])
        else
            tasks = Vector{Task}(undef, length(bs))   # a comprehension of tasks is a runtime dispatch on Julia 1.10
            for (k, b) in enumerate(bs)
                buf = bufs[k]
                tasks[k] = Threads.@spawn _sis_block(g, seed, b, blocklen(b), buf)
            end
            for k in eachindex(tasks)
                res[k] = fetch(tasks[k])::Tuple{Float64, Float64, Float64, Int}
            end
        end
        for k in eachindex(bs)                 # in block order
            m, s1, s2, d = res[k]
            done += d
            d == 0 && continue
            if m > M
                f = exp(M - m)
                S1 *= f
                S2 *= f * f
                marg === nothing || (marg .*= f)
                M = m
            end
            f = exp(m - M)
            S1 += s1 * f
            S2 += s2 * f * f
            if marg !== nothing
                buf = bufs[k]::Vector{Float64}
                for e in 1:nE
                    marg[e] += buf[e] * f
                end
            end
        end
    end
    if done == 0
        return (; logmean = -Inf, relstderr = NaN, ess = 0.0, pmatch = 0.0,
                marginals = marg)
    end
    mean1 = S1 / N
    var = max(S2 / N - mean1^2, 0.0) * N / (N - 1)
    marg === nothing || (marg ./= S1)
    return (; logmean = M + log(mean1), relstderr = sqrt(var / N) / mean1,
            ess = S1^2 / S2, pmatch = done / N, marginals = marg)
end

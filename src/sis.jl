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
# Weights are kept as logarithms. Samples are drawn in fixed blocks of SIS_BLOCK, block b
# from stream b, and reduced in block order, so results do not depend on the number of
# threads.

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
end

# The graph of the Sinkhorn scaling of a fully indecomposable non-negative block B.
function _sis_graph(B::Matrix{Float64})
    n = size(B, 1)
    sk = sinkhorn(B; tol = 1e-12, maxiter = 10_000)
    S = sk.S
    erow = Int[]
    ecol = Int[]
    w = Float64[]
    rptr = ones(Int, n + 1)
    for i in 1:n
        for j in 1:n
            if S[i, j] > 0
                push!(erow, i); push!(ecol, j); push!(w, S[i, j])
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
    return _SISGraph(n, w, erow, ecol, rptr, redge, cptr, cedge,
                     -(sum(sk.logr) + sum(sk.logc)))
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
end

_SISWork(g::_SISGraph) = _SISWork(Vector{Bool}(undef, length(g.w)), Vector{Bool}(undef, 2g.n),
                                  zeros(Int, 2g.n), zeros(Int, g.n + 1), zeros(Int, 2g.n),
                                  zeros(Int, 2g.n), ones(2g.n), ones(2g.n), zeros(Int, 2g.n),
                                  Int[], Int[], zeros(Int, g.n), Ref(0))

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
    n = g.n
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
    rows = [i for i in 1:n if W.act[i]]
    k = length(rows)
    cidx = zeros(Int, n)
    c = 0
    for j in 1:n
        W.act[n + j] && (cidx[j] = (c += 1))
    end
    ptr = ones(Int, k + 1)
    col = Int[]
    eid = Int[]
    for (a, i) in enumerate(rows)
        for e in g.redge[g.rptr[i]:(g.rptr[i + 1] - 1)]
            if W.eact[e]
                push!(col, cidx[g.ecol[e]])
                push!(eid, e)
            end
        end
        ptr[a + 1] = length(col) + 1
    end
    rowmate, colmate = _hopcroft_karp(ptr, col, k)
    any(iszero, rowmate) && return false, dmin
    comp, _ = _tarjan_scc(ptr, col, colmate, k)
    for a in 1:k, t in ptr[a]:(ptr[a + 1] - 1)
        comp[colmate[col[t]]] == comp[a] || (dmin = _sis_drop_edge!(W, g, eid[t], dmin))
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
            tasks = [Threads.@spawn _sis_block(g, seed, b, blocklen(b), bufs[k])
                     for (k, b) in enumerate(bs)]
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

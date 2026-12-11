# Tree decompositions of the bipartite graph of a matrix, for `:treewidth`
# (Cifuentes & Parrilo 2016; plan in dev/notes/tree-decomposition.md).
#
# The bipartite graph G(A) has the m rows as vertices 1:m and the n columns as vertices
# m+1:m+n, with an edge (i, m+j) for each nonzero a_ij. A greedy elimination order of G
# gives a tree decomposition: when vertex v is eliminated, its bag is v together with its
# remaining neighbours in the filled graph, and those neighbours become a clique. The
# parent of v's bag is the bag of the earliest-eliminated vertex among them. Every edge
# (a, x) lies in the bag of whichever endpoint is eliminated first.
#
# The DP (phase 2) runs on this elimination tree directly: at node v the children's
# tables are combined over bag(v), the edges assigned to v are introduced, and v is
# forgotten on the way to the parent. A state is a subset of the bag, held in a UInt64,
# so a bag holds at most TREE_MAX_BAG = 64 vertices; an elimination that would need a
# larger bag stops early and marks the decomposition infeasible.

const TREE_MAX_BAG = 64

"""
    TreeDecomposition

An elimination-order tree decomposition of the bipartite graph of an m×n matrix (rows
are vertices `1:m`, columns `m+1:m+n`).

* `order[k]`: the vertex eliminated at step `k`; node `k` of the tree belongs to it.
* `bags[k]`: that vertex followed by its later neighbours in the filled graph, sorted.
* `parent[k]`: the node of the earliest-eliminated vertex of `bags[k][2:end]`, or `0`
  for a root (one per connected component).
* `edges[k]`: the nonzeros `(i, j)` introduced at node `k`.
* `width`: `maximum(length, bags) - 1`, the width of the decomposition; when infeasible,
  `TREE_MAX_BAG` (the width is at least that).
* `cost`: the estimated DP work (see `_tree_cost_estimate`), `Inf` if some bag would
  exceed 64 vertices (then the elimination stopped early and the fields are partial).
* `heuristic`: `:min_degree` or `:min_fill`.
"""
struct TreeDecomposition
    m::Int
    n::Int
    order::Vector{Int}
    bags::Vector{Vector{Int}}
    parent::Vector{Int}
    edges::Vector{Vector{Tuple{Int, Int}}}
    width::Int
    cost::Float64
    heuristic::Symbol
end

# Adjacency of G(A) as one BitSet per vertex.
function _bipartite_adjacency(A::AbstractMatrix)
    m, n = size(A)
    adj = [BitSet() for _ in 1:(m + n)]
    @inbounds for j in 1:n, i in 1:m
        iszero(A[i, j]) && continue
        push!(adj[i], m + j)
        push!(adj[m + j], i)
    end
    return adj
end

# Number of fill edges that eliminating v would add: non-adjacent pairs among N(v).
function _fill_count(adj::Vector{BitSet}, v::Int)
    nb = adj[v]
    f = 0
    for u in nb, w in nb
        u < w || continue
        w in adj[u] || (f += 1)
    end
    return f
end

# Minimal binary min-heap of (key1, key2, vertex) for the elimination order.
function _heap_push!(h::Vector{NTuple{3, Int}}, x::NTuple{3, Int})
    push!(h, x)
    i = length(h)
    @inbounds while i > 1
        p = i >> 1
        h[p] <= x && break
        h[i] = h[p]
        i = p
    end
    @inbounds h[i] = x
    return h
end

function _heap_pop!(h::Vector{NTuple{3, Int}})
    @inbounds top = h[1]
    x = pop!(h)
    n = length(h)
    n == 0 && return top
    i = 1
    @inbounds while true
        c = 2i
        c > n && break
        (c < n && h[c + 1] < h[c]) && (c += 1)
        x <= h[c] && break
        h[i] = h[c]
        i = c
    end
    @inbounds h[i] = x
    return top
end

"""
    _eliminate(A, heuristic) -> (order, bags, feasible)

Greedy elimination of the bipartite graph of `A`. `heuristic` is `:min_degree` (pick
a vertex of fewest remaining neighbours) or `:min_fill` (fewest fill edges, ties by
degree). Ties go to the smaller vertex number. A vertex with 64 or more remaining
neighbours would give a bag of more than 64 vertices: such vertices are never scored,
and if only they remain the elimination stops with `feasible = false`. The candidates
are kept in a binary heap ordered by (key, vertex); a vertex whose key changes is pushed
again, and stale entries are skipped when popped.
"""
function _eliminate(A::AbstractMatrix, heuristic::Symbol)
    heuristic in (:min_degree, :min_fill) ||
        throw(ArgumentError("unknown elimination heuristic $heuristic"))
    minfill = heuristic === :min_fill
    adj = _bipartite_adjacency(A)
    N = length(adj)
    alive = trues(N)
    deg = [length(a) for a in adj]
    fill = minfill ? [deg[v] < TREE_MAX_BAG ? _fill_count(adj, v) : 0 for v in 1:N] : Int[]
    key(v) = minfill ? (fill[v], deg[v], v) : (deg[v], 0, v)
    heap = NTuple{3, Int}[]
    sizehint!(heap, 2N)
    for v in 1:N
        deg[v] < TREE_MAX_BAG && _heap_push!(heap, key(v))
    end
    order = Int[]
    bags = Vector{Int}[]
    sizehint!(order, N)
    for _ in 1:N
        v = 0
        while !isempty(heap)
            k = _heap_pop!(heap)
            u = k[3]
            if alive[u] && deg[u] < TREE_MAX_BAG && k == key(u)
                v = u
                break
            end
        end
        v == 0 && return order, bags, false
        nb = collect(adj[v])                   # sorted
        push!(order, v)
        push!(bags, vcat(v, nb))
        if minfill
            # A vertex w outside N[v] keeps its neighbourhood; its fill count drops by one
            # for each new edge {a, b} with a, b ∈ N(w). The neighbours are recounted below.
            for x in 1:length(nb), y in (x + 1):length(nb)
                a, b = nb[x], nb[y]
                b in adj[a] && continue
                small, big = deg[a] <= deg[b] ? (a, b) : (b, a)
                for w in adj[small]
                    (w == v || !(w in adj[big]) || deg[w] >= TREE_MAX_BAG) && continue
                    w in adj[v] && continue
                    fill[w] -= 1
                    _heap_push!(heap, key(w))
                end
            end
        end
        # Make the neighbourhood a clique and remove v.
        for u in nb
            delete!(adj[u], v)
            for w in nb
                w == u || push!(adj[u], w)
            end
            deg[u] = length(adj[u])
        end
        empty!(adj[v])
        alive[v] = false
        for u in nb
            minfill && (fill[u] = deg[u] < TREE_MAX_BAG ? _fill_count(adj, u) : 0)
            deg[u] < TREE_MAX_BAG && _heap_push!(heap, key(u))
        end
    end
    return order, bags, true
end

"""
    _tree_decomposition(A, heuristic) -> TreeDecomposition

The elimination-order tree decomposition of the bipartite graph of `A` (m×n,
1 ≤ m ≤ n) for one heuristic, with its edges assigned and its cost estimated.
"""
function _tree_decomposition(A::AbstractMatrix, heuristic::Symbol)
    m, n = size(A)
    order, bags, feasible = _eliminate(A, heuristic)
    width = isempty(bags) ? -1 : maximum(length, bags) - 1
    if !feasible
        return TreeDecomposition(m, n, order, bags, Int[], Vector{Tuple{Int, Int}}[],
                                 max(width, TREE_MAX_BAG), Inf, heuristic)
    end
    N = m + n
    pos = zeros(Int, N)
    for (k, v) in enumerate(order)
        pos[v] = k
    end
    parent = zeros(Int, N)
    for k in 1:N
        b = bags[k]
        length(b) > 1 && (parent[k] = minimum(pos[u] for u in @view b[2:end]))
    end
    edges = [Tuple{Int, Int}[] for _ in 1:N]
    @inbounds for j in 1:n, i in 1:m
        iszero(A[i, j]) && continue
        push!(edges[min(pos[i], pos[m + j])], (i, j))
    end
    td = TreeDecomposition(m, n, order, bags, parent, edges, width, 0.0, heuristic)
    return TreeDecomposition(m, n, order, bags, parent, edges, width,
                             _tree_cost_estimate(td), heuristic)
end

"""
    _tree_plan(A) -> TreeDecomposition

The cheaper (by estimated cost) of the min-degree and min-fill decompositions of the
bipartite graph of `A`.
"""
function _tree_plan(A::AbstractMatrix)
    a = _tree_decomposition(A, :min_degree)
    b = _tree_decomposition(A, :min_fill)
    return b.cost < a.cost ? b : a
end

# binomial(n, k) as a Float64, zero outside 0 ≤ k ≤ n.
_binom0(n::Int, k::Int) = (0 <= k <= n) ? _binomial_float(n, k) : 0.0

"""
    _tree_states(bag, m, square, below_rows, below_cols) -> Float64

An upper bound on the number of DP states over `bag` (vertex numbers, rows ≤ m) when
`below_rows` rows and `below_cols` columns have been forgotten under it. A state is the
set S of bag vertices already matched, and every forgotten row is matched. In the square
case every forgotten column is matched too, and each matching edge uses one row and one
column, so |S ∩ rows| − |S ∩ cols| = δ := below_cols − below_rows and there are
binomial(r + c, c + δ) such subsets for r rows and c columns in the bag (Vandermonde).
For m < n a forgotten column may stay unmatched: d = |S ∩ rows| − |S ∩ cols| equals
(forgotten columns matched) − below_rows, so −below_rows ≤ d ≤ δ, and also −c ≤ d ≤ r;
the slices binomial(r + c, c + d) over that range are summed.
"""
function _tree_states(bag::Vector{Int}, m::Int, square::Bool, below_rows::Int, below_cols::Int)
    r = count(<=(m), bag)
    c = length(bag) - r
    δ = below_cols - below_rows
    square && return _binom0(r + c, c + δ)
    s = 0.0
    for d in max(-c, -below_rows):min(r, δ)
        s += _binom0(r + c, c + d)
    end
    return s
end

"""
    _tree_cost_estimate(td) -> Float64

Estimated DP work, node by node, children before parents. A table's keys only use the
bits of its *support*: the bag vertices that a matching below can cover (the children's
supports and the other endpoints of the node's edges, minus forgotten vertices). Its
states are bounded by `_tree_states` on the support. At node k, one pass over its table
introduces its edges and forgets its vertex (states × (1 + edges)). Joining a message
into the parent's accumulator costs at most min(states(acc) × states(msg),
3^|O| · 2^(|acc ∪ msg| - |O|)), with O the bits both use (the pairs of disjoint masks),
plus one pass over the message to group it.
"""
function _tree_cost_estimate(td::TreeDecomposition)
    N = length(td.order)
    m = td.m
    square = td.m == td.n
    acc_rows = zeros(Int, N)                   # forgotten under node k so far
    acc_cols = zeros(Int, N)
    acc_states = ones(Float64, N)
    acc_supp = [Int[] for _ in 1:N]            # support of node k's accumulated table
    cost = 0.0
    for k in 1:N                               # children come before parents
        v = td.order[k]
        supp = acc_supp[k]
        cost += _tree_states(supp, m, square, acc_rows[k], acc_cols[k]) * (1 + length(td.edges[k]))
        p = td.parent[k]
        p == 0 && continue
        rows = acc_rows[k] + (v <= m)
        cols = acc_cols[k] + (v > m)
        msupp = Set(supp)
        for (i, j) in td.edges[k]
            push!(msupp, i == v ? m + j : i)
        end
        delete!(msupp, v)
        msg = sort!(collect(msupp))
        ms = _tree_states(msg, m, square, rows, cols)
        if isempty(acc_supp[p]) && acc_rows[p] == 0 && acc_cols[p] == 0 && acc_states[p] == 1.0
            cost += ms
        else
            O = length(intersect(acc_supp[p], msg))
            U = length(union(acc_supp[p], msg))
            cost += ms + min(acc_states[p] * ms, 3.0^O * 2.0^(U - O))
        end
        acc_rows[p] += rows
        acc_cols[p] += cols
        acc_supp[p] = sort!(union(acc_supp[p], msg))
        acc_states[p] = _tree_states(acc_supp[p], m, square, acc_rows[p], acc_cols[p])
    end
    return cost
end

"""
    _check_tree_decomposition(A, td) -> Bool

Whether `td` is a valid tree decomposition of the bipartite graph of `A` (used in the
tests): every vertex is in a bag, every nonzero has both endpoints in a common bag and
is assigned to such a bag exactly once, each bag's parent contains the rest of the bag,
and the bags containing any vertex form a connected subtree.
"""
function _check_tree_decomposition(A::AbstractMatrix, td::TreeDecomposition)
    m, n = size(A)
    N = m + n
    isfinite(td.cost) || return false
    sort(td.order) == 1:N || return false
    for k in 1:N
        b = td.bags[k]
        (b[1] == td.order[k] && issorted(@view b[2:end])) || return false
        p = td.parent[k]
        if p == 0
            length(b) == 1 || return false
        else
            p > k || return false
            issubset(b[2:end], td.bags[p]) || return false
        end
    end
    # Running intersection: for a vertex v, a bag containing v other than v's own node
    # must have a parent that also contains v (so the bags with v climb to v's node).
    for k in 1:N, v in td.bags[k]
        v == td.order[k] && continue
        p = td.parent[k]
        (p != 0 && v in td.bags[p]) || return false
    end
    seen = Set{Tuple{Int, Int}}()
    for k in 1:N, (i, j) in td.edges[k]
        (i in td.bags[k] && (m + j) in td.bags[k]) || return false
        (i, j) in seen && return false
        push!(seen, (i, j))
    end
    return seen == Set((i, j) for j in 1:n for i in 1:m if !iszero(A[i, j]))
end

# ------------------------------------------------------------------------ the DP
#
# Matching DP on the elimination tree (van Rooij, Bodlaender & Rossmanith 2009, in the
# setting of Cifuentes & Parrilo 2016, §4). The table of node k maps a subset S of
# bag(k), as a bit mask over the bag's positions, to the weighted number of matchings
# of the edges introduced in k's subtree that cover exactly S among the bag vertices and
# every row (and, for square A, every column) already forgotten. Only products of
# entries are added, so the DP is cancellation-free and exact over any commutative ring.

# A plan handed from `:auto`'s cost model to the run (`nothing`: none made): the tree
# decomposition of `:treewidth` or the row order of `:frontier`.
const StructuredPlan = Union{Nothing, TreeDecomposition, FrontierPlan}

# What the method selection decided, filled in by `_select_exact`/`_select_field` and
# `_consider_structured`: the structured plan for the run, and the cost of every
# candidate compared (in cost-model units, accumulator width included), in the order
# compared. `permanent` uses only `plan`; `MatrixPermanents.plan` reports `costs`.
mutable struct _Decision
    plan::StructuredPlan
    costs::Vector{Pair{Symbol, Float64}}
end
_Decision() = _Decision(nothing, Pair{Symbol, Float64}[])

"""
    _treewidth_cost(A, bound) -> (cost in units, plan or nothing)

Cost of `:treewidth` for `:auto`: the planning charge, TREE_NODE_COST per node and
TREE_COST per unit of the estimate, and the plan, so the run need not plan again. Returns `(Inf, nothing)`
without planning when more than half the entries are nonzero (the treewidth is then too
large to compete) or when the planning charge alone reaches `bound`, the cost of the
best method found so far, so cheap cases never pay for it.
"""
function _treewidth_cost(A::Matrix, bound::Float64)
    m, n = size(A)
    nz = count(!iszero, A)
    nz > length(A) ÷ 2 && return Inf, nothing
    setup = TREE_SETUP_COST * length(A) + TREE_FILL_COST * nz^2 / (m + n)
    setup >= bound && return Inf, nothing
    td = _tree_plan(A)
    isfinite(td.cost) || return Inf, nothing
    return setup + TREE_NODE_COST * (m + n) + TREE_COST * td.cost, td
end

"""
    _run_treewidth(A, threads, td = nothing) -> permanent

`method = :treewidth`: plan a tree decomposition of the bipartite graph of `A` (m×n,
m ≤ n), unless `:auto` passes the plan `td` it costed, and run the matching DP on it. Throws an `ArgumentError` when every
decomposition tried needs a bag of more than 64 vertices. Serial (`threads` is
accepted for the common interface).
"""
function _run_treewidth(A::Matrix{T}, threads::Bool,
                        plan::Union{Nothing, TreeDecomposition} = nothing) where {T}
    td = plan === nothing ? _tree_plan(A) : plan
    isfinite(td.cost) || throw(_treewidth_refusal(A))
    return _treewidth_dp(A, td, threads)
end

_treewidth_refusal(A::AbstractMatrix) =
    ArgumentError("method = :treewidth supports tree decompositions with bags of at most " *
                  "$(TREE_MAX_BAG) vertices; the elimination heuristics found none for this " *
                  "$(size(A, 1))×$(size(A, 2)) matrix (its treewidth is at least " *
                  "$(TREE_MAX_BAG - 1) or the heuristics miss it)")

# ------------------------------------------------------------------ table passes
#
# Every step of the DP is a pass over a table (keys, vals): each source entry emits
# contributions (key, value) through a sink, and the contributions to equal keys are
# added. `_tree_pass` runs a pass serially into one hash table, or, for tables of at
# least TREE_PARALLEL_STATES entries, with the bucketed scheme of the frontier DP (see
# `_frontier_layer_parallel`): chunks of sources are expanded in parallel and their
# contributions sorted stably into hash groups, which absorb them chunk by chunk. Each
# key receives its terms in the order of a serial pass, and the choice between the two
# depends only on the table size, so the result is the same for every thread count.

struct _DictSink{T}
    d::Dict{UInt64, T}
end
@inline function (s::_DictSink{T})(k::UInt64, v::T) where {T}
    s.d[k] = get(s.d, k, zero(T)) + v
    return nothing
end

# One task: contributions go straight into their hash group's table, in source order,
# which is the order in which the chunked path absorbs them.
struct _GroupSink{T}
    tables::Vector{Dict{UInt64, T}}
end
@inline function (s::_GroupSink{T})(k::UInt64, v::T) where {T}
    tab = @inbounds s.tables[_frontier_bucket(k) + 1]
    tab[k] = get(tab, k, zero(T)) + v
    return nothing
end

struct _BufSink{T}
    k::Vector{UInt64}
    v::Vector{T}
end
@inline function (s::_BufSink{T})(k::UInt64, v::T) where {T}
    push!(s.k, k)
    push!(s.v, v)
    return nothing
end

"""
    _tree_pass(expand, keys, vals, ntasks, W) -> (keys, vals)

One pass of the `:treewidth` DP: `expand(sink, key, val)` is called for every source
entry in order and emits contributions with `sink(key′, val′)`; contributions to equal
keys are added in source order. Tables smaller than TREE_PARALLEL_STATES run serially;
larger ones run on `ntasks` tasks with the work buffers `W` (a `FrontierWork`), with
the same result for every thread count.
"""
function _tree_pass(expand::F, keys::Vector{UInt64}, vals::Vector{T}, ntasks::Int,
                    W::FrontierWork{T}) where {F, T}
    S = length(keys)
    if S < TREE_PARALLEL_STATES
        d = Dict{UInt64, T}()
        sizehint!(d, S)
        sink = _DictSink{T}(d)
        @inbounds for i in 1:S
            expand(sink, keys[i], vals[i])
        end
        return _dict_vectors(d)
    end
    NB = 1 << FRONTIER_BUCKETS_LOG2
    wave = length(W.ck)
    chunk = clamp(cld(S, wave), FRONTIER_CHUNK_MIN, FRONTIER_CHUNK_MAX)
    nchunk = cld(S, chunk)
    # Fresh group tables for each pass, sized for it (reused ones would keep the capacity
    # of the largest pass so far, which clearing and gathering would pay for).
    tables = [sizehint!(Dict{UInt64, T}(), cld(S, NB)) for _ in 1:NB]
    if ntasks == 1
        sink = _GroupSink{T}(tables)
        @inbounds for i in 1:S
            expand(sink, keys[i], vals[i])
        end
        nchunk = 0                              # skip the chunked loop
    end
    c0 = 1
    while c0 <= nchunk
        nw = min(wave, nchunk - c0 + 1)
        cbase = c0 - 1
        _frontier_foreach(nw, ntasks) do x
            c = cbase + x
            _tree_chunk!(expand, W, x, keys, vals, (c - 1) * chunk + 1, min(S, c * chunk))
        end
        _frontier_foreach(NB, ntasks) do g
            tab = tables[g]
            for x in 1:nw
                sk = W.sk[x]; sv = W.sv[x]; off = W.off[x]
                @inbounds for y in off[g]:(off[g + 1] - 1)
                    k = sk[y]
                    tab[k] = get(tab, k, zero(T)) + sv[y]
                end
            end
        end
        c0 += nw
    end
    start = Vector{Int}(undef, NB + 1)
    start[1] = 1
    for g in 1:NB
        start[g + 1] = start[g] + length(tables[g])
    end
    nk = Vector{UInt64}(undef, start[NB + 1] - 1)
    nv = Vector{T}(undef, start[NB + 1] - 1)
    _frontier_foreach(NB, ntasks) do g
        y = start[g] - 1
        @inbounds for (k, v) in tables[g]
            y += 1
            nk[y] = k
            nv[y] = v
        end
    end
    return nk, nv
end

# Sources lo:hi of a large pass, expanded into slot x of W: contributions stably sorted
# by hash group (group g occupies off[g]:off[g+1]-1 of sk/sv).
function _tree_chunk!(expand::F, W::FrontierWork{T}, x::Int, keys::Vector{UInt64},
                      vals::Vector{T}, lo::Int, hi::Int) where {F, T}
    NB = 1 << FRONTIER_BUCKETS_LOG2
    ck = W.ck[x]; cv = W.cv[x]; off = W.off[x]
    empty!(ck); empty!(cv)
    sink = _BufSink{T}(ck, cv)
    @inbounds for s in lo:hi
        expand(sink, keys[s], vals[s])
    end
    nc = length(ck)
    fill!(off, 0)
    @inbounds for y in 1:nc
        off[_frontier_bucket(ck[y]) + 2] += 1
    end
    off[1] = 1
    @inbounds for g in 2:(NB + 1)
        off[g] += off[g - 1]
    end
    sk = W.sk[x]; sv = W.sv[x]
    length(sk) < nc && (resize!(sk, nc); resize!(sv, nc))
    pos = off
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

# The keys and values of a Dict, in its iteration order, in one pass.
function _dict_vectors(d::Dict{UInt64, T}) where {T}
    nk = Vector{UInt64}(undef, length(d))
    nv = Vector{T}(undef, length(d))
    y = 0
    @inbounds for (k, v) in d
        y += 1
        nk[y] = k
        nv[y] = v
    end
    return nk, nv
end

"""
    _tree_join(ka, va, kb, vb, ntasks, W) -> (keys, vals)

Join two tables over the same bag: new[s1 | s2] += a·b over pairs of disjoint masks.
Two masks can only intersect inside O, the bits used by both tables, so the smaller
table is grouped by its bits in O (entries sorted by that part, with a range per
group). For each s1 of the larger table only the groups that are submasks of O ∖ s1
are visited; when that has more submasks than the smaller table has entries, it is
scanned instead.
"""
function _tree_join(ka::Vector{UInt64}, va::Vector{T}, kb::Vector{UInt64}, vb::Vector{T},
                    ntasks::Int, W::FrontierWork{T}) where {T}
    # Group the smaller table. (Swapping by reassignment would box the variables that the
    # comprehensions below capture.)
    length(ka) < length(kb) && return _tree_join(kb, vb, ka, va, ntasks, W)
    ua = UInt64(0); ub = UInt64(0)
    for s1 in ka; ua |= s1; end
    for s2 in kb; ub |= s2; end
    O = ua & ub
    ord = sort!([(kb[t] & O, t) for t in eachindex(kb)])  # stable: ties by index
    bk = [kb[t] for (_, t) in ord]
    bv = [vb[t] for (_, t) in ord]
    groups = Dict{UInt64, UnitRange{Int}}()
    lo = 1
    for t in eachindex(bk)
        if t == length(bk) || (bk[t + 1] & O) != (bk[t] & O)
            groups[bk[t] & O] = lo:t
            lo = t + 1
        end
    end
    return _tree_pass(_JoinExpand{T}(O, bk, bv, groups), ka, va, ntasks, W)
end

# The expansion of a join: s1 with every grouped entry s2 disjoint from it.
struct _JoinExpand{T}
    O::UInt64
    bk::Vector{UInt64}
    bv::Vector{T}
    groups::Dict{UInt64, UnitRange{Int}}
end

@inline function (e::_JoinExpand{T})(sink::S, s1::UInt64, v1::T) where {T, S}
    bk = e.bk; bv = e.bv
    nb = length(bk)
    free = e.O & ~s1
    if (1 << count_ones(free)) > nb
        @inbounds for t in 1:nb
            s2 = bk[t]
            iszero(s1 & s2) && sink(s1 | s2, v1 * bv[t])
        end
        return nothing
    end
    sub = free
    while true                                  # every submask of free, free first
        @inbounds for t in get(e.groups, sub, 1:0)
            sink(s1 | bk[t], v1 * bv[t])
        end
        sub == 0 && break
        sub = (sub - 1) & free
    end
    return nothing
end

# The expansion at a node: introduce its edges and forget its vertex (bit 0), with the
# other bits re-indexed over the parent's bag (see `_treewidth_dp`).
struct _NodeExpand{T}
    shift::Vector{UInt64}
    ebit::Vector{UInt64}
    eshift::Vector{UInt64}
    evals::Vector{T}
    must::Bool
end

@inline function (e::_NodeExpand{T})(sink::S, s::UInt64, val::T) where {T, S}
    shift = e.shift
    r = s >> 1
    q = UInt64(0)
    t = 1
    @inbounds while r != 0
        isodd(r) && (q |= shift[t])
        r >>= 1
        t += 1
    end
    if isodd(s)                                 # v already matched below
        sink(q, val)
    else
        ebit = e.ebit; eshift = e.eshift; evals = e.evals
        @inbounds for t in eachindex(ebit)
            iszero(s & ebit[t]) && sink(q | eshift[t], val * evals[t])
        end
        e.must || sink(q, val)
    end
    return nothing
end

"""
    _treewidth_dp(A, td, threads = false; ntasks) -> permanent

The matching DP of `:treewidth` on a feasible `TreeDecomposition` of `A`, nodes in
elimination order (children before parents). A table maps a bit mask over the bag
(bit t for `bag[t + 1]`) to the weighted number of matchings of the edges introduced
below that cover exactly those bag vertices and every forgotten row (and, for square
`A`, column). At node k the children's messages have been joined over bag(k). Every
edge assigned to k contains its vertex v (bit 0), the endpoint eliminated first, so
one pass introduces them and forgets v: a matched v passes on; a free v is matched
along one of its edges whose other endpoint is free, or stays unmatched if allowed (a
column of a rectangular matrix). The other bits are re-indexed over the parent's bag
and the message is joined into the parent's table. A root's bag is {v}, and per(A) is
the product of the roots' values. Passes over large tables run on `ntasks` tasks
(`_tree_pass`; all threads when `threads`), with a result independent of `ntasks`.
"""
function _treewidth_dp(A::Matrix{T}, td::TreeDecomposition, threads::Bool = false;
                       ntasks::Int = threads ? Threads.nthreads() : 1) where {T}
    m, n = size(A)
    square = m == n
    N = m + n
    W = FrontierWork{T}(4 * ntasks)
    acck = Vector{Vector{UInt64}}(undef, N)    # accumulated children, once has[k]
    accv = Vector{Vector{T}}(undef, N)
    has = falses(N)
    result = one(T)
    for k in 1:N
        bag = td.bags[k]
        K, V = has[k] ? (acck[k], accv[k]) : (UInt64[0], T[one(T)])
        has[k] && (acck[k] = UInt64[]; accv[k] = T[])     # release
        v = bag[1]
        must = v <= m || square
        p = td.parent[k]
        nb = length(bag) - 1
        shift = Vector{UInt64}(undef, nb)
        if p != 0
            pbag = td.bags[p]
            rest = @view pbag[2:end]
            for t in 1:nb
                u = bag[t + 1]
                shift[t] = UInt64(1) << (u == pbag[1] ? 0 : searchsortedfirst(rest, u))
            end
        end
        E = td.edges[k]
        ebit = Vector{UInt64}(undef, length(E))        # bit of u in this bag
        eshift = Vector{UInt64}(undef, length(E))      # bit of u in the parent's bag
        evals = Vector{T}(undef, length(E))
        for (t, (i, j)) in enumerate(E)
            u = i == v ? m + j : i
            b = searchsortedfirst(@view(bag[2:end]), u)  # u = bag[b + 1]
            ebit[t] = UInt64(1) << b
            eshift[t] = p == 0 ? UInt64(0) : shift[b]
            evals[t] = A[i, j]
        end
        if p == 0
            x = zero(T)
            for (s, val) in zip(K, V)
                if isodd(s)
                    x += val
                else
                    for t in eachindex(E)
                        iszero(s & ebit[t]) && (x += val * evals[t])
                    end
                    must || (x += val)
                end
            end
            result *= x
            iszero(result) && return result
            continue
        end
        mk, mv = _tree_pass(_NodeExpand{T}(shift, ebit, eshift, evals, must), K, V, ntasks, W)
        isempty(mk) && return zero(T)
        if has[p]
            jk, jv = _tree_join(acck[p], accv[p], mk, mv, ntasks, W)
            isempty(jk) && return zero(T)
            acck[p] = jk; accv[p] = jv
        else
            acck[p] = mk; accv[p] = mv
            has[p] = true
        end
    end
    return result
end

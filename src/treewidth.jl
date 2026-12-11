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
For m < n a forgotten column may stay unmatched, so δ is only an upper bound and the
slices up to δ are summed.
"""
function _tree_states(bag::Vector{Int}, m::Int, square::Bool, below_rows::Int, below_cols::Int)
    r = count(<=(m), bag)
    c = length(bag) - r
    δ = below_cols - below_rows
    square && return _binom0(r + c, c + δ)
    s = 0.0
    for d in -r:δ
        s += _binom0(r + c, c + d)
    end
    return s
end

"""
    _tree_cost_estimate(td) -> Float64

Estimated DP work, provisional until the DP of phase 2 is measured. It follows the DP
node by node, children before parents. At node k the children's tables, each re-indexed
over bag(k), are joined one at a time into an accumulator: joining costs at most
states(accumulator) × states(child), capped by 3^|bag| (the pairs of disjoint subsets),
and the accumulator's states are bounded by `_tree_states` with the children's forgotten
vertices so far. Then the edges assigned to k are introduced (one pass over the states
per edge), and the vertex of node k is forgotten on the way to the parent.
"""
function _tree_cost_estimate(td::TreeDecomposition)
    N = length(td.order)
    square = td.m == td.n
    acc_rows = zeros(Int, N)                   # forgotten under node k so far
    acc_cols = zeros(Int, N)
    acc_states = ones(Float64, N)
    started = falses(N)                        # some child already joined
    cost = 0.0
    for k in 1:N                               # children come before parents
        bag = td.bags[k]
        s = _tree_states(bag, td.m, square, acc_rows[k], acc_cols[k])
        cost += s * (1 + length(td.edges[k]))
        p = td.parent[k]
        p == 0 && continue
        v = td.order[k]
        rows = acc_rows[k] + (v <= td.m)
        cols = acc_cols[k] + (v > td.m)
        pbag = td.bags[p]
        child = _tree_states(pbag, td.m, square, rows, cols)
        cost += started[p] ? min(acc_states[p] * child, 3.0^length(pbag)) : child
        started[p] = true
        acc_rows[p] += rows
        acc_cols[p] += cols
        acc_states[p] = _tree_states(pbag, td.m, square, acc_rows[p], acc_cols[p])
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
const PlanRef = Base.RefValue{StructuredPlan}

"""
    _treewidth_cost(A, bound) -> (cost in units, plan or nothing)

Cost of `:treewidth` for `:auto`: the planning charge plus TREE_COST per unit of the
estimate, and the plan, so the run need not plan again. Returns `(Inf, nothing)`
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
    return setup + TREE_COST * td.cost, td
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
    isfinite(td.cost) ||
        throw(ArgumentError("method = :treewidth supports tree decompositions with bags of at " *
                            "most $(TREE_MAX_BAG) vertices; the elimination heuristics found " *
                            "none for this $(size(A, 1))×$(size(A, 2)) matrix (its treewidth " *
                            "is at least $(TREE_MAX_BAG - 1) or the heuristics miss it)"))
    return _treewidth_dp(A, td)
end

# new[s1 | s2] += a·b over pairs of disjoint masks.
function _tree_join(a::Dict{UInt64, T}, b::Dict{UInt64, T}) where {T}
    out = Dict{UInt64, T}()
    sizehint!(out, max(length(a), length(b)))
    for (s1, v1) in a, (s2, v2) in b
        iszero(s1 & s2) || continue
        s = s1 | s2
        out[s] = get(out, s, zero(T)) + v1 * v2
    end
    return out
end

"""
    _treewidth_dp(A, td) -> permanent

The matching DP of `:treewidth` on a feasible `TreeDecomposition` of `A`, nodes in
elimination order (children before parents). At node k the children's tables, already
re-indexed over bag(k), have been joined (disjoint union of matched sets); the edges
assigned to k are introduced (each may stay unused or match its two free endpoints);
then the vertex of node k, at bit 0, is forgotten: a row must be matched, a column too
when A is square (for m < n both cases are merged). The rest of the mask is re-indexed
over the parent's bag and joined into the parent's accumulator. A root ends with the
empty bag, and per(A) is the product of the roots' values.
"""
function _treewidth_dp(A::Matrix{T}, td::TreeDecomposition) where {T}
    m, n = size(A)
    square = m == n
    N = m + n
    acc = Vector{Dict{UInt64, T}}(undef, N)  # accumulated children, once has[k]
    has = falses(N)
    result = one(T)
    pos = Dict{Int, Int}()                      # vertex -> bit position in the current bag
    for k in 1:N
        bag = td.bags[k]
        tab = has[k] ? acc[k] : Dict{UInt64, T}(UInt64(0) => one(T))
        empty!(pos)
        for (t, u) in enumerate(bag)
            pos[u] = t - 1
        end
        # Introduce the edges assigned to this node.
        for (i, j) in td.edges[k]
            e = (UInt64(1) << pos[i]) | (UInt64(1) << pos[m + j])
            a = A[i, j]
            nxt = copy(tab)
            for (s, val) in tab
                iszero(s & e) || continue
                s2 = s | e
                nxt[s2] = get(nxt, s2, zero(T)) + val * a
            end
            tab = nxt
        end
        # Forget the node's vertex (bit 0).
        v = bag[1]
        must = v <= m || square
        p = td.parent[k]
        if p == 0
            # A root: its bag is {v}, so the mask is 0 or 1.
            x = get(tab, UInt64(1), zero(T))
            must || (x += get(tab, UInt64(0), zero(T)))
            result *= x
            iszero(result) && return result
            continue
        end
        # Re-index bag(k)[2:end] onto the parent's bag.
        pbag = td.bags[p]
        rest = @view pbag[2:end]
        shift = Vector{UInt64}(undef, length(bag) - 1)
        for t in 1:(length(bag) - 1)
            u = bag[t + 1]
            shift[t] = UInt64(1) << (u == pbag[1] ? 0 : searchsortedfirst(rest, u))
        end
        msg = Dict{UInt64, T}()
        sizehint!(msg, length(tab))
        for (s, val) in tab
            must && !isodd(s) && continue       # an unmatched row (or square column)
            r = s >> 1
            q = UInt64(0)
            t = 1
            while r != 0
                isodd(r) && (q |= shift[t])
                r >>= 1
                t += 1
            end
            msg[q] = get(msg, q, zero(T)) + val
        end
        isempty(msg) && return zero(T)
        acc[p] = has[p] ? _tree_join(acc[p], msg) : msg
        has[p] = true
        isempty(acc[p]) && return zero(T)
    end
    return result
end

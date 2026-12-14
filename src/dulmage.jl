# Fine Dulmage–Mendelsohn decomposition of a square matrix, from its pattern of
# nonzeros alone (`iszero`), so it applies to every element type, semirings included.
#
# • A perfect matching M of the bipartite graph of nonzeros (Hopcroft–Karp, O(m√n)).
#   Without one, every term of per(A) has a zero factor: per(A) = 0 exactly.
# • The digraph on rows with an arc i → i′ whenever a[i, M(i′)] ≠ 0, i ≠ i′. An entry
#   a[i, M(i′)] lies on some perfect matching if and only if i and i′ are in the same
#   strongly connected component (Dulmage & Mendelsohn 1958): exchanging along a
#   directed cycle through the arc turns M into another perfect matching that uses the
#   entry, and an arc between components lies on no cycle. Tarjan's algorithm
#   (iterative) finds the components.
# • Ordering the components topologically makes A block triangular with the
#   components on the diagonal, so per(A) = ∏ₖ per(A[Rₖ, M(Rₖ)]); the entries outside
#   the diagonal blocks are on no perfect matching and drop out.

"""
    _support_rows(A) -> (ptr, col)

The columns of the nonzeros of each row of the square matrix `A`, in compressed form:
row `i` has the columns `col[ptr[i]:ptr[i+1]-1]`, in increasing order.
"""
function _support_rows(A::Matrix)
    n = size(A, 1)
    ptr = zeros(Int, n + 1)
    @inbounds for j in 1:n, i in 1:n
        iszero(A[i, j]) || (ptr[i + 1] += 1)
    end
    ptr[1] = 1
    for i in 1:n
        ptr[i + 1] += ptr[i]
    end
    col = Vector{Int}(undef, ptr[n + 1] - 1)
    next = ptr[1:n]
    @inbounds for j in 1:n, i in 1:n
        iszero(A[i, j]) && continue
        col[next[i]] = j
        next[i] += 1
    end
    return ptr, col
end

# Reusable buffers for `_hopcroft_karp!` and `_tarjan_scc!`, for graphs of up to `n`
# rows: results are in the first n entries of `rowmate`, `colmate` and `comp`.
struct _MatchWork
    rowmate::Vector{Int}
    colmate::Vector{Int}
    dist::Vector{Int}
    queue::Vector{Int}
    it::Vector{Int}
    stack::Vector{Int}
    index::Vector{Int}
    low::Vector{Int}
    onstack::Vector{Bool}
    comp::Vector{Int}
    call::Vector{Int}
end

_MatchWork(n::Int) = _MatchWork(zeros(Int, n), zeros(Int, n), zeros(Int, n), zeros(Int, n),
                                zeros(Int, n), sizehint!(Int[], n), zeros(Int, n),
                                zeros(Int, n), zeros(Bool, n), zeros(Int, n),
                                sizehint!(Int[], n))

function _hopcroft_karp(ptr::Vector{Int}, col::Vector{Int}, n::Int)
    M = _MatchWork(n)
    _hopcroft_karp!(M, ptr, col, n)
    return M.rowmate, M.colmate
end

"""
    _hopcroft_karp(ptr, col, n) -> (rowmate, colmate)
    _hopcroft_karp!(M::_MatchWork, ptr, col, n)

A maximum matching of the bipartite graph with rows `1:n`, columns `1:n` and the edges
in compressed row form (`_support_rows`), by Hopcroft and Karp (1973): breadth-first
layering from the free rows, then vertex-disjoint shortest augmenting paths by an
iterative depth-first search, O(m√n) in all. `rowmate[i]` is the column matched to row
`i` (0 if none), `colmate[j]` the row matched to column `j`. The in-place form leaves
them in the first `n` entries of `M.rowmate` and `M.colmate`, allocating nothing once
`M.stack` has grown.
"""
function _hopcroft_karp!(M::_MatchWork, ptr::Vector{Int}, col::Vector{Int}, n::Int)
    rowmate = M.rowmate
    colmate = M.colmate
    @inbounds for i in 1:n
        rowmate[i] = 0
        colmate[i] = 0
    end
    # Greedy start: usually matches most rows, leaving few phases.
    @inbounds for i in 1:n, t in ptr[i]:(ptr[i + 1] - 1)
        j = col[t]
        if colmate[j] == 0
            rowmate[i] = j
            colmate[j] = i
            break
        end
    end
    INF = typemax(Int)
    dist = M.dist
    queue = M.queue
    it = M.it
    stack = M.stack
    empty!(stack)
    @inbounds while true
        # Layers: free rows at distance 0; a matched row one beyond the row that reaches
        # its column. Stop at the first layer that reaches a free column.
        head = 1
        tail = 0
        for i in 1:n
            if rowmate[i] == 0
                dist[i] = 0
                queue[tail += 1] = i
            else
                dist[i] = INF
            end
        end
        limit = INF
        while head <= tail
            u = queue[head]
            head += 1
            dist[u] >= limit && continue
            for t in ptr[u]:(ptr[u + 1] - 1)
                w = colmate[col[t]]
                if w == 0
                    limit = min(limit, dist[u] + 1)
                elseif dist[w] == INF
                    dist[w] = dist[u] + 1
                    queue[tail += 1] = w
                end
            end
        end
        limit == INF && break                        # no augmenting path: maximum
        # Augmenting paths along the layers, from each free row in turn. A row whose
        # edges are exhausted is marked dead (dist = INF) and never revisited.
        for i in 1:n
            it[i] = ptr[i]
        end
        for s in 1:n
            rowmate[s] == 0 || continue
            push!(stack, s)
            while !isempty(stack)
                u = stack[end]
                if it[u] >= ptr[u + 1]
                    dist[u] = INF
                    pop!(stack)
                    continue
                end
                j = col[it[u]]
                it[u] += 1
                w = colmate[j]
                if w == 0
                    dist[u] + 1 == limit || continue
                    # Flip the path: each row on the stack takes the column it last tried.
                    for k in length(stack):-1:1
                        v = stack[k]
                        c = col[it[v] - 1]
                        rowmate[v] = c
                        colmate[c] = v
                    end
                    empty!(stack)
                elseif dist[w] == dist[u] + 1
                    push!(stack, w)
                end
            end
        end
    end
    return nothing
end

"""
    _perfect_matching(A) -> Union{Vector{Int}, Nothing}

The column matched to each row in a perfect matching of the nonzeros of the square
matrix `A` (Hopcroft–Karp), or `nothing` if there is none, in which case
``\\operatorname{per}(A) = 0`` exactly.
"""
function _perfect_matching(A::Matrix)
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError("_perfect_matching needs a square matrix"))
    ptr, col = _support_rows(A)
    rowmate, _ = _hopcroft_karp(ptr, col, n)
    return any(iszero, rowmate) ? nothing : rowmate
end

function _tarjan_scc(ptr::Vector{Int}, col::Vector{Int}, colmate::Vector{Int}, n::Int)
    M = _MatchWork(n)
    ncomp = _tarjan_scc!(M, ptr, col, colmate, n)
    return M.comp, ncomp
end

"""
    _tarjan_scc(ptr, col, colmate, n) -> (comp, ncomp)
    _tarjan_scc!(M::_MatchWork, ptr, col, colmate, n) -> ncomp

Strongly connected components of the digraph on the rows `1:n` with an arc
`v → colmate[j]` for every nonzero column `j` of row `v` (`_support_rows`), loops left
out. Tarjan (1972), iterative (an explicit call stack, so deep graphs cannot overflow
the machine stack). `comp[v]` numbers the components in the order Tarjan completes
them, which is a reverse topological order. The in-place form leaves `comp` in the first
`n` entries of `M.comp` (`colmate` may be `M.colmate`).
"""
function _tarjan_scc!(M::_MatchWork, ptr::Vector{Int}, col::Vector{Int},
                      colmate::Vector{Int}, n::Int)
    index = M.index
    low = M.low
    onstack = M.onstack
    comp = M.comp
    it = M.it
    S = M.stack
    call = M.call
    empty!(S)
    empty!(call)
    @inbounds for v in 1:n
        index[v] = 0
        low[v] = 0
        onstack[v] = false
        comp[v] = 0
    end
    counter = 0
    ncomp = 0
    @inbounds for s in 1:n
        index[s] == 0 || continue
        counter += 1
        index[s] = low[s] = counter
        it[s] = ptr[s]
        push!(S, s)
        onstack[s] = true
        push!(call, s)
        while !isempty(call)
            v = call[end]
            if it[v] < ptr[v + 1]
                w = colmate[col[it[v]]]               # arc v → w: a[v, M(w)] ≠ 0
                it[v] += 1
                w == v && continue
                if index[w] == 0
                    counter += 1
                    index[w] = low[w] = counter
                    it[w] = ptr[w]
                    push!(S, w)
                    onstack[w] = true
                    push!(call, w)
                elseif onstack[w]
                    low[v] = min(low[v], index[w])
                end
            else
                pop!(call)
                if low[v] == index[v]
                    ncomp += 1
                    while true
                        x = pop!(S)
                        onstack[x] = false
                        comp[x] = ncomp
                        x == v && break
                    end
                end
                isempty(call) || (low[call[end]] = min(low[call[end]], low[v]))
            end
        end
    end
    return ncomp
end

"""
    _fine_decomposition(A) -> NamedTuple

The fine Dulmage–Mendelsohn decomposition of the square matrix `A`, from its nonzeros:

* `matched`: whether a perfect matching exists. If not, ``\\operatorname{per}(A) = 0``,
  and `hall_rows`, `hall_cols` give a witness of Hall's condition failing: rows whose
  nonzeros all lie in `hall_cols`, one column fewer than there are rows.
* `blocks`: the fully indecomposable diagonal blocks `(rows, cols)` (each sorted),
  ordered by their smallest row; ``\\operatorname{per}(A)`` is the product of their
  permanents. Empty when `matched` is false.
* `removed`: the number of nonzeros outside every block, which lie on no perfect
  matching.
"""
function _fine_decomposition(A::Matrix)
    n = size(A, 1)
    size(A, 2) == n || throw(ArgumentError("_fine_decomposition needs a square matrix"))
    ptr, col = _support_rows(A)
    return _fine_decomposition(ptr, col, n)
end

# The same from the nonzeros in compressed row form (`_support_rows`).
function _fine_decomposition(ptr::Vector{Int}, col::Vector{Int}, n::Int)
    rowmate, colmate = _hopcroft_karp(ptr, col, n)
    blocks = Tuple{Vector{Int}, Vector{Int}}[]
    free = findfirst(iszero, rowmate)
    if free !== nothing
        hr, hc = _hall_witness(ptr, col, colmate, free, n)
        return (matched = false, blocks = blocks, removed = 0, hall_rows = hr, hall_cols = hc)
    end
    comp, ncomp = _tarjan_scc(ptr, col, colmate, n)
    rows = [Int[] for _ in 1:ncomp]
    for i in 1:n
        push!(rows[comp[i]], i)                       # increasing within each block
    end
    sort!(rows; by = first)
    for r in rows
        push!(blocks, (r, sort!(rowmate[r])))
    end
    removed = 0
    @inbounds for i in 1:n, t in ptr[i]:(ptr[i + 1] - 1)
        comp[colmate[col[t]]] == comp[i] || (removed += 1)
    end
    return (matched = true, blocks = blocks, removed = removed, hall_rows = Int[], hall_cols = Int[])
end

# Rows reachable from the free row `r0` by alternating paths (any nonzero to a column,
# then the matching edge back to a row), and the columns reached. With a maximum
# matching every reached column is matched (else the path would augment), and its mate
# is reached too, so the columns number one fewer than the rows, and these rows have no
# nonzero outside them: a violation of Hall's condition.
function _hall_witness(ptr, col, colmate, r0::Int, n::Int)
    seenr = falses(n)
    seenc = falses(n)
    queue = [r0]
    seenr[r0] = true
    head = 1
    @inbounds while head <= length(queue)
        u = queue[head]
        head += 1
        for t in ptr[u]:(ptr[u + 1] - 1)
            j = col[t]
            seenc[j] && continue
            seenc[j] = true
            w = colmate[j]
            if w != 0 && !seenr[w]
                seenr[w] = true
                push!(queue, w)
            end
        end
    end
    return findall(seenr), findall(seenc)
end

# A short description of a list of indices for messages: all of them up to 8, else the
# first 6 and the count.
function _index_list(v::Vector{Int})
    length(v) <= 8 && return join(v, ", ")
    return string(join(v[1:6], ", "), ", … (", length(v), " in all)")
end

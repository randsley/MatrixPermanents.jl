# `MatrixPermanents.plan`: what `permanent` would do with a matrix, without computing it.
#
# It follows the same steps as `permanent` on the CPU (orientation, empty matrices, block
# decomposition, the small-matrix Glynn kernel, rationals scaled to integers, the
# accumulator of the exact pipeline) and calls the same selection functions
# (`_select_exact`, `_select_field`, `_exact_arithmetic`), so it reports the decision
# that `permanent` makes, not a separate model of it.

# The `structure` field of a PermanentPlan.
const _PlanStructure = NamedTuple{(:nnz, :distinct_columns, :distinct_rows, :frontier_width, :treewidth),
                                  Tuple{Int, Int, Int, Union{Int, Nothing}, Union{Int, Nothing}}}

"""
    PermanentPlan

What [`MatrixPermanents.plan`](@ref) found for a matrix. Fields:

* `size`, `element_type`: the matrix as given; `result_type`: the type `permanent`
  returns (an integer result that does not fit throws an `OverflowError`).
* `transposed`: `true` for ``m > n``, where ``A^{\\mathsf T}`` is used.
* `method`: the method `permanent` uses: `:blocks` for a block decomposition, whose
  parts are in `blocks`, and `:none` when no computation is needed (see `note`).
* `arithmetic`: what the computation runs in, e.g. `"Int64 (wrapping)"`,
  `"multi-modular (8 primes)"`, `"BigInt"`, `"Float64"`.
* `cost`: the cost-model estimate for that method, in units of about one element update
  of the Gray-code loop; `NaN` where not modelled. One unit is about 75 ps on one core
  of an Apple M1, so `cost * 7.5e-11` is a rough time in seconds there: measured times are
  within about 0.8–5× of it (the structured methods are the less accurate). Other
  processors differ in speed per unit (an x86-64 laptop: the same for `Float64`, up to
  1.8× slower for exact integers), not in which method is cheapest.
* `compared`: for `method = :auto`, every candidate the cost model compared, in order,
  with its cost (`Inf`: not applicable, or not planned because it could not win).
* `structure`: `nnz`; `distinct_columns` and `distinct_rows`; and for sparse matrices
  (at most half the entries nonzero) `frontier_width`, the most columns open at once in
  the row order `:frontier` would use, and `treewidth`, the width of the tree
  decomposition `:treewidth` would use (an upper bound on the treewidth of the
  bipartite graph of nonzeros). Each is `nothing` where not computed or beyond the
  methods' 64-column and 64-vertex limits.
* `decomposition`: for a square matrix with a zero entry under `method = :auto`, the
  fine Dulmage–Mendelsohn decomposition `permanent` uses:
  `perfect_matching` (whether the nonzeros contain one; if not, the permanent is 0 and
  `note` names rows that violate Hall's condition), `block_sizes` (the sizes of the
  fully indecomposable diagonal blocks, in the order of `blocks`; one block means the
  matrix does not split) and `removed` (nonzeros outside the blocks, which lie on no
  perfect matching and do not contribute). `nothing` where not computed.
* `blocks`: for `method === :blocks`, the plans of the blocks: the diagonal blocks of
  the fine decomposition for a square matrix, the connected components otherwise.
* `note`: an explanation, where one is useful.
* `regime`, `mu`: what [`permanent_estimate`](@ref) with `method = :auto` does:
  `:exact` when `cost` is at most its default `maxwork` (``10^{10}``), else `:dominant`
  when Mann's walk estimator applies (the dominance factor `mu` is at least 1.25), else
  `:general`; for a block plan, the hardest of its blocks. `mu` is
  ``1 / \\max_u \\sum_{v \\ne \\pi(u)} |a_{uv}| / |a_{u\\pi(u)}|`` for the better of
  ``A`` and ``A^{\\mathsf T}``, with ``\\pi(u)`` the column of the largest entry of row
  ``u`` (`0.0` when those columns are not a permutation; `NaN` where not computed).
"""
struct PermanentPlan
    size::Tuple{Int, Int}
    element_type::Type
    result_type::Type
    transposed::Bool
    method::Symbol
    arithmetic::String
    cost::Float64
    compared::Vector{Pair{Symbol, Float64}}
    structure::_PlanStructure
    blocks::Vector{PermanentPlan}
    note::String
    decomposition::Union{Nothing, NamedTuple{(:perfect_matching, :block_sizes, :removed),
                                             Tuple{Bool, Vector{Int}, Int}}}
    regime::Symbol
    mu::Float64
end

"""
    MatrixPermanents.plan(A; method = :auto) -> PermanentPlan
    MatrixPermanents.plan(::Type{T}, A; method = :auto)

What `permanent(A; method)` would do, without computing the permanent: the method
(`:auto`'s choice, or the one given), the arithmetic, the result type, the estimated
cost and a rough time, the candidates compared, and the structure found (blocks,
distinct columns and rows, frontier width, treewidth). It runs the same selection as
`permanent`, so the planned method is the one `permanent` uses. It throws the same
`ArgumentError`s as `permanent` for an unknown method, a method the element type does
not support, a dense method beyond 62 columns, and `:frontier` or `:treewidth` on a
matrix beyond their limits; the term and state limits of an explicit `:multiset` or
`:multiset_dp` are checked only by `permanent`. It plans for the CPU: with a `backend`,
`:auto` chooses between `:glynn` and `:multiset` only.

The second form plans for the matrix converted to `T`, as `permanent(T, A)` does. See
[`PermanentPlan`](@ref MatrixPermanents.PermanentPlan) for the fields.

```jldoctest
julia> band = [abs(i - j) <= 1 ? 1 : 0 for i in 1:200, j in 1:200];   # tridiagonal

julia> p = MatrixPermanents.plan(BigInt, band);

julia> p.method, p.structure.frontier_width
(:frontier, 3)

julia> MatrixPermanents.plan(ones(Int, 21, 21)).method        # all columns equal
:multiset

julia> MatrixPermanents.plan(rand(20, 20)).method
:glynn
```

A square matrix with zeros is split into its fully indecomposable blocks; here
``I + 2A`` for the directed path 1 → 2 → 3, which has no cycle:

```jldoctest
julia> A = [1 2 0; 0 1 2; 0 0 1];

julia> MatrixPermanents.plan(A).decomposition
(perfect_matching = true, block_sizes = [1, 1, 1], removed = 2)

julia> permanent(A)
1

julia> MatrixPermanents.plan([1 1 0; 1 0 0; 1 0 0]).note
"no perfect matching: the permanent is 0 (Hall's condition fails: rows 2, 3 have their nonzeros in only 1 column 1)"
```
"""
function plan(A::AbstractMatrix; method::Symbol = :auto)
    _check_method(method)
    B = _dense_wide(A)
    return _plan(B, method, size(A), _concrete_eltype(A), size(A, 1) > size(A, 2))
end

plan(::Type{T}, A::AbstractMatrix; kwargs...) where {T <: Number} =
    plan(_convert_entries(T, A); kwargs...)

const _NO_PAIRS = Pair{Symbol, Float64}[]

# The fields every plan of `A` shares; `method`, `arithmetic`, `cost`, `compared`,
# `blocks` and `note` vary.
_make_plan(A, sz, S, tr, method, arith, cost, compared, blocks, note, dec = nothing) =
    PermanentPlan(sz, S, _result_type(eltype(A)), tr, method, arith, cost, compared,
                  _plan_structure(A), blocks, note, dec, _plan_regime(A, method, cost, blocks)...)

# What `permanent_estimate(A; method = :auto)` does with a plan's matrix: `:exact` if
# the cost is within ESTIMATE_MAX_WORK, else `:dominant` if the walk estimator applies
# (μ ≥ WALK_MU_MIN), else `:general`; for a block plan, the hardest of its blocks, and
# μ the smallest among the dominant blocks.
function _plan_regime(A, method::Symbol, cost::Float64, blocks::Vector{PermanentPlan})
    if !isempty(blocks)
        rs = [b.regime for b in blocks]
        reg = :general in rs ? :general : :dominant in rs ? :dominant : :exact
        mus = [b.mu for b in blocks if b.regime === :dominant]
        return reg, isempty(mus) ? NaN : minimum(mus)
    end
    μ = _plan_mu(A)
    (method === :none || (!isnan(cost) && cost <= ESTIMATE_MAX_WORK)) && return :exact, μ
    return (μ >= WALK_MU_MIN ? :dominant : :general), μ
end

_plan_mu(A::Matrix{<:Union{Real, Complex}}) =
    size(A, 1) == size(A, 2) >= 2 ? first(_best_dominance(A)) : NaN
_plan_mu(A) = NaN

# As `_permanent`: empty matrices, then the structural decomposition of `:auto` (fine
# Dulmage–Mendelsohn for square matrices, connected components otherwise).
function _plan(A::Matrix, method::Symbol, sz = size(A), S = eltype(A), tr = false)
    isempty(A) && return _make_plan(A, sz, S, tr, :none, "", 0.0, _NO_PAIRS, PermanentPlan[],
                                    "empty matrix: the permanent is 1")
    if method === :auto && size(A, 1) == size(A, 2) >= 2 && any(iszero, A)
        dm = _fine_decomposition(A)
        if !dm.matched
            dec = (perfect_matching = false, block_sizes = Int[], removed = 0)
            r, c = dm.hall_rows, dm.hall_cols
            return _make_plan(A, sz, S, tr, :none, "", 0.0, _NO_PAIRS, PermanentPlan[],
                              "no perfect matching: the permanent is 0 (Hall's condition " *
                              "fails: " * (length(r) == 1 ? "row " : "rows ") * _index_list(r) *
                              (isempty(c) ? " is zero)" :
                               " have their nonzeros in only $(length(c)) column" *
                               (length(c) == 1 ? " " : "s ") * _index_list(c) * ")"), dec)
        end
        dec = (perfect_matching = true, block_sizes = [length(r) for (r, _) in dm.blocks],
               removed = dm.removed)
        if length(dm.blocks) > 1
            blocks = [_plan_block(A[r, c]) for (r, c) in dm.blocks]
            cost = sum(b.cost for b in blocks)
            k = length(blocks)
            note = "$k fully indecomposable blocks (fine Dulmage–Mendelsohn); the " *
                   "permanent is the product of theirs" *
                   (dm.removed == 0 ? "" :
                    "; $(dm.removed) nonzero$(dm.removed == 1 ? " lies" : "s lie") on no " *
                    "perfect matching and drop$(dm.removed == 1 ? "s" : "") out")
            return _make_plan(A, sz, S, tr, :blocks, "", cost, _NO_PAIRS, blocks, note, dec)
        end
        p = _plan_dispatch(A, method, sz, S, tr)
        return PermanentPlan(p.size, p.element_type, p.result_type, p.transposed, p.method,
                             p.arithmetic, p.cost, p.compared, p.structure, p.blocks, p.note, dec,
                             p.regime, p.mu)
    end
    if method === :auto && size(A, 1) >= 4 && size(A, 1) != size(A, 2) && any(iszero, A)
        comps = _components(A)
        if length(comps) > 1
            if any(rc -> length(rc[1]) > length(rc[2]), comps)
                return _make_plan(A, sz, S, tr, :none, "", 0.0, _NO_PAIRS, PermanentPlan[],
                                  "a connected component has more rows than columns: " *
                                  "the permanent is 0")
            end
            blocks = [_plan_block(A[r, c]) for (r, c) in comps]
            cost = sum(b.cost for b in blocks)
            return _make_plan(A, sz, S, tr, :blocks, "", cost, _NO_PAIRS, blocks,
                              "$(length(blocks)) connected components; the permanent is " *
                              "the product of theirs")
        end
    end
    return _plan_dispatch(A, method, sz, S, tr)
end

# A block of a decomposition, which `_permanent_blocks` computes by `_dispatch` with
# `:auto`: no further decomposition and no small-matrix Glynn kernel.
_plan_block(A::Matrix) = _plan_dispatch(A, :auto, size(A), eltype(A), false, false)

_plan_dispatch(A::Matrix{<:Union{Integer, Complex{<:Integer}}}, method, sz, S, tr, small = true) =
    _plan_exact(A, A, method, sz, S, tr, "")
function _plan_dispatch(A::Matrix{<:Rational}, method, sz, S, tr, small = true)
    Z, _ = _rational_to_integer(A)
    return _plan_exact(Z, A, method, sz, S, tr,
                       "rows scaled to integers by the lcm of their denominators")
end
_plan_dispatch(A::Matrix, method, sz, S, tr, small = true) = _plan_field(A, method, sz, S, tr, small)

# As `_permanent_exact` on the CPU, for the integer matrix Z (A itself, or a rational A
# scaled to integers).
function _plan_exact(Z::Matrix{T}, A::Matrix, method::Symbol, sz, S, tr, note) where {T}
    m, n = size(Z)
    lB = _log2_magnitude_bound(Z)
    lB == -Inf && return _make_plan(A, sz, S, tr, :none, "", 0.0, _NO_PAIRS, PermanentPlan[],
                                    "a row or column is zero: the permanent is 0")
    K = _mod_prime_count(lB)
    method === :dft && return _make_plan(A, sz, S, tr, :dft, "modular (DFT formula)", NaN,
                                         _NO_PAIRS, PermanentPlan[], note)
    dec = _Decision()
    alg, k, bits = _select_exact(method, Z, exp2(lB), K, dec)
    arith = _exact_arithmetic(alg, bits, K)
    word(W) = T <: Complex ? "Complex{$W}" : "$W"
    descr = arith === :int64 ? word(Int64) * " (wrapping)" :
            arith === :int128 ? word(Int128) * " (wrapping)" :
            arith === :modular ? "multi-modular ($K primes)" : word(BigInt)
    if method === :auto
        cost = _chosen_cost(dec, alg)
    else
        b0 = _required_width(exp2(lB), 0)
        split = bits == 128 && _lane_layout(Z) !== nothing
        cost = _explicit_cost(Z, alg, false, a -> _structured_width_cost(a, b0, K),
                              _width_cost(bits, split, K))
    end
    return _make_plan(A, sz, S, tr, alg, descr, cost, method === :auto ? dec.costs : _NO_PAIRS,
                      PermanentPlan[], note)
end

# As `_permanent_field`.
function _plan_field(A::Matrix{T}, method::Symbol, sz, S, tr, small::Bool = true) where {T}
    m, n = size(A)
    C = _compute_type(T)
    halving = _halving_usable(C, m, n)
    Ac = C === T ? A : convert(Matrix{C}, A)
    if small && (method === :auto || method === :glynn) && m == n &&
       SMALL_GLYNN_MIN_N <= n <= SMALL_GLYNN_MAX_N && C <: Union{Float64, ComplexF64}
        return _make_plan(A, sz, S, tr, :glynn, string(C), _base_cost(:glynn, m, n, true),
                          _NO_PAIRS, PermanentPlan[],
                          "small square matrix: single-allocation Glynn kernel")
    end
    dec = _Decision()
    alg = _select_field(method, Ac, halving, T, dec)
    cost = method === :auto ? _chosen_cost(dec, alg) :
           _explicit_cost(Ac, alg, halving, _ -> 1.0, 1.0)
    return _make_plan(A, sz, S, tr, alg, string(C), cost,
                      method === :auto ? dec.costs : _NO_PAIRS, PermanentPlan[], "")
end

# The cost recorded for the chosen method (the cheapest entry under that name).
function _chosen_cost(dec::_Decision, alg::Symbol)
    c = Inf
    for (a, x) in dec.costs
        a === alg && (c = min(c, x))
    end
    return isfinite(c) ? c : NaN
end

# The cost of a method given explicitly, by the same estimates `:auto` uses: `wcost` is
# the accumulator factor of the structured methods, `dense_w` that of the dense ones,
# and `halving` whether the multiset series runs in its Glynn form.
function _explicit_cost(A::Matrix, alg::Symbol, halving::Bool, wcost, dense_w::Float64)
    m, n = size(A)
    c = if alg in (:naive, :ryser, :glynn)
        _base_cost(alg, m, n, halving) * dense_w
    elseif alg === :multiset
        _multiset_cost(A, halving) * wcost(alg)
    elseif alg === :multiset_dp
        _multiset_dp_cost(A)
    elseif alg === :frontier
        isfinite(_frontier_plan(A).cost) || throw(_frontier_refusal())
        _frontier_cost(A)[1] * wcost(alg)
    elseif alg === :treewidth
        isfinite(_tree_plan(A).cost) || throw(_treewidth_refusal(A))
        _treewidth_cost(A, Inf)[1] * wcost(alg)
    else
        NaN
    end
    return isfinite(c) ? c : NaN
end

# Built with its declared type: on Julia 1.10, the literal NamedTuple with `nothing` or
# an Int in the last two fields was inferred only as a UnionAll, and constructing the
# plan from it was a runtime dispatch.
function _plan_structure(A::Matrix)
    isempty(A) && return _PlanStructure((0, 0, 0, nothing, nothing))
    nz = count(!iszero, A)
    fw::Union{Int, Nothing} = nothing
    tw::Union{Int, Nothing} = nothing
    if nz <= length(A) ÷ 2
        fp = _frontier_plan(A)
        isfinite(fp.cost) && (fw = _frontier_width(A, fp))
        td = _tree_plan(A)
        isfinite(td.cost) && (tw = td.width)
    end
    return _PlanStructure((nz, length(_class_sizes(A, 2)), length(_class_sizes(A, 1)), fw, tw))
end

# Most columns open at once when the rows are expanded in the plan's order.
function _frontier_width(A::Matrix, fp::FrontierPlan)
    rows, cols = _nz_lists(A)
    R, C = fp.transpose ? (cols, rows) : (rows, cols)
    n = length(C)
    firstpos = zeros(Int, n)
    lastpos = zeros(Int, n)
    for (t, i) in enumerate(fp.order), j in R[i]
        firstpos[j] == 0 && (firstpos[j] = t)
        lastpos[j] = t
    end
    delta = zeros(Int, length(R) + 1)
    for j in 1:n
        firstpos[j] == 0 && continue
        delta[firstpos[j]] += 1
        delta[lastpos[j] + 1] -= 1
    end
    w = 0
    f = 0
    for d in delta
        f += d
        w = max(w, f)
    end
    return w
end

# ------------------------------------------------------------------ display

const _UNIT_SECONDS = 7.5e-11

function _fmt_time(s::Float64)
    s < 1e-3 && return string(_sig(s * 1e6, 2), " µs")
    s < 1 && return string(_sig(s * 1e3, 2), " ms")
    s < 3600 && return string(_sig(s, 2), " s")
    s < 3.2e7 && return string(_sig(s / 3600, 2), " hours")
    return string(_sig(s / 3.156e7, 2), " years")
end

_fmt_cost(c::Float64) = isnan(c) ? "?" : isinf(c) ? "Inf" : _sig(c, 3)

# `x` to `d` significant digits, without a trailing ".0" (330.0 → "330").
function _sig(x::Float64, d::Int)
    r = round(x; sigdigits = d)
    return 1 <= abs(r) < 1e6 && isinteger(r) ? string(Int(r)) : string(r)
end

function _plan_lines!(lines::Vector{String}, p::PermanentPlan, indent::String, head::String)
    m, n = p.size
    push!(lines, string(indent, head, "PermanentPlan for a $m×$n matrix of $(p.element_type)",
                        p.transposed ? " (more rows than columns: the transpose is used)" : ""))
    field(name, value) = push!(lines, string(indent, "  ", rpad(name, 12), value))
    field("method", p.method === :none ? "none" : repr(p.method))
    isempty(p.note) || field("", p.note)
    p.method === :none || p.method === :blocks || field("arithmetic", p.arithmetic)
    field("result", string(p.result_type))
    if p.method !== :none
        field("cost", isnan(p.cost) ? "not modelled" :
                      string(_fmt_cost(p.cost), " units (roughly ",
                             _fmt_time(p.cost * _UNIT_SECONDS), " on one thread)"))
        isempty(p.compared) ||
            field("compared", join(("$a $(_fmt_cost(c))" for (a, c) in p.compared), ", "))
    end
    s = p.structure
    if s.nnz > 0
        parts = ["nonzeros $(s.nnz)", "distinct columns $(s.distinct_columns)",
                 "distinct rows $(s.distinct_rows)"]
        s.frontier_width === nothing || push!(parts, "frontier width $(s.frontier_width)")
        s.treewidth === nothing || push!(parts, "treewidth ≤ $(s.treewidth)")
        field("structure", join(parts, ", "))
    end
    d = p.decomposition
    if d !== nothing
        field("structural", !d.perfect_matching ? "no perfect matching" :
              string("perfect matching found; ", length(d.block_sizes),
                     length(d.block_sizes) == 1 ? " block" : " blocks",
                     length(d.block_sizes) == 1 ? "" :
                     string(" of sizes ", _block_size_summary(d.block_sizes)),
                     "; ", d.removed, d.removed == 1 ? " entry" : " entries",
                     " on no perfect matching"))
    end
    field("estimate", string("regime ", p.regime,
                             isnan(p.mu) ? "" : string(", μ = ", _sig(p.mu, 4))))
    for (k, b) in enumerate(p.blocks)
        _plan_lines!(lines, b, indent * "  ", "block $k: ")
    end
    return lines
end

# Block sizes, run-length compressed when long: "3, 1, 1" or "1 (×40), 5, 2 (×3)".
function _block_size_summary(v::Vector{Int})
    length(v) <= 8 && return join(v, ", ")
    parts = String[]
    k = 1
    while k <= length(v)
        l = k
        while l < length(v) && v[l + 1] == v[k]
            l += 1
        end
        push!(parts, l == k ? string(v[k]) : string(v[k], " (×", l - k + 1, ")"))
        k = l + 1
    end
    return join(parts, ", ")
end

Base.show(io::IO, ::MIME"text/plain", p::PermanentPlan) =
    print(io, join(_plan_lines!(String[], p, "", ""), '\n'))

Base.show(io::IO, p::PermanentPlan) =
    print(io, "PermanentPlan(", p.size[1], "×", p.size[2], ", ", repr(p.method), ")")

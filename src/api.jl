"""
    permanent(A::AbstractMatrix; method = :auto, threads = true, backend = nothing)
    permanent(::Type{T}, A::AbstractMatrix; kwargs...)

The permanent of the m×n matrix `A`,

```math
\\operatorname{per}(A) = \\sum_{\\sigma : [m] \\hookrightarrow [n]} \\prod_{i=1}^{m} a_{i,\\sigma(i)}
\\qquad (m \\le n),
```

the sum over all injective maps from rows to columns. For square matrices this is the sum
over all permutations. For ``m > n``, ``\\operatorname{per}(A) = \\operatorname{per}(A^{\\mathsf T})``.
An empty matrix (``0 × n`` or ``m × 0``) has permanent 1. The second form converts the
entries of `A` to `T` first, e.g. `permanent(BigInt, A)`.

# Methods

| `method` | formula | terms | requires |
|:---------|:--------|:------|:---------|
| `:naive` | definition, depth-first row expansion | ``\\sum_{i\\le m} n!/(n-i)!`` | — |
| `:ryser` | Ryser (1963), Gray-code order | ``2^n`` | ring operations only |
|          | Nijenhuis–Wilf (1978) halved form (square, exact halving) | ``2^{n-1}`` | exact ``x/2`` |
| `:glynn` | Glynn (2010) / Balasubramanian–Bax–Franklin–Glynn, Gray-code order | ``2^{n-1}`` | exact ``x/2``, or integers |
| `:dft`   | Fonollosa (2026) discrete-Fourier formula, modulo primes ``p \\equiv 1 \\pmod{2^n}`` | ``2^n`` | exact inputs (cross-check) |
| `:multiset` | Ryser/Glynn over classes of repeated columns (or rows) | ``\\prod_k (\\mu_k+1)`` | ring operations only |
| `:multiset_dp` | row expansion over used-column counts per class; no cancellation | ``K\\prod_k (\\min(\\mu_k,m)+1)`` | ring operations only |
| `:frontier` | row expansion memoised on the used open columns (sparse, banded) | ``\\lesssim m\\,2^{f}`` | ring operations only |
| `:treewidth` | matching DP on a tree decomposition of the bipartite graph of nonzeros | ``\\lesssim (m+n)\\,3^{\\omega}`` | ring operations only |
| `:auto`  | block decomposition, then the cheapest method by a calibrated cost model | | |

Each Gray-code step updates the m running row sums with one column and forms their
product, in O(m) work and with no allocation. Square formulas:

```math
\\operatorname{per}(A) = (-1)^n \\sum_{S\\subseteq[n]} (-1)^{|S|} \\prod_{i=1}^n \\sum_{j\\in S} a_{ij}
\\quad\\text{(Ryser)},
```

```math
\\operatorname{per}(A) = \\frac{1}{2^{n-1}} \\sum_{\\delta\\in\\{\\pm1\\}^n,\\ \\delta_n=1}
\\Bigl(\\prod_{k}\\delta_k\\Bigr) \\prod_{i=1}^n \\sum_{j=1}^n \\delta_j a_{ij}
\\quad\\text{(Glynn)}.
```

Rectangular matrices (``m < n``) use Ryser's rectangular formula

```math
\\operatorname{per}(A) = \\sum_{S\\subseteq[n],\\,|S|\\le m} (-1)^{m-|S|}\\binom{n-|S|}{m-|S|}
\\prod_{i=1}^m \\sum_{j\\in S} a_{ij},
```

or the rectangular Glynn formula. That formula pads `A` with ``n-m`` rows of ones
(Masschelein, Richer & Ayers 2025) and folds the padding into a popcount weight:

```math
\\operatorname{per}(A) = \\frac{1}{2^{n-1}(n-m)!} \\sum_{\\delta,\\ \\delta_n=1}
(-1)^{c(\\delta)} \\bigl(n-2c(\\delta)\\bigr)^{n-m} \\prod_{i=1}^m \\sum_{j} \\delta_j a_{ij},
\\qquad c(\\delta) = \\#\\{j:\\delta_j=-1\\}.
```

For random Gaussian matrices, rectangular Glynn is also the more accurate floating-point
method: about 2e-12 relative error at 12×20, against 1e-10 for rectangular Ryser.

# Structured matrices

Three structure-aware techniques reduce the cost below ``2^n`` when the matrix allows it.
`:auto` applies them automatically, and each is exact in the same accumulator tiers as
Ryser (they use only ring operations):

* **Block decomposition** (`:auto`). If the bipartite graph of nonzero entries splits
  into connected components, the permanent is the product of the components'
  permanents (zero if a component has more rows than columns). Each component is then
  computed by `:auto` on its own. Square matrices are split further, into the fully
  indecomposable blocks of the fine Dulmage–Mendelsohn decomposition: a perfect
  matching of the nonzeros (Hopcroft–Karp; if there is none the permanent is exactly
  zero, and no kernel runs), then the strongly connected components of the digraph it
  induces on the rows. The matrix is block triangular in these blocks, so the
  permanent is the product of theirs, and entries outside them, which lie on no
  perfect matching, drop out. For ``I + \\lambda A`` with ``A`` a directed network, this
  splits the network into its strongly connected parts.
* **Repeated columns or rows** (`:multiset`). If the columns fall into ``K`` classes of
  identical columns with multiplicities ``\\mu_k``, the subsets in Ryser's formula that
  pick the same number ``s_k`` from each class contribute equally, so

  ```math
  \\operatorname{per}(A) = \\sum_{0\\le s_k\\le \\mu_k} (-1)^{n-\\sum s_k}
  \\prod_k \\binom{\\mu_k}{s_k} \\prod_{i} \\sum_k s_k\\, c_{k,i}
  ```

  with ``\\prod_k(\\mu_k+1)`` terms, visited in a mixed-radix Gray code (one class
  changes per step, O(m) work). Floating point uses the analogous Glynn form, which is
  far more accurate. Repeated rows of a square matrix are handled through ``A^{\\mathsf T}``.
  For example `permanent(BigInt, ones(Int, 60, 60))` takes 61 terms.
* **Repeated columns, no cancellation** (`:multiset_dp`). The rows are expanded one at a
  time, keeping the number ``t_k`` of used columns of each class:
  ``f_r(t) = \\sum_k (\\mu_k - t_k + 1)\\, c_{k,r}\\, f_{r-1}(t - e_k)``. For a nonnegative
  matrix this adds only nonnegative terms, so the floating-point result has a relative
  error of order ``(m + K)\\,\\varepsilon`` even where the alternating series above lose
  every digit. It stores one value per state, ``\\prod_k(\\min(\\mu_k,m)+1)`` in all
  (at most ``2^{28}``), and runs on one thread. `:auto` uses it for nonnegative real
  floating-point matrices with repeated columns or rows (up to ``2^{22}`` states).
* **Sparse and banded matrices** (`:frontier`). Rows are expanded one at a time, and the
  partial sums are indexed by the set of used columns that still occur in later rows
  (the *frontier*, at most 64 columns). For bandwidth ``w`` the frontier has at most
  ``2w+1`` columns, so the cost is linear in ``n``: a 200×200 matrix of bandwidth 4
  takes about 2 ms. Four row orders (as given, sorted by first nonzero column, and the
  Cuthill–McKee order of the bipartite graph and its reverse, which undo row and column
  permutations) and, for square matrices, ``A^{\\mathsf T}`` are tried, and the
  cheapest is used. This
  method runs on one thread.
* **Tree-like sparsity** (`:treewidth`). Some patterns have no good row order but a
  good tree decomposition: an arrowhead (a band with a dense first row and column) keeps
  about ``n`` columns open in every row order, but its bipartite graph of nonzeros has
  treewidth about ``2w+3``. The planner eliminates that graph's vertices greedily (by
  minimum degree and minimum fill, keeping the cheaper) and runs a matching DP over
  subsets of each bag, after Cifuentes & Parrilo (2016) and van Rooij, Bodlaender &
  Rossmanith (2009). Bags hold at most 64 vertices; otherwise it throws an
  `ArgumentError`. It adds only products of entries (no cancellation); passes over
  large tables run on all threads, with a result independent of the thread count.
  `:auto` plans it only when its planning cost is below the best cost found so far,
  and then hands the plan to the run.

`:dft` is an independent exact method, intended for cross-checking, and is never chosen
by `:auto`. With ``\\omega`` of order ``N = 2^n`` it evaluates

```math
\\operatorname{per}(A) = \\frac{1}{N} \\sum_{r=0}^{N-1} \\omega^{r}
\\prod_{i=1}^{n} \\sum_{j=0}^{n-1} a_{ij}\\, \\omega^{2^j r}
```

in ``\\mathbb{F}_p`` for word primes ``p \\equiv 1 \\pmod{2^n}``, visiting the points in a
Gray-code order in which an average step changes two of the ``\\omega^{2^j r}``. It does
about five times the work of `:glynn`. It applies to integer, Gaussian-integer and
rational matrices up to roughly ``n \\approx 24`` (beyond that there are too few such
primes below ``2^{31}``).

# Exactness and result type

* **Integers** (`Bool`, `Int8`…`Int128`, unsigned types, `BigInt`, and `Complex` of
  these). The result is exact and has type `promote_type(T, Int)`, so `Bool`/`Int8` give
  `Int`, `Int128` gives `Int128` and `BigInt` gives `BigInt`. Internally, an a priori
  bound ``B \\ge |\\operatorname{per}(A)|`` (row/column sums, Carlen–Lieb–Loss) selects
  the narrowest accumulator that determines the result exactly: wrapping `Int64`,
  wrapping `Int128`, or, beyond 128 bits, multi-modular arithmetic. Machine arithmetic
  wraps modulo ``2^w``, so intermediate overflow is harmless, and Glynn's division by
  ``2^{n-1}`` becomes an exact shift, valid whenever ``B < 2^{w-n}``. The wide tier runs
  the same formula modulo ``K \\approx \\log_2(2B)/31`` primes ``p < 2^{31}`` at once
  (Montgomery arithmetic, vectorised across primes; Gaussian integers use the two
  embeddings ``i \\mapsto \\pm\\sqrt{-1} \\bmod p``) and reconstructs the result by the
  Chinese remainder theorem. In-place GMP arithmetic remains only as a fallback for bounds
  beyond ``2^{126\\,900}``. **Int overflow:** the computation itself never
  overflows. If the exact permanent does not fit in the result type, an `OverflowError`
  is thrown instead of returning a wrapped value; use `permanent(BigInt, A)` to get it.
* **Rationals.** Rows are scaled to integers by the lcm of their denominators, the
  integer permanent is computed exactly, and the result is divided back. The result is a
  `Rational` of the input's integer type. An `OverflowError` is thrown if it does not fit.
* **Floating point** (`Float16/32/64`, `BigFloat` and complex versions). The result type
  is the input type. `Float16`/`Float32` are accumulated in `Float64`,
  including products of blocks, and rounded once at the end. Under `:auto`, a product of
  blocks overflows or underflows only if the permanent itself does. Ryser and Glynn
  are alternating sums whose rounding error scales with the sum of the absolute values
  of their terms. This is small for random signed matrices without repeats, but it can
  exceed the permanent of a large matrix with repeated columns (`ones(n, n)`, real or
  complex), the case `:auto` sends to `:multiset_dp`, whose error is relative to
  ``\\operatorname{per}(|A|)``. Columns of very different scales cause the same kind of
  cancellation; square matrices are therefore first scaled by powers of two (exactly)
  so that their rows, then their columns, have their largest entry in [1, 2).
* **Other `Number` types** use only `+`, `-`, `*`, `zero` and `one` (Ryser, naive), so
  any commutative ring works. Glynn is available for square matrices when
  `MatrixPermanents.exact_halving(T)` is true. `:naive`, `:frontier` and `:treewidth`
  add products of entries without subtracting, as does `:multiset_dp`, so they also work
  over a commutative semiring such as max-plus. For a type that defines no `-` of its
  own, `:auto` chooses among these, and the methods that subtract (`:ryser`, `:glynn`,
  `:multiset`, `:dft`) throw an `ArgumentError`.

# Threads

With `threads = true` and Julia started with several threads (`julia -t auto`), the
Gray-code sequence is cut into contiguous blocks that are summed in parallel. Each block
initialises its row sums from the Gray code at its first index. The block layout depends
only on the matrix size, never on the thread count, and block sums are reduced in a fixed
order. Results are therefore bitwise identical for any number of threads, including
`threads = false`, for floating point as well as exact types.

# GPUs and other accelerators

With `backend` set to a KernelAbstractions backend, for example `MetalBackend()` after
`using Metal` (Apple GPUs), `CUDABackend()` after `using CUDA`, or
`KernelAbstractions.CPU()`, the exponential sum runs on that device. The device code
is the multi-modular kernel above: Glynn (`:auto`, `:glynn`) or Ryser (`:ryser`) modulo
31-bit primes in 32-bit Montgomery arithmetic, one work-item per prime and block of
Gray-code indices. The residues are recombined on the CPU. The result is therefore
exact and identical to the CPU result, for integer, Gaussian-integer and rational
matrices. With `method = :auto` the matrix is first split into blocks, as on the CPU
(fine Dulmage–Mendelsohn blocks for a square matrix, connected components otherwise;
blocks with at most 16 columns are computed on the CPU, the others on the device),
and each device block uses dense Glynn or the `:multiset` series, whichever the
cost model prefers; `method = :multiset` can also be requested. `:frontier`, `:treewidth` and
`:naive` run on the CPU only.

Floating-point matrices (`Float16`/`32`/`64`, real or complex) run on backends that
support `Float64` (CUDA, ROCm, `KernelAbstractions.CPU()`; not Metal, which refuses them
with an `ArgumentError`). They are computed in `Float64`/`ComplexF64` with dense Glynn
(`:auto`, `:glynn`) or `:ryser` (Nijenhuis–Wilf when square, as on the CPU); the
structure-aware float methods stay on the CPU, apart from the split into blocks
under `:auto`. Each work-item sums one block of the Gray code, and the block sums are
added on the CPU in block order, so the result is reproducible for a given matrix size.
It differs from the CPU result by rounding only (about 1e-10 relative at n = 28 for
random matrices). On consumer GPUs, which run `Float64` at 1/32–1/64 of their `Float32`
rate, this is not faster than a multi-core CPU; data-centre GPUs (A100, H100) run it at
1/2 rate. The first call for each matrix size compiles the kernel. The support is a
package extension that loads automatically when KernelAbstractions is loaded.

```julia
using MatrixPermanents, Metal
permanent(BigInt, rand(-2^62:2^62, 26, 26); backend = MetalBackend())
```

# Examples

The basics, and the result type, which follows the element type:

```jldoctest
julia> permanent([1 2; 3 4])                    # 1·4 + 2·3
10

julia> permanent(ones(Int, 20, 20)) == factorial(20)
true

julia> permanent([1//2 1//3; 1//5 1//7])
29//210

julia> permanent([1+2im 3; 4 5-1im])            # Gaussian integers
19 + 9im

julia> permanent(Bool[1 1 0; 0 1 1; 1 0 1])     # counts perfect matchings, as an Int
2

julia> permanent(Float32[1 2; 3 4])
10.0f0
```

Rectangular and empty matrices:

```jldoctest
julia> permanent([1 2 3; 4 5 6])                # 2×3: sum over injective maps
58

julia> permanent([1 2; 3 4; 5 6]) == permanent([1 3 5; 2 4 6])   # m > n: the transpose
true

julia> permanent(zeros(Int, 0, 3))
1
```

Integer results that do not fit throw instead of wrapping; ask for a wider type:

```jldoctest
julia> permanent(ones(Int, 21, 21))
ERROR: OverflowError: the permanent 51090942171709440000 does not fit in Int64; compute it in a wider type, e.g. permanent(BigInt, A) or permanent(Int128, A)
[...]

julia> permanent(Int128, ones(Int, 21, 21))
51090942171709440000

julia> permanent(BigInt, ones(Int, 25, 25)) == factorial(big(25))
true
```

Choosing a method. All give the same value; `:dft` is an independent exact check for
integer matrices. [`MatrixPermanents.plan`](@ref) shows what `:auto` would choose.

```jldoctest
julia> A = [3 1 4; 1 5 9; 2 6 5];

julia> [permanent(A; method = m) for m in (:naive, :ryser, :glynn, :dft)]
4-element Vector{Int64}:
 324
 324
 324
 324

julia> MatrixPermanents.plan(rand(20, 20)).method
:glynn
```

Structure: sparse matrices far beyond the dense methods' reach, here a 200×200
tridiagonal matrix (a Fibonacci number) and a 1000×1000 arrowhead:

```jldoctest
julia> T = [abs(i - j) <= 1 ? 1 : 0 for i in 1:200, j in 1:200];

julia> MatrixPermanents.plan(BigInt, T).method
:frontier

julia> permanent(BigInt, T) == 453973694165307953197296969697410619233826
true

julia> A = [i == j ? 2 : (i == 1 || j == 1 ? 1 : 0) for i in 1:1000, j in 1:1000];

julia> permanent(BigInt, A) == big(2)^1000 + 999 * big(2)^998   # :treewidth
true

julia> permanent(rand(70, 70); method = :frontier)
ERROR: ArgumentError: method = :frontier supports at most 64 simultaneously open columns; this matrix needs more in every row order tried
[...]
```

Threads change the speed, never the value:

```jldoctest
julia> A = rand(16, 16);

julia> permanent(A; threads = false) === permanent(A)
true
```

# References

* H. J. Ryser, *Combinatorial Mathematics*, Carus Math. Monographs 14, MAA (1963).
* A. Nijenhuis and H. S. Wilf, *Combinatorial Algorithms*, 2nd ed., Academic Press
  (1978), ch. 23.
* K. Balasubramanian, *Combinatorics and diagonals of matrices*, PhD thesis, Indian
  Statistical Institute (1980); E. Bax and J. Franklin, *A finite-difference sieve to
  count paths and cycles by length*, Inf. Process. Lett. 60 (1996); D. G. Glynn,
  *The permanent of a square matrix*, Eur. J. Combin. 31 (2010) 1887–1891.
* E. Carlen, E. H. Lieb and M. Loss, *An inequality of Hadamard type for permanents*,
  Methods Appl. Anal. 13 (2006) 1–18.
* C. Masschelein, M. Richer and P. W. Ayers, *Optimizing and benchmarking the
  computation of the permanent of general matrices*, arXiv:2510.03421 (2025).
* J. A. R. Fonollosa, *Ryser, Glynn, and the discrete Fourier transform: orthogonal
  schemes for the permanent*, arXiv:2607.09949 (2026); *Minimum modulus for the unique
  multiset-sum problem*, arXiv:2607.08366 (2026).
* D. E. Knuth, *The Art of Computer Programming*, vol. 4A, Addison-Wesley (2011),
  §7.2.1.1, Algorithm H (loopless reflected mixed-radix Gray code).
* A. I. Barvinok, *Two algorithmic results for the traveling salesman problem*, Math.
  Oper. Res. 21 (1996) 65–84 (permanents of matrices with few distinct columns, or of
  bounded rank).
* D. H. Glueck, A. Karimpour-Fard, J. Mandel, L. Hunter and K. E. Muller, *Fast
  computation by block permanents of cumulative distribution functions of order
  statistics from several populations*, Commun. Stat. Theory Methods 37 (2008) 2815–2824.
* P. H. Lundow and K. Markström, *Efficient computation of permanents, with
  applications to Boson sampling and random matrices*, arXiv:1904.06229 (banded and
  sparse matrices).
* P. L. Montgomery, *Modular multiplication without trial division*, Math. Comp. 44
  (1985) 519–521; H. L. Garner, *The residue number system*, IRE Trans. Electron.
  Comput. EC-8 (1959) 140–147.
"""
function permanent(A::AbstractMatrix; method::Symbol = :auto, threads::Bool = true,
                   backend = nothing)
    _check_method(method)
    backend === nothing || return _permanent_backend(_dense_wide(A), method, backend)
    # Small dense float matrices: `_glynn_small` reads A without modifying it, so the
    # defensive copy (a large share of the time at these sizes) is skipped. The result
    # is the same as through `_permanent`, which uses the same kernel.
    # Under `:auto` a matrix with a zero entry first goes through the structural
    # decomposition in `_permanent` (which uses the same kernel if it does not split).
    if A isa Matrix{<:Union{Float64, ComplexF64}} && (method === :auto || method === :glynn) &&
       size(A, 1) == size(A, 2) && SMALL_GLYNN_MIN_N <= size(A, 1) <= SMALL_GLYNN_MAX_N &&
       (method === :glynn || !any(iszero, A))
        return _glynn_small_equilibrated(A)
    end
    return _permanent(_dense_wide(A), method, threads)
end

# Accelerator path. `:auto` first splits the matrix into blocks (fine
# Dulmage–Mendelsohn blocks or connected components, as on the CPU); blocks small enough that a device launch
# would cost more than the whole computation (n ≤ BACKEND_CPU_MAX_N) run on the CPU,
# the others on the device with Glynn or the multiset series. Every path is exact, so
# the result does not depend on where a component runs.
function _permanent_backend(A::Matrix{T}, method::Symbol, backend) where {T <: Number}
    method in (:frontier, :treewidth) &&
        throw(ArgumentError("method = :$method runs on the CPU only; omit `backend`"))
    method in (:auto, :glynn, :ryser, :multiset) ||
        throw(ArgumentError("with a backend, method must be :auto, :glynn, :ryser or :multiset (got :$method)"))
    R = _result_type(T)
    isempty(A) && return one(R)
    if T <: Union{Base.IEEEFloat, Complex{<:Base.IEEEFloat}}
        method === :multiset &&
            throw(ArgumentError("with a backend, floating-point matrices use dense :glynn or " *
                                ":ryser; method = :multiset runs on the CPU for them (omit `backend`)"))
        _backend_float64(backend) ||
            throw(ArgumentError("backend $(repr(backend)) has no Float64, which floating-point " *
                                "permanents need; compute on the CPU (omit `backend`), or pass " *
                                "an exact matrix (integer, Gaussian-integer, rational)"))
    elseif !(T <: Union{Integer, Complex{<:Integer}, Rational})
        throw(ArgumentError("with a backend, the supported element types are integers, Gaussian " *
                            "integers, rationals and Float16/32/64 (real or complex); element " *
                            "type $T is computed on the CPU (omit `backend`)"))
    end
    # Without a zero entry the bipartite graph of A is complete, hence connected, so
    # the structural search (which allocates) is skipped for dense matrices. As on the
    # CPU: the fine Dulmage–Mendelsohn blocks for square matrices, connected components
    # otherwise.
    if method === :auto && any(iszero, A)
        m, n = size(A)
        if m == n && n >= 2
            dm = _fine_decomposition(A)
            dm.matched || return zero(R)
            length(dm.blocks) > 1 && return _backend_blocks(A, dm.blocks, R, backend)
        elseif m >= 4
            comps = _components(A)
            length(comps) > 1 && return _backend_blocks(A, comps, R, backend)
        end
    end
    return _backend_dispatch(A, R, method, backend)
end

function _backend_blocks(A::Matrix, comps, ::Type{R}, backend) where {R}
    any(rc -> length(rc[1]) > length(rc[2]), comps) && return zero(R)
    W = _wide_result(R)
    p = _block_product(A, comps, W, true) do B, V
        size(B, 2) <= BACKEND_CPU_MAX_N ? _dispatch(B, V, :auto, true) :
                                          _backend_dispatch(B, V, :auto, backend)
    end
    return W === R ? p : _checked_result(R, p)
end

_backend_dispatch(A::Matrix{<:Union{Integer, Complex{<:Integer}}}, ::Type{R}, method, backend) where {R} =
    _permanent_exact(A, R, method, false, backend)
_backend_dispatch(A::Matrix{<:Rational}, ::Type{R}, method, backend) where {R} =
    _permanent_rational(A, R, method, false, backend)
_backend_dispatch(A::Matrix{<:Union{Base.IEEEFloat, Complex{<:Base.IEEEFloat}}}, ::Type{R}, method,
                  backend) where {R} =
    _permanent_backend_float(A, R, method, backend)
_backend_dispatch(A::Matrix, ::Type{R}, method, backend) where {R} =
    throw(ArgumentError("unsupported element type $(eltype(A)) for a backend"))

permanent(::Type{T}, A::AbstractMatrix; kwargs...) where {T <: Number} =
    permanent(_convert_entries(T, A); kwargs...)

function _convert_entries(::Type{T}, A::AbstractMatrix) where {T}
    B = Matrix{T}(undef, size(A))
    for (k, a) in enumerate(A)
        B[k] = convert(T, a)
    end
    return B
end

# Concrete numeric element type for a matrix whose eltype is abstract (e.g. Matrix{Any}).
function _concrete_eltype(A::AbstractMatrix)
    T = eltype(A)
    isconcretetype(T) && T <: Number && return T
    isempty(A) && return T <: Number && T !== Union{} ? T : Int
    return mapreduce(typeof, promote_type, A)
end

_numeric_type(::Type{T}) where {T} = T
_numeric_type(::Type{<:AbstractIrrational}) = Float64

# Dense copy with m ≤ n (transposing if needed). The copy costs O(mn), negligible next
# to the exponential computation, and lets every kernel work on `Matrix` with unit-stride
# columns, whatever the input array type (views, adjoints, sparse, offset axes).
_check_method(method::Symbol) = method in METHODS ||
    throw(ArgumentError("unknown method :$method; expected one of $(join(map(repr, METHODS), ", "))"))

function _dense_wide(A::AbstractMatrix)
    S = _concrete_eltype(A)
    S <: Number || throw(ArgumentError("permanent requires a matrix of numbers; got element type $S"))
    T = _numeric_type(S)
    r, c = size(A)
    B = r <= c ? Matrix{T}(undef, r, c) : Matrix{T}(undef, c, r)
    for (jj, j) in enumerate(axes(A, 2)), (ii, i) in enumerate(axes(A, 1))
        x = convert(T, A[i, j])
        if r <= c
            B[ii, jj] = x
        else
            B[jj, ii] = x
        end
    end
    return B
end

_result_type(::Type{T}) where {T <: Integer} = promote_type(T, Int)
_result_type(::Type{Complex{T}}) where {T <: Integer} = Complex{promote_type(T, Int)}
_result_type(::Type{Rational{T}}) where {T} = Rational{promote_type(T, Int)}
_result_type(::Type{T}) where {T <: Number} = T

# `R`: the result type; `logpermanent` passes a wide one (BigInt for integers), which
# skips the range check.
function _permanent(A::Matrix{T}, method::Symbol, threads::Bool,
                    ::Type{R} = _result_type(T)) where {T <: Number, R}
    isempty(A) && return one(R)
    # Without a zero entry the bipartite graph of A is complete, hence connected and
    # fully indecomposable, so the structural search (which allocates) is skipped for
    # dense matrices.
    if method === :auto && any(iszero, A)
        m, n = size(A)
        if m == n && n >= 2
            # Square: the fine Dulmage–Mendelsohn decomposition (`dulmage.jl`). No
            # perfect matching means a zero permanent, with no kernel run.
            dm = _fine_decomposition(A)
            dm.matched || return zero(R)
            length(dm.blocks) > 1 && return _permanent_blocks(A, dm.blocks, R, threads)
            A isa Matrix{<:Union{Float64, ComplexF64}} &&
                SMALL_GLYNN_MIN_N <= n <= SMALL_GLYNN_MAX_N && return _glynn_small_equilibrated(A)
        elseif m >= 4
            comps = _components(A)
            length(comps) > 1 && return _permanent_blocks(A, comps, R, threads)
        end
    end
    return _dispatch(A, R, method, threads)
end

# Block decomposition. Every injective map from rows to columns maps the rows of each
# connected component of the nonzero pattern into the columns of the same component, so
# per(A) is the product of the components' permanents, and it is zero if some component
# has more rows than columns. The diagonal blocks of the fine Dulmage–Mendelsohn
# decomposition of a square matrix factorise per(A) in the same way. The factors are
# computed in a wide type (BigInt for integers, Float64 for Float16/Float32), so a large
# factor of a zero or small product cannot overflow; the product is range-checked, or
# rounded, once. Machine floats keep the exponent apart where needed (`_block_product`).
function _permanent_blocks(A::Matrix, comps, ::Type{R}, threads::Bool) where {R}
    any(rc -> length(rc[1]) > length(rc[2]), comps) && return zero(R)
    W = _wide_result(R)
    p = _block_product((B, V) -> _dispatch(B, V, :auto, threads), A, comps, W, threads)
    return W === R ? p : _checked_result(R, p)
end

# Product of the blocks' permanents `per(B, W)`, each computed in W. (W is an argument of
# `per`, not captured: Julia 1.10 infers a captured type only as `DataType`.)
function _block_product(per::F, A::Matrix, comps, ::Type{W}, threads::Bool) where {F, W}
    p = one(W)
    for (r, c) in comps
        p *= per(A[r, c], W)
        iszero(p) && return zero(W)
    end
    return p
end

# Machine floats: a factor or a partial product may leave the range of W although the
# product is representable. The plain product is returned when nothing did; otherwise
# the factors are multiplied with their exponents kept apart, and scaled back once.
function _block_product(per::F, A::Matrix, comps, ::Type{W},
                        threads::Bool) where {F, W <: Union{Float64, ComplexF64}}
    parts = Tuple{W, Int}[]                    # block permanents S·2^e
    p = one(W)
    plain = true
    for (r, c) in comps
        S, e = _block_parts(per, A[r, c], W, threads)
        iszero(S) && all(x -> isfinite(x[1]), parts) && return zero(W)
        push!(parts, (S, e))
        p *= S
        plain &= iszero(e) && _in_range(p)
    end
    plain && return p
    p = one(W)
    k = 0
    for (S, e) in parts
        S, a = _split_exponent(S)
        p, b = _split_exponent(p * S)
        k += e + a + b
    end
    return _ldexp(p, k)
end

# Finite, and neither zero nor subnormal (a complex number: in its larger component).
_in_range(x) = isfinite(x) && _absmax(x) >= floatmin(Float64)

# x = y·2^k with the larger component of y in [1, 2).
function _split_exponent(x)
    (iszero(x) || !isfinite(x)) && return x, 0
    k = exponent(_absmax(x))
    return _ldexp(x, -k), k
end

# The permanent of one block as S·2^e, S in W. Out of the range of W, it is computed
# again from a matrix balanced and range-scaled by powers of two, and if that underflows
# as well (entries spread over more than about 1670 bits), in BigFloat.
function _block_parts(per::F, B::Matrix, ::Type{W}, threads::Bool) where {F, W}
    S = per(B, W)
    (_in_range(S) || !all(isfinite, B) || (iszero(S) && !_may_underflow(B))) && return S, 0
    m, n = size(B)
    Bw = convert(Matrix{W}, B)
    Bs, e = m == n ? _equilibrate(Bw) : (Bw, 0)
    Bs, k = _range_scale(Bs)
    S = per(Bs, W)
    (_in_range(S) || (iszero(S) && !_may_underflow(Bs))) && return S, e + k
    V = _big_type(W)
    Sb, b = _split_exponent(_dispatch(convert(Matrix{V}, Bw), V, :auto, threads))
    return convert(W, Sb), b
end

# Whether some product of entries from different rows can fall below the normal range of
# Float64. If not, a zero permanent is a true cancellation, not an underflow.
function _may_underflow(B::Matrix)
    k = 0
    for i in axes(B, 1)
        k += minimum(x -> iszero(x) ? 0 : min(0, exponent(_absmax(x))), view(B, i, :))
    end
    return k < -1000
end

_wide_result(::Type{<:Integer}) = BigInt
_wide_result(::Type{<:Complex{<:Integer}}) = Complex{BigInt}
_wide_result(::Type{<:Rational}) = Rational{BigInt}
_wide_result(::Type{R}) where {R} = _compute_type(R)     # Float64 for Float16/Float32

_dispatch(A::Matrix{<:Union{Integer, Complex{<:Integer}}}, ::Type{R}, method, threads) where {R} =
    _permanent_exact(A, R, method, threads)
_dispatch(A::Matrix{<:Rational}, ::Type{R}, method, threads) where {R} =
    _permanent_rational(A, R, method, threads)
_dispatch(A::Matrix, ::Type{R}, method, threads) where {R} =
    _permanent_field(A, R, method, threads)

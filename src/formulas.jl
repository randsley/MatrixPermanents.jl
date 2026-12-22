# Each formula is mapped onto the Gray-code series of `gray.jl`:
#
#     S = Σ_k w(c_k) Π_i v_i(g_k),      v(g) = v⁰ + Σ_{j ∈ g} D[:, j],
#
# followed by a cheap final normalisation. The builders below return
# `(D, v⁰, w, nbits)`. They use only ring operations (+, -, *), so they are valid in
# wrapping machine arithmetic and for any commutative ring element type. Every division
# is postponed to the normalisation step.
#
# Throughout, A is m×n with 1 ≤ m ≤ n, rows indexed by i and columns by j.

# ---------------------------------------------------------------------------- Ryser
#
# Ryser (1963), square case (m = n):
#
#     per(A) = (-1)^n Σ_{S ⊆ [n]} (-1)^{|S|} Π_{i=1}^n Σ_{j∈S} a_ij .
#
# Rectangular case (m ≤ n). Let f(S) = Π_i Σ_{j∈S} a_ij, the weighted count of all maps
# [m] → S. Möbius inversion over the image of the map gives the weighted count of maps
# whose image is exactly T, namely Σ_{S⊆T} (-1)^{|T|-|S|} f(S). Summing over all T with
# |T| = m counts exactly the injective maps, so
#
#     per(A) = Σ_{S ⊆ [n], |S| ≤ m} (-1)^{m-|S|} binom(n-|S|, m-|S|) f(S)
#
# (Ryser 1963, ch. 2; Masschelein, Richer & Ayers 2025, eq. 6). Subsets with |S| > m
# have weight 0, and their products are skipped. Both cases are division-free, so they
# are exact over any commutative ring, including ℤ/2^w.

function _ryser_parts(A::Matrix{T}) where {T}
    m, n = size(A)
    v0 = T[zero(T) for _ in 1:m]
    if m == n
        return A, v0, AlternatingWeights(), n
    end
    table = Vector{T}(undef, n + 1)
    for c in 0:n
        # binomial(n-c, m-c) ≤ binomial(62, 31) < 2^63 for the admissible n ≤ 62
        table[c + 1] = c <= m ? _ring_int(T, (-1)^(m - c) * binomial(n - c, m - c)) : zero(T)
    end
    return A, v0, TableWeights(table), n
end

# Normalisation for Ryser: the square series carries the global sign (-1)^n.
_ryser_finish(S, m::Int, n::Int) = (m == n && isodd(n)) ? -S : S

# ------------------------------------------------------------ Nijenhuis–Wilf (square)
#
# Nijenhuis & Wilf (1978, ch. 23). Put x_i = a_in - ½ Σ_{j=1}^n a_ij. Then
#
#     per(A) = (-1)^{n-1} · 2 · Σ_{S ⊆ [n-1]} (-1)^{|S|} Π_{i=1}^n (x_i + Σ_{j∈S} a_ij),
#
# which has 2^{n-1} terms instead of 2^n. It needs ½ ∈ T, and the halving must be exact,
# so it is used only for binary floating point (and types that declare exact halving).

function _nijenhuis_wilf_parts(A::Matrix{T}) where {T}
    n = size(A, 1)
    v0 = Vector{T}(undef, n)
    @inbounds for i in 1:n
        s = zero(T)
        for j in 1:n
            s += A[i, j]
        end
        v0[i] = A[i, n] - s / 2
    end
    return A[:, 1:(n - 1)], v0, AlternatingWeights(), n - 1
end

_nijenhuis_wilf_finish(S, n::Int) = isodd(n) ? S + S : -(S + S)   # no Int × S: any ring

# ------------------------------------------------------------------------ Glynn
#
# Glynn (2010) (also Balasubramanian 1980; Bax & Franklin 1996), square case:
#
#     per(A) = 2^{-(n-1)} Σ_{δ ∈ {±1}^n, δ_n = 1} (Π_k δ_k) Π_{i=1}^n Σ_{j=1}^n δ_j a_ij .
#
# Fixing δ_n = 1 halves the sum: the summand is invariant under δ ↦ -δ. Bits of the
# Gray code mark δ_j = -1 for j < n. Start from v⁰ = row sums (all δ_j = +1); flipping
# δ_j to -1 adds D[:, j] = -2 a_{·j}. The sign Π δ_k = (-1)^{popcount}.
#
# Rectangular case (m < n): pad A with n-m rows of ones to an n×n matrix A'. Every
# permutation of A' restricts to an injective map [m] → [n], and each injective map
# extends in (n-m)! ways, so per(A') = (n-m)! · per(A) (Masschelein, Richer & Ayers 2025,
# eq. 9a). Apply Glynn to A' with the signs δ on the columns. Every padding row
# contributes the same factor Σ_j δ_j = n - 2c, with c = #{j : δ_j = -1}, so
#
#     per(A) = 1 / (2^{n-1} (n-m)!) Σ_{δ, δ_n=1} (-1)^c (n-2c)^{n-m} Π_{i=1}^m Σ_j δ_j a_ij .
#
# The padding is folded into a popcount weight table. Each Gray step therefore costs
# O(m), not O(n) as in the padded formulation of Masschelein et al. (2025, eq. 10).
# Terms with n - 2c = 0 vanish and are skipped.

function _glynn_parts(A::Matrix{T}) where {T}
    m, n = size(A)
    v0 = Vector{T}(undef, m)
    D = Matrix{T}(undef, m, n - 1)
    @inbounds for i in 1:m
        s = zero(T)
        for j in 1:n
            s += A[i, j]
        end
        v0[i] = s
        for j in 1:(n - 1)
            D[i, j] = -(A[i, j] + A[i, j])
        end
    end
    if m == n
        return D, v0, AlternatingWeights(), n - 1
    end
    table = Vector{T}(undef, n)
    for c in 0:(n - 1)
        x = _ring_power(T, n - 2c, n - m)
        table[c + 1] = isodd(c) ? -x : x
    end
    return D, v0, TableWeights(table), n - 1
end

# Glynn's normalisation is 1 / (2^{n-1} (n-m)!). Write it as 2^{-k} / o with o odd:
# k = n - 1 + v₂((n-m)!), where Legendre's formula gives v₂(N!) = Σ_{i≥1} ⌊N/2^i⌋,
# and o is the odd part of (n-m)!.
function _glynn_shift(m::Int, n::Int)
    N = n - m
    e = 0
    while N > 0
        N >>= 1
        e += N
    end
    return n - 1 + e
end

function _glynn_odd_factor(m::Int, n::Int)
    f = factorial(big(n - m))
    return f >> trailing_zeros(f)
end

# Embed an integer into the ring T. For machine integers this reduces modulo 2^w,
# a ring homomorphism ℤ → ℤ/2^w, so wrapped intermediate values remain correct residues.
_ring_int(::Type{T}, x::Integer) where {T <: Base.BitInteger} = x % T
_ring_int(::Type{Complex{T}}, x::Integer) where {T <: Base.BitInteger} = Complex{T}(x % T, zero(T))
_ring_int(::Type{T}, x::Integer) where {T} = convert(T, x)

# The count x ≥ 0 in T: `one(T)` added x times (by doubling). In a ring it equals
# `_ring_int`; in a semiring such as max-plus, `convert(T, x)` may mean something else
# (`MaxPlus(3.0)` is not one + one + one), so types without their own `-` use the sum.
function _count(::Type{T}, x::Integer) where {T}
    _subtractive(T) && return _ring_int(T, x)
    s, b = zero(T), one(T)
    while x > 0
        isodd(x) && (s += b)
        b += b
        x >>= 1
    end
    return s
end

# The image of b^e in T. Machine integers use wrapping power-by-squaring (a ring
# homomorphism ℤ → ℤ/2^w). Floats use native powers, whose rounding error is a few
# ulps. Other rings go through an exact BigInt.
_ring_power(::Type{T}, b::Int, e::Int) where {T <: Union{Base.BitInteger, AbstractFloat}} = T(b)^e
_ring_power(::Type{Complex{T}}, b::Int, e::Int) where {T <: Union{Base.BitInteger, AbstractFloat}} =
    Complex{T}(T(b)^e, zero(T))
_ring_power(::Type{T}, b::Int, e::Int) where {T} = convert(T, big(b)^e)

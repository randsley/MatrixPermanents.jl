"""
    MatrixPermanentsKernelAbstractionsExt

Accelerator backend for `permanent(A; backend)`: the multi-modular Gray-code series of
Glynn's or Ryser's formula (see `src/modular.jl`) as a KernelAbstractions kernel, so it
runs on Metal, CUDA, ROCm, oneAPI or `KernelAbstractions.CPU()`.

Work decomposition. The series of 2^nbits terms is cut into blocks of 2^lenbits
consecutive Gray-code indices. One work-item sums one block in one lane (one prime, or
one embedding of a Gaussian prime): it initialises the m row sums from the Gray code at
the start of its block, then performs 2^lenbits update/product steps in 32-bit
Montgomery arithmetic. Adjacent work-items handle adjacent lanes of the same block, so
their reads of `D[k, i, j]` are contiguous. Blocks are launched in waves of at most
`WAVE_ITEMS` work-items, which keeps each dispatch short; the per-item lane sums are
copied back and added on the CPU. All arithmetic is exact modulo p, so the result does
not depend on the decomposition.
"""
module MatrixPermanentsKernelAbstractionsExt

using MatrixPermanents
using KernelAbstractions
const KA = KernelAbstractions
const MP = MatrixPermanents

using MatrixPermanents: _addm, _subm, _mulm, AlternatingWeights, ModTable, ModLanes, ModMultiset

# Work-items per launch, and the block length 2^lenbits (bounded so that a work-item's
# O(m·lenbits) set-up stays small next to its 2^lenbits steps, and a wave stays short).
const WAVE_ITEMS = 1 << 16
const MAX_LEN_BITS = 12
const WORKGROUP = 256

# Product of the m row sums in lane (p, q), as two independent chains.
@inline function _lane_product(v, ::Val{M}, p::UInt32, q::UInt32) where {M}
    a = v[1]
    M == 1 && return a
    b = v[2]
    i = 3
    while i + 1 <= M
        a = _mulm(a, v[i], p, q)
        b = _mulm(b, v[i + 1], p, q)
        i += 2
    end
    i == M && (a = _mulm(a, v[M], p, q))
    return _mulm(a, b, p, q)
end

# acc ± weight(c)·prod. ALT: Ryser/Glynn sign (-1)^c; otherwise the table W[k, c+1].
@inline function _lane_accumulate(acc::UInt32, prod::UInt32, c::Int, k::Int, W, ::Val{ALT},
                                  p::UInt32, q::UInt32) where {ALT}
    if ALT
        return isodd(c) ? _subm(acc, prod, p) : _addm(acc, prod, p)
    else
        return _addm(acc, _mulm(@inbounds(W[k, c + 1]), prod, p, q), p)
    end
end

@inline _lane_needed(c::Int, skip, ::Val{ALT}) where {ALT} = ALT || @inbounds(skip[c + 1]) == 0x00

@kernel function _gray_mod_kernel!(partial, @Const(D), @Const(v0), @Const(W), @Const(skip),
                                   @Const(P), @Const(Q), K::Int, lenbits::Int, b0::Int,
                                   nitems::Int, valM::Val{M}, valALT::Val{ALT}) where {M, ALT}
    idx = @index(Global, Linear)
    if idx <= nitems
        k = (idx - 1) % K + 1
        b = (idx - 1) ÷ K                                  # block within this wave
        p = @inbounds P[k]
        q = @inbounds Q[k]
        v = @private UInt32 (M,)
        @inbounds for i in 1:M
            v[i] = v0[k, i]
        end
        lo = (b0 + b) << lenbits
        hi = lo + (1 << lenbits)
        g = lo ⊻ (lo >> 1)
        x = g
        while x != 0
            j = trailing_zeros(x) + 1
            @inbounds for i in 1:M
                v[i] = _addm(v[i], D[k, i, j], p)
            end
            x &= x - 1
        end
        c = count_ones(g)
        acc = UInt32(0)
        if _lane_needed(c, skip, valALT)
            acc = _lane_accumulate(acc, _lane_product(v, valM, p, q), c, k, W, valALT, p, q)
        end
        t = lo + 1
        while t < hi
            bb = trailing_zeros(t)
            g ⊻= 1 << bb
            j = bb + 1
            if (g >> bb) & 1 == 1
                c += 1
                @inbounds for i in 1:M
                    v[i] = _addm(v[i], D[k, i, j], p)
                end
            else
                c -= 1
                @inbounds for i in 1:M
                    v[i] = _subm(v[i], D[k, i, j], p)
                end
            end
            if _lane_needed(c, skip, valALT)
                acc = _lane_accumulate(acc, _lane_product(v, valM, p, q), c, k, W, valALT, p, q)
            end
            t += 1
        end
        @inbounds partial[k, b + 1] = acc
    end
end

_device(backend, x::Array) = (d = KA.allocate(backend, eltype(x), size(x)); copyto!(d, x); d)

# `wave_items` and `max_len_bits` are keywords only so that tests can force many small
# waves; results never depend on them.
function MP._mod_sum_backend(backend::KA.Backend, D::Array{UInt32, 3}, v0::Matrix{UInt32},
                             w, L::ModLanes, nbits::Int; wave_items::Int = WAVE_ITEMS,
                             max_len_bits::Int = MAX_LEN_BITS)
    K, m = size(v0)
    alt = w isa AlternatingWeights
    Wh = alt ? zeros(UInt32, 1, 1) : w.w
    skiph = alt ? zeros(UInt8, 1) : UInt8.(w.skip)
    # Blocks of 2^lenbits terms; enough blocks to fill a wave when the series allows.
    items_log2 = max(0, floor(Int, log2(wave_items / K)))
    lenbits = clamp(nbits - items_log2, 0, max_len_bits)
    nblocks = 1 << (nbits - lenbits)
    wave = min(nblocks, 1 << items_log2)             # a power of two: waves are full
    Dd = _device(backend, D)
    v0d = _device(backend, v0)
    Wd = _device(backend, Wh)
    skipd = _device(backend, skiph)
    Pd = _device(backend, L.p)
    Qd = _device(backend, L.q)
    partial = KA.allocate(backend, UInt32, (K, wave))
    host = Matrix{UInt32}(undef, K, wave)
    kernel! = _gray_mod_kernel!(backend, WORKGROUP)
    S = zeros(UInt32, K)
    b0 = 0
    while b0 < nblocks
        nw = min(wave, nblocks - b0)
        kernel!(partial, Dd, v0d, Wd, skipd, Pd, Qd, K, lenbits, b0, K * nw, Val(m), Val(alt);
                ndrange = K * nw)
        KA.synchronize(backend)
        copyto!(host, partial)
        for bcol in 1:nw, k in 1:K
            S[k] = _addm(S[k], host[k, bcol], L.p[k])
        end
        b0 += nw
    end
    return S
end

# ------------------------------------------------------------- floating point
#
# The same Gray-code walk in Float64/ComplexF64 (`_gray_block_sum` on the CPU): one
# work-item per block, plain + - * instead of Montgomery operations. Each work-item's sum
# is copied back and the sums are added on the CPU in block order. The block layout
# depends only on nbits and the constants below, never on the device, so the result is
# reproducible for a given matrix size.

const FLOAT_ITEMS_LOG2 = 16

MP._backend_float64(backend::KA.Backend) = KA.supports_float64(backend)

# Product of the m row sums, as two independent chains.
@inline function _float_product(v, ::Val{M}) where {M}
    a = v[1]
    M == 1 && return a
    b = v[2]
    i = 3
    while i + 1 <= M
        a *= v[i]
        b *= v[i + 1]
        i += 2
    end
    i == M && (a *= v[M])
    return a * b
end

# acc + w(c)·prod. ALT: (-1)^c; otherwise the table W[c+1], whose zero entries are skipped.
@inline function _float_accumulate(acc, v, c::Int, W, valM, ::Val{ALT}) where {ALT}
    if ALT
        prod = _float_product(v, valM)
        return isodd(c) ? acc - prod : acc + prod
    else
        wc = @inbounds W[c + 1]
        return iszero(wc) ? acc : muladd(wc, _float_product(v, valM), acc)
    end
end

@kernel function _gray_float_kernel!(partial, @Const(D), @Const(v0), @Const(W), lenbits::Int,
                                     b0::Int, nitems::Int, valM::Val{M}, valALT::Val{ALT}) where {M, ALT}
    b = @index(Global, Linear)
    if b <= nitems
        v = @private eltype(partial) (M,)
        @inbounds for i in 1:M
            v[i] = v0[i]
        end
        lo = (b0 + b - 1) << lenbits
        hi = lo + (1 << lenbits)
        g = lo ⊻ (lo >> 1)
        x = g
        while x != 0
            j = trailing_zeros(x) + 1
            @inbounds for i in 1:M
                v[i] += D[i, j]
            end
            x &= x - 1
        end
        c = count_ones(g)
        acc = _float_accumulate(zero(eltype(partial)), v, c, W, valM, valALT)
        t = lo + 1
        while t < hi
            bb = trailing_zeros(t)
            g ⊻= 1 << bb
            j = bb + 1
            if (g >> bb) & 1 == 1
                c += 1
                @inbounds for i in 1:M
                    v[i] += D[i, j]
                end
            else
                c -= 1
                @inbounds for i in 1:M
                    v[i] -= D[i, j]
                end
            end
            acc = _float_accumulate(acc, v, c, W, valM, valALT)
            t += 1
        end
        @inbounds partial[b] = acc
    end
end

# `wave_items` and `max_len_bits` are keywords only so that tests can force other layouts.
function MP._float_sum_backend(backend::KA.Backend, D::Matrix{T}, v0::Vector{T}, w, nbits::Int;
                               wave_items::Int = 1 << FLOAT_ITEMS_LOG2,
                               max_len_bits::Int = MAX_LEN_BITS) where {T}
    m = length(v0)
    alt = w isa AlternatingWeights
    Wh = alt ? zeros(T, 1) : w.table
    lenbits = clamp(nbits - FLOAT_ITEMS_LOG2, 0, max_len_bits)
    nblocks = 1 << (nbits - lenbits)
    wave = min(nblocks, wave_items)
    Dd = _device(backend, D)
    v0d = _device(backend, v0)
    Wd = _device(backend, Wh)
    partial = KA.allocate(backend, T, wave)
    host = Vector{T}(undef, wave)
    kernel! = _gray_float_kernel!(backend, WORKGROUP)
    S = zero(T)
    b0 = 0
    while b0 < nblocks
        nw = min(wave, nblocks - b0)
        kernel!(partial, Dd, v0d, Wd, lenbits, b0, nw, Val(m), Val(alt); ndrange = nw)
        KA.synchronize(backend)
        copyto!(host, partial)
        for b in 1:nw
            S += host[b]
        end
        b0 += nw
    end
    return S
end

# ------------------------------------------------------------- multiset series
#
# Digits (column classes) are sorted by increasing multiplicity. Digits LD+1:nd are
# "outer": a work-item decodes their values s_d from its block number (mixed radix) and
# builds v = Σ s_d c_d and the product of their binomials. Digits 1:LD are "inner": the
# work-item walks all Π_{d ≤ LD}(μ_d + 1) values in the reflected mixed-radix Gray code
# (Knuth, Algorithm H), as `_mod_multiset_block_sum` does on the CPU, with the focus
# pointers and directions in private memory. The binomial product is carried in a
# register: a step of digit d multiplies it by UP or DN[k, boff[d] + s_d + 1], the
# ratio binomial(μ_d, s_d ± 1)/binomial(μ_d, s_d) modulo p (`_mod_binomial_ratios`).

@kernel function _multiset_mod_kernel!(partial, @Const(C), @Const(v0), @Const(BN), @Const(boff),
                                       @Const(W), @Const(skip), @Const(mu), @Const(UP), @Const(DN),
                                       @Const(P), @Const(Q), K::Int, b0::Int,
                                       nitems::Int, valM::Val{M}, ::Val{LD}) where {M, LD}
    idx = @index(Global, Linear)
    if idx <= nitems
        k = (idx - 1) % K + 1
        col = (idx - 1) ÷ K + 1
        p = @inbounds P[k]
        q = @inbounds Q[k]
        v = @private UInt32 (M,)
        @inbounds for i in 1:M
            v[i] = v0[k, i]
        end
        one_m = UInt32((UInt64(1) << 32) % p)              # 1 in Montgomery form
        coef = one_m
        t = 0
        r = b0 + col - 1
        nd = length(mu)
        @inbounds for d in (LD + 1):nd
            base = Int(mu[d]) + 1
            sd = r % base
            r ÷= base
            for _ in 1:sd, i in 1:M
                v[i] = _addm(v[i], C[k, i, d], p)
            end
            coef = _mulm(coef, BN[k, Int(boff[d]) + sd + 1], p, q)
            t += sd
        end
        s = @private Int (LD,)
        o = @private Int (LD,)
        f = @private Int (LD + 1,)
        @inbounds for d in 1:LD
            s[d] = 0
            o[d] = 1
            f[d] = d - 1
        end
        @inbounds f[LD + 1] = LD
        acc = UInt32(0)
        if @inbounds(skip[t + 1]) == 0x00                  # all inner binomials are 1
            term = _mulm(_mulm(@inbounds(W[k, t + 1]), coef, p, q), _lane_product(v, valM, p, q), p, q)
            acc = _addm(acc, term, p)
        end
        while true
            j = @inbounds f[1]
            @inbounds f[1] = 0
            j == LD && break
            d = j + 1
            @inbounds begin
                up = o[d] > 0
                if mu[d] > 1
                    rc = Int(boff[d]) + s[d] + 1
                    coef = _mulm(coef, up ? UP[k, rc] : DN[k, rc], p, q)
                end
                s[d] += o[d]
                if up
                    t += 1
                    for i in 1:M
                        v[i] = _addm(v[i], C[k, i, d], p)
                    end
                else
                    t -= 1
                    for i in 1:M
                        v[i] = _subm(v[i], C[k, i, d], p)
                    end
                end
                if skip[t + 1] == 0x00
                    term = _mulm(_mulm(W[k, t + 1], coef, p, q), _lane_product(v, valM, p, q), p, q)
                    acc = _addm(acc, term, p)
                end
                if s[d] == 0 || s[d] == mu[d]
                    o[d] = -o[d]
                    f[d] = f[d + 1]
                    f[d + 1] = d
                end
            end
        end
        @inbounds partial[k, col] = acc
    end
end

function MP._mod_multiset_sum_backend(backend::KA.Backend, S::ModMultiset;
                                      wave_items::Int = WAVE_ITEMS, max_len_bits::Int = MAX_LEN_BITS)
    K, m = size(S.v0)
    μ = Int.(S.μ)
    nd = length(μ)
    # Inner digits: the smallest classes, as many as keep ≤ 2^max_len_bits terms per
    # work-item (at least one digit).
    LD = nd
    inner = prod(Float64(x + 1) for x in μ)
    while LD > 1 && inner > exp2(max_len_bits)
        inner /= μ[LD] + 1
        LD -= 1
    end
    nblocks = prod((μ[d] + 1 for d in (LD + 1):nd); init = 1)
    wave = max(1, min(nblocks, wave_items ÷ K))
    up, down = MP._mod_binomial_ratios(S)
    dev(x) = _device(backend, x)
    Cd, v0d, BNd, boffd = dev(S.C), dev(S.v0), dev(S.binom), dev(S.boff)
    Wd, skipd, mud = dev(S.w), dev(S.skip), dev(S.μ)
    upd, downd = dev(up), dev(down)
    Pd, Qd = dev(S.L.p), dev(S.L.q)
    partial = KA.allocate(backend, UInt32, (K, wave))
    host = Matrix{UInt32}(undef, K, wave)
    kernel! = _multiset_mod_kernel!(backend, WORKGROUP)
    acc = zeros(UInt32, K)
    b0 = 0
    while b0 < nblocks
        nw = min(wave, nblocks - b0)
        kernel!(partial, Cd, v0d, BNd, boffd, Wd, skipd, mud, upd, downd, Pd, Qd, K,
                b0, K * nw, Val(m), Val(LD); ndrange = K * nw)
        KA.synchronize(backend)
        copyto!(host, partial)
        for c in 1:nw, k in 1:K
            acc[k] = _addm(acc[k], host[k, c], S.L.p[k])
        end
        b0 += nw
    end
    return acc
end

end

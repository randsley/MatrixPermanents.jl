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

using MatrixPermanents: _addm, _subm, _mulm, AlternatingWeights, ModTable, ModLanes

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

end
